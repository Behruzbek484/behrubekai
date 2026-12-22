"""
Alohida Diskdagi Tasdiqlangan Oflayn RAG Bazasi (offline_rag.db).

Arxitektura tamoyillari:
1. Suhbat tarixi va loyihalar (`data.db`) dan fizik jihatdan to'liq ajratilgan (`offline_rag.db`).
2. Faqat ishonchli manbalardan (rasmiy MDN, Python, FastAPI, React, TypeScript, Tailwind, SQLite,
   O'zbek adabiy imlo/uslub qoidalari va tasdiqlangan tarixiy-ilmiy faktlar) saralangan bilimlar.
3. Har bir yozuv domen (`tech_official`, `uzbek_lang`, `facts_uz`, `custom_user`),
   manba (`source`), versiya va `verified` belgisi bilan saqlanadi.
4. SQLite FTS5 (`unicode61 remove_diacritics 2`) + BM25 + O'zbek morfologik kengaytirish va
   qat'iy mavzu darvozasi (Zero-Noise Gate) bilan ishlaydi.
"""

from __future__ import annotations

import hashlib
import html as _html
import os
import re
import sqlite3
import sys
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from uzbek_nlp import (
    MULTILINGUAL_STOPWORDS,
    RUSSIAN_STOPWORDS,
    UZBEK_STOPWORDS,
    UZBEK_TECH_CONCEPTS,
    analyze_uzbek_query,
    build_stemmed_text,
    lookup_russian_tech_synonyms,
    normalize_uzbek_text,
    uzbek_stem_token,
)
from ir_reranker import (
    adaptive_elbow_filter,
    bm25_plus_scores,
    compute_proximity_score,
    mmr_select,
    reciprocal_rank_fusion,
    stem_ir_token,
    tokenize_ir,
    transliterate_to_latin,
)

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DB_PATH = os.path.abspath(os.path.join(BACKEND_DIR, "data.db"))
RAG_DB_PATH = os.path.abspath(os.path.join(BACKEND_DIR, "offline_rag.db"))
RAG_DB_PATH_OVERRIDE: Optional[str] = None


def _parse_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    try:
        val = int(os.environ.get(name, str(default)) or str(default))
    except (TypeError, ValueError):
        val = default
    return max(min_val, min(max_val, val))


DEFAULT_TECH_RAG_CANDIDATE_LIMIT: int = _parse_int_env("MUROD_TECH_RAG_CANDIDATE_LIMIT", 18, 6, 60)

_INIT_LOCK = threading.RLock()
_INITIALIZED_PATHS: set[str] = set()
_INITIALIZED_PATH_SIGS: Dict[str, Tuple[int, int, int, int]] = {}

_RAG_DOCS_REQUIRED_COLS = frozenset({"parent_key", "section", "stemmed_text", "content_hash"})
_TECH_DOCS_REQUIRED_COLS = frozenset({"parent_key", "stemmed_text"})
_TECH_DOCS_FTS_REQUIRED_COLS = frozenset({"category", "title", "tags", "content", "stemmed_text"})
_TECH_BATCH_DOC_KEY_RE = re.compile(r"^(TECH-IMP-.+-\d{10,}-)\d+$", re.IGNORECASE)


def _get_db_file_sig(db_path: str) -> Optional[Tuple[int, int, int, int]]:
    try:
        st = os.stat(db_path)
        return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def _invalidate_initialized_db_cache(db_path: str) -> None:
    abs_path = os.path.abspath(db_path)
    with _INIT_LOCK:
        _INITIALIZED_PATHS.discard(abs_path)
        _INITIALIZED_PATH_SIGS.pop(abs_path, None)


def _is_rag_schema_current(conn: sqlite3.Connection) -> bool:
    """Tezkor O(1) PRAGMA tekshiruvi: baza almashtirilganda eskirgan sxemani aniqlaydi."""
    try:
        rag_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(rag_documents);").fetchall()}
        if not rag_cols or not _RAG_DOCS_REQUIRED_COLS.issubset(rag_cols):
            return False
        tech_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(tech_docs);").fetchall()}
        if not tech_cols or not _TECH_DOCS_REQUIRED_COLS.issubset(tech_cols):
            return False
        tech_fts_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(tech_docs_fts);").fetchall()}
        if not tech_fts_cols or not _TECH_DOCS_FTS_REQUIRED_COLS.issubset(tech_fts_cols):
            return False
        return True
    except sqlite3.Error:
        return False


def _is_schema_mismatch_error(exc: Exception) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return (
        "no such column" in msg
        or "no such table" in msg
        or "wrong number of arguments to function bm25" in msg
        or "has no column named" in msg
    )


def _extract_tech_batch_prefix(doc_key: str) -> str:
    m = _TECH_BATCH_DOC_KEY_RE.match((doc_key or "").strip())
    return m.group(1) if m else ""

DOMAIN_LABELS: Dict[str, str] = {
    "tech_official": "Rasmiy Texnik Hujjatlar",
    "uzbek_lang": "O'zbek Adabiy Tili va Imlo",
    "facts_uz": "Tasdiqlangan Tarixiy va Ilmiy Faktlar",
    "custom_user": "Foydalanuvchi Qo'shgan Hujjatlar",
}

CONVERSATIONAL_NOISE_WORDS = {
    "olasanmi", "olasizmi", "bilasanmi", "bilasizmi", "bera", "berasanmi",
    "tekshirib", "tekshirish", "yordam", "masala", "masalalarimni", "masalalarni",
    "savol", "savolim", "javob", "tahlil", "qila", "qilasanmi", "demadim",
    "dedim", "so'ramadim", "soramadim", "nega", "nimaga", "qanday", "salom",
    "qalaysan", "qalaysiz", "rahmat", "tashakkur", "mohiyat", "asosiy",
}

TECHNICAL_SYNONYMS: Dict[str, List[str]] = {
    **UZBEK_TECH_CONCEPTS,
    "binary": ["ikkilik", "binary"],
    "ikkilik": ["binary", "ikkilik"],
    "linked": ["bog'langan", "linked"],
    "sqlite": ["sqlite", "fts5", "btree", "wal"],
    "fts5": ["sqlite", "fts5", "bm25"],
    "asyncio": ["asyncio", "semaphore"],
    "dijkstra": ["dijkstra", "graf"],
    "debounce": ["debounce", "throttle"],
    "throttle": ["debounce", "throttle"],
    "memory": ["memory", "leak", "xotira"],
    "closure": ["closure", "closures", "lexical", "yopiq"],
    "closures": ["closure", "closures", "lexical", "yopiq"],
    "map": ["map", "filter", "reduce", "massiv"],
    "filter": ["map", "filter", "reduce", "massiv"],
    "reduce": ["map", "filter", "reduce", "massiv"],
    "hoisting": ["hoisting", "var", "let", "const"],
    "promise": ["promise", "async", "await", "event"],
    "html": ["html5", "semantik", "landmark", "accessibility", "aria"],
    "html5": ["html", "semantik", "landmark", "accessibility"],
    "css": ["flexbox", "grid", "custom", "clamp", "responsive"],
    "tailwind": ["tailwind", "utility", "responsive", "v4"],
    "fastapi": ["fastapi", "pydantic", "streamingresponse", "sse", "async"],
    "imlo": ["imlo", "apostrof", "lotin", "tutuq", "grammatika"],
    "grammatika": ["grammatika", "kelishik", "egalik", "kalka", "uslub", "imlo"],
    "kalka": ["kalka", "uslub", "tabiiy", "grammatika"],
    "uslub": ["uslub", "tabiiy", "kalka", "grammatika", "imlo"],
    "qwen3.5": ["qwen3.5", "qwen", "deltanet", "q5_k_m", "gguf"],
    "deltanet": ["deltanet", "qwen3.5", "hybrid", "kv-cache"],
}

_UZBEK_LANG_QUERY_RE = re.compile(
    r"\b(?:imlo\w*|orfograf\w*|grammatik\w*|uslub\w*|kalka\w*|tutuq\s+belgi\w*|"
    r"apostrof\w*|tinish\s+belgi\w*|vergul\w*|qo'?shtirnoq\w*|kelishik\w*|"
    r"egalik\w*|qo'?shimcha\w*|morfolo\w*|sintaksis\w*|adabiy\s+til\w*|"
    r"to'?g'?ri\s+yozil\w*|yozilish\w*|me'?yor\w*|meyor\w*|jumla\s+tuz\w*|"
    r"so'?z\s+birikma\w*|amalga\s+oshirishni|ta'?minlaydi|bo'?g'?in\w*|"
    r"unli\w*|undosh\w*|fonetik\w*|leksik\w*|frazeolog\w*|sinonim\w*|antonim\w*|"
    r"o'?zbek\s+til\w*\s+(?:qoida|imlo|uslub|grammatika|me'?yor)\w*)\b",
    re.IGNORECASE,
)


def is_uzbek_lang_query(query: str) -> bool:
    """So'rov haqiqatan o'zbek tili imlosi, grammatikasi, kalkasi yoki uslubiyati haqida ekanini tekshiradi."""
    norm = normalize_uzbek_text(str(query or "")).lower().strip()
    if not norm:
        return False
    return bool(_UZBEK_LANG_QUERY_RE.search(norm))


def get_rag_db_path() -> str:
    """
    Oflayn RAG bazasi yo'lini qaytaradi:
    - Odatiy ishda: `backend/offline_rag.db` (`data.db` dan alohida fayl).
    - Testlarda `sql_engine.DB_PATH` vaqtinchalik papkaga o'zgartirilgan bo'lsa,
      real `offline_rag.db` ga tegmaslik uchun o'sha vaqtinchalik papkada
      `offline_rag_test.db` avtomatik ajratiladi.
    """
    if RAG_DB_PATH_OVERRIDE:
        return os.path.abspath(RAG_DB_PATH_OVERRIDE)
    sql_mod = sys.modules.get("sql_engine")
    if sql_mod is not None:
        current_data_db = os.path.abspath(getattr(sql_mod, "DB_PATH", DEFAULT_DATA_DB_PATH))
        if current_data_db != DEFAULT_DATA_DB_PATH:
            return os.path.join(os.path.dirname(current_data_db), "offline_rag_test.db")
    return RAG_DB_PATH


# (doc_key, domain, category, source, title, keywords, content, code_sample, code_lang)
CURATED_OFFLINE_DOCUMENTS: List[tuple[str, str, str, str, str, str, str, str, str]] = [
    # ------------------------------------------------------------------
    # 1. TECH_OFFICIAL: Rasmiy hujjatlardan tasdiqlangan aniq faktlar
    # ------------------------------------------------------------------
    (
        "TECH-ALGO-01",
        "tech_official",
        "Algoritmlar",
        "CLRS / Python Docs",
        "Ikkilik Qidiruv (Binary Search)",
        "binary search ikkilik qidiruv sorted massiv O(log N)",
        "Saralangan (sorted) massivda qidiruv maydonini har qadamda teng yarmiga bo'lib qidirish algoritmi. Vaqt murakkabligi O(log N), xotira O(1). 1 million element ichidan maqsadli qiymatni eng ko'pi bilan 20 ta solishtirishda topadi.",
        """def binary_search(arr: list[int], target: int) -> int:
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1""",
        "python",
    ),
    (
        "TECH-DB-01",
        "tech_official",
        "Ma'lumotlar Bazasi",
        "SQLite Official Docs",
        "SQLite B-Tree Indekslar, WAL Rejimi va FTS5 BM25 Qidiruv",
        "sqlite wal fts5 bm25 b-tree index pragma busy_timeout",
        "SQLite relyatsion bazalarida B-Tree indekslar O(log N) qidiruvni ta'minlaydi, FTS5 virtual jadvallari esa BM25 reytingi bilan to'liq matn qidiruvini bajaradi.\n"
        "1. `PRAGMA journal_mode=WAL;`: o'qish va yozish bir-birini bloklamaydi; `PRAGMA busy_timeout=15000;` qisqa qulflanishlarda xato bermaydi.\n"
        "2. Kompozit indeks `(a, b)` chapdan o'ngga ishlaydi: faqat `b` bo'yicha `WHERE` qilinsa, indeks qo'llanmaydi.\n"
        "3. FTS5 `bm25()` qiymati qanchalik kichik (ko'proq manfiy) bo'lsa, natija shunchalik mos (`ORDER BY bm25(tbl) ASC`).",
        """CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
    title, content, tokenize='unicode61 remove_diacritics 2'
);
SELECT title, bm25(rag_fts) AS score
FROM rag_fts WHERE rag_fts MATCH 'sqlite OR fts5*'
ORDER BY score ASC LIMIT 5;""",
        "sql",
    ),
    (
        "TECH-PY-01",
        "tech_official",
        "Python Dasturlash",
        "Python 3 Official Docs",
        "Asinxron Dasturlash: Asyncio, Event Loop va Semaphore",
        "python asyncio await semaphore event loop taskgroup to_thread",
        "Python `asyncio` bitta oqimli Event Loop asosida I/O-bound (tarmoq, API, fayl) operatsiyalarni bloklamasdan bajaradi.\n"
        "1. `async def` ichida `time.sleep()` yoki sinxron `requests.get()` chaqirish butun Event Loop'ni muzlatadi — o'rniga `await asyncio.sleep()`, `httpx.AsyncClient` yoki `asyncio.to_thread()` ishlatiladi.\n"
        "2. `asyncio.Semaphore(n)` bir vaqtdagi parallel ulanishlar sonini xavfsiz cheklaydi; CPU-bound vazifalar uchun esa `ProcessPoolExecutor` tanlanadi.",
        """import asyncio

async def fetch_worker(sem: asyncio.Semaphore, task_id: int):
    async with sem:
        await asyncio.sleep(0.2)
        return f"Vazifa {task_id} bajarildi" """,
        "python",
    ),
    (
        "TECH-ALGO-02",
        "tech_official",
        "Algoritmlar",
        "CLRS / Computer Science",
        "Bog'langan Ro'yxatni Teskari Qilish (Reverse Linked List)",
        "linked list reverse boglangan royxat O(N) O(1)",
        "Bir tomonlama bog'langan ro'yxat (Singly Linked List) ko'rsatkichlarini (next pointers) bir o'tishda O(N) vaqt va O(1) qo'shimcha xotirada teskari yo'naltirish algoritmi.",
        """def reverse_list(head):
    prev, curr = None, head
    while curr:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return prev""",
        "python",
    ),
    (
        "TECH-JS-01",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs / ECMAScript",
        "JavaScript ES6+, Event Loop, Microtask va Async/Await Arxitekturasi",
        "javascript event loop call stack microtask macrotask promise async await",
        "JavaScript bitta asosiy oqimda ishlaydi: 1) Avval Call Stack dagi sinxron kod bajariladi; 2) Bo'shagach BARCHA Microtask Queue (`Promise.then`, `async/await` davomi, `queueMicrotask`) oxirigacha bajariladi; 3) So'ng Macrotask Queue (`setTimeout`, `setInterval`, UI hodisalar) dan 1 ta vazifa olinadi. Shu sabab `setTimeout(fn, 0)` har doim `Promise.resolve().then(...)` dan KEYIN ishlaydi.",
        """async function fetchUserData(userId, signal) {
  const res = await fetch(`/api/users/${userId}`, { signal });
  if (!res.ok) throw new Error(`HTTP xato: ${res.status}`);
  return await res.json();
}""",
        "javascript",
    ),
    (
        "TECH-JS-02",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs",
        "JavaScript Xotira Oqishi (Memory Leak), Closures va AbortController",
        "javascript memory leak xotira oqishi clearinterval abortcontroller closure",
        "JavaScript'da xotira oqishi (Memory Leak) Garbage Collector keraksiz obyektlarni tozalay olmaganda yuz beradi:\n"
        "1. `clearInterval` / `clearTimeout` qilinmagan taymerlar.\n"
        "2. O'chirilgan DOM elementlariga biriktirilgan `addEventListener` larning olib tashlanmasligi.\n"
        "3. Bekor qilinmagan `fetch` / `WebSocket` ulanishlari (`AbortController` bilan tozalash shart).\n"
        "4. Katta massivlarni keraksiz ushlab qolgan closure lar va global o'zgaruvchilar.",
        """function createSafePoller(url, intervalMs = 5000) {
  const controller = new AbortController();
  const timerId = setInterval(async () => {
    try {
      const res = await fetch(url, { signal: controller.signal });
      if (res.ok) await res.json();
    } catch (e) {
      if (e.name !== "AbortError") console.error(e);
    }
  }, intervalMs);
  return () => { clearInterval(timerId); controller.abort(); };
}""",
        "javascript",
    ),
    (
        "TECH-JS-03",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs",
        "JavaScript Debounce va Throttle Funksiyalari",
        "javascript debounce throttle settimeout scroll input",
        "Debounce — ketma-ket chaqiruvlar to'xtagandan so'ng ma'lum kechikish (delay) o'tgach funksiyani 1 marta ishga tushiradi (qidiruv maydoni uchun). Throttle — funksiyani har N millisekundda ko'pi bilan 1 marta ishlashini kafolatlaydi (scroll/resize hodisalari uchun).",
        """function debounce(fn, delay = 300) {
  let timerId = null;
  return (...args) => {
    clearTimeout(timerId);
    timerId = setTimeout(() => fn(...args), delay);
  };
}""",
        "javascript",
    ),
    (
        "TECH-JS-04",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs",
        "JavaScript Closure (Yopiq Funksiyalar) va Lexical Scope",
        "javascript closure lexical scope inkapsulyatsiya factory",
        "Closure (yopiq funksiya) — ichki funksiyaning tashqi funksiya o'zgaruvchilarini tashqi funksiya tugagandan keyin ham Lexical Environment ichida saqlab qolish xususiyati. Amaliy foydasi: xususiy holatni inkapsulyatsiya qilish, funksiya fabrikalari, React hooklari va memoization.",
        """function createCounter(step = 1) {
  let count = 0;
  return () => (count += step);
}""",
        "javascript",
    ),
    (
        "TECH-JS-05",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs",
        "JavaScript Massiv Metodlari: map, filter va reduce",
        "javascript map filter reduce massiv array immutability",
        "`map()` har elementni o'zgartirib teng uzunlikdagi yangi massiv qaytaradi; `filter()` shartga mos elementlarni saralaydi; `reduce()` barcha elementlarni yagona qiymatga jamlaydi. Asl massivni o'zgartiruvchi `sort()`/`splice()` o'rniga `[...arr].sort()` nusxasini ishlatish xavfsiz.",
        """const nums = [1, 2, 3, 4];
const doubledEvens = nums.filter(n => n % 2 === 0).map(n => n * 2);
const total = nums.reduce((acc, n) => acc + n, 0);""",
        "javascript",
    ),
    (
        "TECH-JS-06",
        "tech_official",
        "JavaScript Dasturlash",
        "MDN Web Docs / ECMAScript",
        "JavaScript Hoisting, var, let va const farqi",
        "javascript hoisting var let const tdz temporal dead zone",
        "`function` e'loni to'liq ko'tariladi; `var` function-scoped bo'lib `undefined` qiymati bilan ko'tariladi; `let` va `const` block-scoped hamda Temporal Dead Zone (TDZ) ichida bo'ladi — e'londan oldin murojaat qilinsa `ReferenceError` beradi.",
        """console.log(x); // undefined
var x = 10;
const MAX = 100; // block-scoped, o'zgarmas""",
        "javascript",
    ),
    (
        "TECH-HTML-01",
        "tech_official",
        "Frontend va HTML5",
        "MDN Web Docs (HTML & ARIA)",
        "Semantik HTML5 Tuzilishi va Accessibility (Kirish imkoniyati) Qoidalari",
        "html5 semantik main nav header footer section button aria label accessibility",
        "Rasmiy MDN Web Docs standartiga ko'ra:\n"
        "1. Sahifada asosiy mazmun uchun yagona `<main>`, navigatsiya uchun `<nav>`, yuqori/quyi qismlar uchun `<header>` va `<footer>`, mantiqiy bo'limlar uchun `<section>` va `<article>` ishlatiladi.\n"
        "2. Bosiladigan amal uchun `<div>` emas, har doim tugma (`<button type=\"button\">`) va sahifalar orasida o'tish uchun `<a href=\"...\">` qo'llaniladi.\n"
        "3. Har bir `<input>` maydoni `<label for=\"id\">` bilan bog'lanishi, ikonka tugmalarda esa aniq `aria-label` bo'lishi shart.",
        """<main>
  <form aria-label="Qidiruv formasi">
    <label for="search-input">Qidiruv</label>
    <input id="search-input" type="search" placeholder="So'z kiriting..." />
    <button type="submit">Izlash</button>
  </form>
</main>""",
        "html",
    ),
    (
        "TECH-CSS-01",
        "tech_official",
        "Frontend va CSS",
        "MDN Web Docs (CSS Layout)",
        "Zamonaviy CSS Grid, Flexbox, Custom Properties va Responsive Dizayn",
        "css grid flexbox custom properties clamp responsive media query",
        "MDN CSS bo'yicha asosiy muhandislik qoidalari:\n"
        "1. Bir o'lchamli qator/ustun tekislash uchun Flexbox (`display: flex; gap: 12px`), ikki o'lchamli moslashuvchan panjara uchun CSS Grid (`grid-template-columns: repeat(auto-fit, minmax(240px, 1fr))`) ishlatiladi.\n"
        "2. Ranglar va oraliqlar `:root` ichida CSS o'zgaruvchilari (`--bg`, `--accent`) bilan boshqariladi; shrift o'lchami uchun `clamp(1rem, 2vw, 1.5rem)` qulay.\n"
        "3. `box-sizing: border-box;` barcha elementlarda kenglik hisobini bir xil qiladi.",
        """:root { --surface: #111827; --accent: #38bdf8; }
.cards-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
}""",
        "css",
    ),
    (
        "TECH-TW-01",
        "tech_official",
        "Frontend va Tailwind CSS",
        "Tailwind CSS v4 Official Docs",
        "Tailwind CSS v4 Import, Responsive Prefikslar va Utilit Qoidalari",
        "tailwind css v4 import tailwindcss responsive sm md lg utility",
        "Tailwind CSS v4 rasmiy hujjatlariga ko'ra:\n"
        "1. Global CSS faylida `@tailwind base/components/utilities` o'rniga yagona `@import \"tailwindcss\";` yoziladi.\n"
        "2. Moslashuvchanlik mobile-first ishlaydi: tayanch klass telefonga, `sm:`, `md:`, `lg:` esa kengroq ekranlarga qo'llanadi.\n"
        "3. Fokus ko'rinishi uchun `focus-visible:outline-2` ishlatiladi; tugmalar `cursor-pointer` va aniq kontrast rangga ega bo'lishi kerak.",
        "@import \"tailwindcss\";",
        "css",
    ),
    (
        "TECH-REACT-01",
        "tech_official",
        "Frontend va React",
        "React Official Docs (react.dev)",
        "React Rendering, Hooks (useState, useEffect, useRef) va Qat'iy Qoidalar",
        "react hooks usestate useeffect useref key render reconciliation",
        "React rasmiy hujjatlarining asosiy qoidalari:\n"
        "1. Render paytida `setState` chaqirish taqiqlanadi (aks holda cheksiz sikl yoki 'Cannot update a component while rendering a different component' xatosi chiqadi); holat o'zgarishi event handler yoki `useEffect` da qilinadi.\n"
        "2. `useEffect` ichida taymer, obuna yoki `fetch` ochilsa, cleanup funksiyasi (`return () => ...`) yozilishi shart.\n"
        "3. Ro'yxatlarda `key` sifatida massiv indeksini emas, barqaror noyob `id` ishlatish kerak.",
        """useEffect(() => {
  const controller = new AbortController();
  fetch('/api/items', { signal: controller.signal }).catch(() => {});
  return () => controller.abort();
}, []);""",
        "typescript",
    ),
    (
        "TECH-TS-01",
        "tech_official",
        "TypeScript",
        "TypeScript Official Handbook",
        "TypeScript Tip Xavfsizligi, unknown, Type Narrowing va Generics",
        "typescript unknown any type narrowing generics interface discriminated union",
        "TypeScript kompilyatsiya bosqichida tip xatolarini tutadi, runtime da esa sof JavaScript ga aylanadi.\n"
        "1. `any` o'rniga `unknown` ishlatib, `typeof`, `in`, `Array.isArray` yoki Discriminated Union orqali tipni toraytirish (Type Narrowing) xavfsiz.\n"
        "2. Tashqi API/JSON ma'lumotlarini `as Type` bilan majburlash o'rniga haqiqiy runtime tekshiruv qo'llaniladi.\n"
        "3. Generics (`function wrap<T>(v: T): T`) kod takrorisiz tip aniqligini saqlaydi.",
        """type ApiResult<T> = { ok: true; data: T } | { ok: false; error: string };
function handleResult<T>(res: ApiResult<T>) {
  if (res.ok) return res.data;
  throw new Error(res.error);
}""",
        "typescript",
    ),
    (
        "TECH-FASTAPI-01",
        "tech_official",
        "Python va FastAPI",
        "FastAPI Official Docs",
        "FastAPI Validatsiya (Pydantic), SSE StreamingResponse va HTTP Xatolar",
        "fastapi pydantic basemodel streamingresponse sse httpexception",
        "FastAPI rasmiy qoidalari:\n"
        "1. So'rov tanasi `Pydantic BaseModel` orqali avtomatik tekshiriladi va noto'g'ri ma'lumotda `422` qaytariladi.\n"
        "2. Jonli oqim (SSE) uchun `StreamingResponse(..., media_type='text/event-stream')` hamda `Cache-Control: no-cache` sarlavhalari beriladi.\n"
        "3. Sinxron bloklovchi `def` marshrutlar FastAPI threadpool'ida ishlaydi, `async def` esa hech qachon `time.sleep()` kabi bloklovchi chaqiruvlarni ishlatmasligi kerak.",
        """from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

class ItemIn(BaseModel):
    title: str

app = FastAPI()""",
        "python",
    ),
    (
        "TECH-SEC-01",
        "tech_official",
        "Kiberxavfsizlik",
        "OWASP Cheat Sheet Series",
        "SQL Injection, XSS, CSRF, CORS va Parol Xeshlash (Argon2id/bcrypt)",
        "owasp sql injection xss csrf cors jwt session argon2 bcrypt",
        "OWASP rasmiy xavfsizlik me'yorlari:\n"
        "1. SQL Injection: foydalanuvchi matnini f-string bilan SQL ga qo'shma; doimo parametrlangan so'rov (`?` placeholder) ishlat.\n"
        "2. XSS: ishonchsiz matnni `innerHTML` bilan kiritma, `textContent` yoki qat'iy sanitizatsiya ishlat.\n"
        "3. Parollar hech qachon ochiq matn yoki oddiy SHA-256 da saqlanmaydi; faqat tuzlangan `Argon2id` yoki `bcrypt` qo'llaniladi.\n"
        "4. CSRF va token xavfsizligi: refresh/session cookie `HttpOnly; SameSite=Lax; Secure` bo'lishi shart.",
        'cur.execute("SELECT id, title FROM items WHERE id = ?", (item_id,))',
        "python",
    ),
    (
        "TECH-HTTP-01",
        "tech_official",
        "Tarmoq va HTTP",
        "MDN HTTP & IETF RFC 9110",
        "HTTP Status Kodlari, REST, SSE vs WebSocket va Rate Limiting (429)",
        "http status 200 400 401 403 404 422 429 retry-after sse websocket rest",
        "Asosiy HTTP kodlari: `200 OK`, `201 Created`, `400 Bad Request`, `401 Unauthorized` (autentifikatsiya yo'q), `403 Forbidden` (huquq yo'q), `404 Not Found`, `422 Unprocessable Entity`, `429 Too Many Requests` (`Retry-After` va exponential backoff kerak), `500/502/503` server xatolari.\n"
        "SSE — HTTP ustidagi bir tomonlama jonli oqim (AI token streaming); WebSocket — ikki tomonlama doimiy ulanish (chat/o'yin).",
        "",
        "text",
    ),
    (
        "TECH-LLM-01",
        "tech_official",
        "Sun'iy Intellekt va LLM",
        "Qwen3.5 Model Card & llama.cpp Docs",
        "Qwen3.5-4B Gibrid Arxitekturasi (Gated DeltaNet), GGUF Q5_K_M va KV-Cache",
        "qwen3.5 qwen35 4b gguf q5_k_m deltanet kv-cache flash_attn ttft",
        "Qwen3.5-4B — Gated DeltaNet (chiziqli e'tibor) va Grouped-Query Attention qatlamlarini birlashtirgan gibrid (`qwen35`) zamonaviy til modeli.\n"
        "1. `GGUF Q5_K_M` (~2.93 GiB): `Q4_K_M` ga nisbatan yuqori aniqlikni saqlagan holda 8B modelga qaraganda CPU da ~1.7x–2x tezroq ishlaydi va ~1.7 GB RAM tejaydi.\n"
        "2. Statik `system` prefiksi har burilishda bir xil qolsa, `llama.cpp` KV-keshni qayta ishlatadi va prefill (TTFT) keskin tezlashadi.\n"
        "3. Think rejimi `<think>...</think>` bloki bilan chuqur fikrlaydi, No-Think rejimi esa `<think>\\n\\n</think>\\n\\n` prefiksi bilan darhol javob beradi.",
        "",
        "text",
    ),
    (
        "TECH-ARCH-01",
        "tech_official",
        "Dasturlash Arxitekturasi",
        "Software Architecture Principles",
        "Monolit va Mikroservis Arxitekturasi Farqi va Tanlash Mezonlari",
        "monolit mikroservis microservice architecture mvp acid modular",
        "Kichik va o'rta jamoa (1–15 dasturchi) yoki MVP uchun deyarli har doim **Modulli Monolit** afzal: debug oson, ACID tranzaksiyalar sodda, tarmoq kechikishi yo'q.\n"
        "Mikroservislar faqat bir nechta mustaqil jamoalar parallel deploy qilishi, turli qismlar turlicha yuklama (scale) talab qilishi va kuchli CI/CD hamda observability bo'lganda o'zini oqlaydi (lekin Saga/Outbox va eventual consistency murakkabligini olib keladi).",
        "",
        "text",
    ),
    (
        "TECH-GIT-01",
        "tech_official",
        "DevOps va Git",
        "Pro Git Official Book",
        "Git Merge vs Rebase va Docker Ko'p Bosqichli (Multi-Stage) Build",
        "git merge rebase force push docker multi-stage container",
        "1. `git merge`: tarixni o'zgartirmasdan ikki tarmoqni birlashtiradi — umumiy tarmoqlar uchun xavfsiz.\n"
        "2. `git rebase`: mahalliy commitlarni chiziqli qayta yozadi; umumiy `main` tarmog'ida hech qachon `rebase + force push` qilinmaydi.\n"
        "3. Docker multi-stage build yakuniy konteyner hajmini kichraytiradi va keraksiz build vositalarini qoldirmaydi.",
        "",
        "text",
    ),

    # ------------------------------------------------------------------
    # 2. UZBEK_LANG: O'zbek adabiy tili, imlo va tabiiy gap qurilishi
    # ------------------------------------------------------------------
    (
        "UZ-IMLO-01",
        "uzbek_lang",
        "O'zbek Tili va Imlo",
        "O'zbek Lotin Alifbosi Imlo Qoidalari",
        "O'zbek Lotin Imlosi: o', g', Tutuq Belgisi (') va Qo'sh Harflar",
        "imlo o'zbek lotin tutuq belgisi apostrof o' g' sh ch ng qoidalar",
        "O'zbek adabiy lotin yozuvining qat'iy imlo qoidalari:\n"
        "1. `o'` va `g'` harflarida belgi to'g'ri qo'yiladi (`o'zbek`, `to'g'ri`, `o'zgarish`, `g'oya`, `yig'ish`); ularni `o`/`g` bilan tashlab ketish imlo xatosidir.\n"
        "2. Tutuq belgisi (`'`): unlidan keyin uni cho'zib o'qish uchun (`ma'no`, `e'lon`, `ta'sir`, `me'yor`, `mo'jiza`), undoshdan keyin esa bo'g'inni ajratish uchun (`mas'ul`, `san'at`, `qat'iy`, `sur'at`) qo'yiladi.\n"
        "3. `sh`, `ch`, `ng` harf birikmalari saqlanadi (`shahar`, `chiroyli`, `tushunish`, `yangilik`); `s` va `h` alohida bo'lsa ajratiladi (`as-hob`).",
        "",
        "text",
    ),
    (
        "UZ-USLUB-01",
        "uzbek_lang",
        "O'zbek Tili Uslubiyati",
        "O'zbek Adabiy Tili va Tarjima Madaniyati",
        "Tabiiy O'zbekcha Gap Qurilishi: Tarjima Kalkalaridan Qochish Qoidalari",
        "uslub kalka tarjima tabiiy gap qurilishi o'zbekcha stilistika ravon",
        "Sifatli va tabiiy o'zbek tilida yozish uchun g'ayritabiiy tarjima kalkalaridan qochish shart:\n"
        "1. Sun'iy majhul va uzun qoliplar o'rniga aniq fe'l ishlat: *\"Foydalanuvchi tomonidan tugma bosilishi amalga oshiriladi\"* emas -> **\"Foydalanuvchi tugmani bosadi\"**.\n"
        "2. *\"Bu sizga X qilish imkonini beradi\"* iborasini har gapda takrorlama; o'rniga **\"Bu X qilishga yordam beradi\"** yoki **\"... orqali X ni bajarish mumkin\"** deb yoz.\n"
        "3. *\"Muammo yuzaga kelishi mumkin bo'ladi\"* kabi ortiqcha ko'makchi fe'llar o'rniga **\"muammo chiqishi mumkin\"** shakli tabiiy.\n"
        "4. So'z tartibi odatda Ega -> To'ldiruvchi/Hol -> Kesim ko'rinishida bo'ladi.",
        "",
        "text",
    ),
    (
        "UZ-GRAM-01",
        "uzbek_lang",
        "O'zbek Tili Grammatikasi",
        "O'zbek Tili Morfologiya va Sintaksisi",
        "Kelishik, Egalik, Son-Ko'plik Mosligi va K/Q Tovush Almashishi",
        "grammatika kelishik egalik ko'plik -lar -ni -ning -da -ga tovush almashishi",
        "O'zbekcha matnda eng ko'p uchraydigan grammatik xatolarning oldini olish:\n"
        "1. Sondan keyin ko'plik `-lar` qo'shilmaydi: *\"5 ta fayllar\"* emas -> **\"5 ta fayl\"**, *\"ikkita tugmalar\"* emas -> **\"ikkita tugma\"**.\n"
        "2. Qaratqich (`-ning`) va tushum (`-ni`) kelishiklari aniq ajratiladi: *\"faylning nomi\"* (egalik bilan bog'lanadi), *\"faylni ochish\"* (fe'l boshqaradi).\n"
        "3. Unli qo'shimcha kelganda o'zbekcha so'zlarda `k -> g` (`yurak -> yuragi`), `q -> g'` (`qishloq -> qishlog'i`) almashadi; ammo xalqaro texnik atamalar (`debug`, `config`, `blog`, `tag`) o'zgarmaydi.",
        "",
        "text",
    ),
    (
        "UZ-TERM-01",
        "uzbek_lang",
        "O'zbekcha Texnik Terminologiya",
        "Dasturlash Atamalarini O'zbekchada Qo'llash Me'yori",
        "O'zbekcha Texnik Matnlarda Xalqaro Atamalarni To'g'ri Yozish",
        "terminologiya atamalar api cache async token sse sql o'zbekcha yozish",
        "Texnik o'zbek tilida xalqaro atamalarni sun'iy buzmasdan aniq qo'llash:\n"
        "1. `API`, `SQL`, `HTML`, `CSS`, `DOM`, `SSE`, `cache`, `async`, `thread`, `token`, `hook` kabi universal atamalar asl shaklda qoldiriladi.\n"
        "2. Qisqartma yoki lotincha atamaga qo'shimcha apostrof (`'`) bilan qo'shiladi: `API'ga`, `HTML'da`, `JSON'ni`, `cache'dan` (yoki so'z bilan: `API so'rovi`, `kesh xotirasi`).\n"
        "3. Tushunarli o'zbekcha muqobili barqaror bo'lgan tushunchalar o'z tilimizda yoziladi: `ma'lumotlar bazasi` (database), `so'rov` (request), `javob` (response), `xato` (error), `loyiha` (project).",
        "",
        "text",
    ),

    # ------------------------------------------------------------------
    # 3. FACTS_UZ: O'zbekiston tarixi va ilm-faniga oid tasdiqlangan faktlar
    # ------------------------------------------------------------------
    (
        "FACT-UZ-01",
        "facts_uz",
        "O'zbekiston Tarixi va Ilm-Fani",
        "O'zbekiston Milliy Ensiklopediyasi",
        "Amir Temur va Temuriylar Saltanati (Aniq Faktlar)",
        "amir temur shahrisabz kesh samarqand o'tror temur tuzuklari tarag'oy",
        "Amir Temur ibn Amir Tarag'oy (1336-yil 9-aprel, Kesh / hozirgi Shahrisabz yaqinidagi Xo'ja Ilg'or qishlog'i — 1405-yil 18-fevral, O'tror) — buyuk sarkarda, davlat arbobi va Temuriylar saltanati asoschisi.\n"
        "- Otasi — Amir Tarag'oy (barlos beklari vakili), onasi — Tekina xotun (Tekina begim).\n"
        "- 1370-yilda Movarounnahrda markazlashgan davlat tuzib, Samarqandni poytaxt qilgan.\n"
        "- «Temur tuzuklari» asari davlat boshqaruvi, adolat va harbiy tartib qoidalarini jamlagan tarixiy manbadir.",
        "",
        "text",
    ),
    (
        "FACT-UZ-02",
        "facts_uz",
        "O'zbekiston Tarixi va Ilm-Fani",
        "O'zbekiston Milliy Ensiklopediyasi",
        "Muhammad ibn Muso al-Xorazmiy (Algoritm va Algebra Asoschisi)",
        "xorazmiy algebra al-jabr algoritm bayt ul-hikma nol raqami",
        "Muhammad ibn Muso al-Xorazmiy (taxminan 783–850-yillar, Xorazm — Bag'dod) — buyuk matematik, astronom va geograf, Bag'doddagi «Bayt ul-Hikma» (Donishmandlar uyi) yetakchi olimi.\n"
        "- «Al-kitob al-muxtasar fi hisob al-jabr val-muqobala» asari bilan **algebra** faniga mustaqil fan sifatida asos solgan («algebra» so'zi `al-jabr` dan olingan).\n"
        "- O'nlik sanoq tizimi va nol (0) raqamining qo'llanishini tizimlashtirgan; uning lotincha nomi (`Algoritmi`) zamonaviy **algoritm** atamasiga asos bo'lgan.",
        "",
        "text",
    ),
    (
        "FACT-UZ-03",
        "facts_uz",
        "O'zbekiston Tarixi va Ilm-Fani",
        "O'zbekiston Milliy Ensiklopediyasi",
        "Alisher Navoiy (O'zbek Adabiy Tili Asoschisi)",
        "alisher navoiy xamsa muhokamat ul-lug'atayn hirot xazoyin ul-maoniy",
        "Nizomiddin Mir Alisher Navoiy (1441-yil 9-fevral, Hirot — 1501-yil 3-yanvar, Hirot) — buyuk shoir, mutafakkir va davlat arbobi, eski o'zbek adabiy tilining asoschisi.\n"
        "- Eng mashhur asari — besh dostondan iborat **«Xamsa»** (1483–1485): «Hayrat ul-abror», «Farhod va Shirin», «Layli va Majnun», «Sab'ai sayyor», «Saddi Iskandariy».\n"
        "- «Xazoyin ul-maoniy» lirik merosi va «Muhokamat ul-lug'atayn» (1499) asarida turkiy (o'zbek) tilining boy imkoniyatlarini ilmiy isbotlagan.",
        "",
        "text",
    ),
    (
        "FACT-UZ-04",
        "facts_uz",
        "O'zbekiston Tarixi va Ilm-Fani",
        "O'zbekiston Milliy Ensiklopediyasi",
        "Abu Rayhon Beruniy, Ibn Sino va Mirzo Ulug'bek (Aniq Faktlar)",
        "beruniy ibn sino avitsenna mirzo ulug'bek rasadxona zij tib qonunlari",
        "1. **Abu Rayhon Beruniy** (973-yil, Kat / Xorazm — 1048-yil, G'azna): qomusiy olim; «Qadimgi xalqlardan qolgan yodgorliklar», «Hindiston» va «Qonuni Mas'udiy» muallifi; Yer radiusini trigonometrik usulda yuqori aniqlikda hisoblagan.\n"
        "2. **Abu Ali ibn Sino (Avitsenna)** (980-yil, Afshona / Buxoro — 1037-yil, Hamadon): buyuk tabib va faylasuf; 5 jildlik «Tib qonunlari» asari asrlar davomida tibbiyotda asosiy darslik bo'lgan.\n"
        "3. **Mirzo Ulug'bek** (1394-yil, Sultoniya — 1449-yil, Samarqand): olim va hukmdor; Samarqand rasadxonasida 1018 ta yulduz jadvali — **«Ziji jadidi Ko'ragoniy»**ni yaratgan va quyosh yilini 365 kun 6 soat 10 daqiqa 8 soniya deb hisoblagan.",
        "",
        "text",
    ),
    (
        "FACT-UZ-05",
        "facts_uz",
        "O'zbekiston Tarixi va Ilm-Fani",
        "O'zbekiston Milliy Ensiklopediyasi",
        "Zahiriddin Muhammad Bobur va Ahmad al-Farg'oniy (Aniq Faktlar)",
        "bobur boburnoma andijon farg'oniy nilometr astronomiya",
        "1. **Zahiriddin Muhammad Bobur** (1483-yil 14-fevral, Andijon — 1530-yil 26-dekabr, Agra): shoir, tarixchi, davlat arbobi va Boburiylar sulolasi asoschisi. Mashhur **«Boburnoma»** asari O'rta Osiyo, Afg'oniston va Hindiston tarixi hamda geografiyasiga oid bebaho manbadir.\n"
        "2. **Ahmad al-Farg'oniy** (taxminan 797–865-yillar, Farg'ona — Qohira): buyuk astronom va muhandis; «Samoviy harakatlar va umumiy ilmi nujum» asari Yevropada asrlar davomida o'qitilgan, 861-yilda Qohirada Nil daryosi sathini o'lchaydigan mashhur **Miqyos an-Nil** (Nilometr) inshootini qurgan.",
        "",
        "text",
    ),
]


_NOISY_BOILERPLATE_MARKERS = (
    "accept all cookies",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "subscribe to our newsletter",
    "barcha huquqlar himoyalangan",
    "all rights reserved",
    "javascript is required",
    "enable javascript",
    "bosh sahifa | biz haqimizda",
    "kirish | ro'yxatdan o'tish",
    "maxfiylik siyosati",
)


def clean_rag_text(text: str) -> str:
    """
    Veb-sahifa shovqinlari (HTML teglar, script/style, ortiqcha bo'sh joylar) dan
    matnni tozalaydi, lekin paragraf (\n\n) tuzilmasini saqlab qoladi.
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""
    if "<" in raw and ">" in raw:
        raw = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.IGNORECASE)
        raw = re.sub(r"</(?:p|div|h[1-6]|li|tr|blockquote|section|article)\s*>", "\n\n", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = _html.unescape(raw)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def is_noisy_rag_text(text: str, *, min_chars: int = 80) -> Tuple[bool, str]:
    """
    Bo'sh, juda qisqa, menyu/cookie/reklama/URL/HTML shovqini bo'lgan matnlarni aniqlaydi.
    """
    cleaned = clean_rag_text(text)
    if not cleaned or len(cleaned) < max(1, int(min_chars or 80)):
        return True, "too_short"

    low = normalize_uzbek_text(cleaned).lower()
    for marker in _NOISY_BOILERPLATE_MARKERS:
        if marker in low:
            return True, "boilerplate"

    urls = re.findall(r"(?:https?://|www\.)\S+", cleaned, flags=re.IGNORECASE)
    if len(urls) >= 3:
        url_chars = sum(len(u) for u in urls)
        if url_chars / max(1, len(cleaned)) > 0.30 or len(cleaned) < 450:
            return True, "url_spam"

    html_tags = re.findall(r"<[a-zA-Z!/][^>]{0,80}>", text or "")
    if len(html_tags) >= 4:
        return True, "html_noise"

    pipe_cnt = cleaned.count(" | ") + cleaned.count(" • ")
    if pipe_cnt >= 6:
        avg_seg = len(cleaned) / max(1, pipe_cnt + 1)
        if avg_seg < 35:
            return True, "nav_menu"

    alpha_cnt = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_cnt / max(1, len(cleaned)) < 0.42:
        return True, "low_alpha_ratio"

    return False, ""


def compute_rag_fingerprint(text: str) -> str:
    """
    Dublikat maqola va bo'laklarni aniqlash uchun normallashtirilgan kontent hashini qaytaradi.
    """
    body = re.sub(r"^\[[^\]]{1,160}\]\s*", "", (text or "").strip())
    norm = normalize_uzbek_text(body).lower()
    norm = re.sub(r"[^a-z0-9']+", " ", norm).strip()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()


def _strip_dimension_suffix(raw_label: str) -> str:
    cleaned = re.sub(r"\s*\(Qism\s+\d+(?:\s*/\s*\d+)?\)\s*$", "", (raw_label or "").strip(), flags=re.IGNORECASE)
    # "Shaxs (1432–1481) — Bo'lim nomi (Birlamchi Manba va Xronologiya)" -> bo'lim darajasida dedup
    if " — " in cleaned:
        head_part, tail_part = cleaned.split(" — ", 1)
        tail_stripped = re.sub(r"\s*\((?:[^()]|\([^()]*\)){6,100}\)\s*$", "", tail_part).strip()
        if tail_stripped:
            cleaned = f"{head_part.strip()} — {tail_stripped}"
    return cleaned.strip()


def extract_parent_article_key(
    *,
    title: str = "",
    parent_key: str = "",
    doc_key: str = "",
) -> str:
    """
    Bir xil maqolaning bir nechta bo'laklarini va bir xil kichik bo'limning turli tahlil
    variantlarini bitta ota kalitga birlashtiradi (per-article / per-section deduplication).
    """
    base_title = _strip_dimension_suffix(title)
    norm_title = normalize_uzbek_text(base_title).lower().strip()
    if norm_title:
        return norm_title
    pk = (parent_key or "").strip()
    if pk:
        return normalize_uzbek_text(_strip_dimension_suffix(pk)).lower().strip()
    return (doc_key or "").strip().lower()


def _split_paragraph_sentences(paragraph: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def _wrap_long_unit(unit: str, max_len: int) -> List[str]:
    if len(unit) <= max_len:
        return [unit]
    words = unit.split()
    out: List[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_len:
            cur += " " + w
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def _extract_overlap_tail(prev_body: str, overlap_chars: int) -> str:
    if not prev_body or overlap_chars <= 0:
        return ""
    body = prev_body.strip()
    if len(body) <= overlap_chars:
        return body
    # Oxirgi 1 ta to'liq gap ~overlap_chars atrofida bo'lsa, shuni olamiz
    sentences = _split_paragraph_sentences(body)
    max_sent_overlap = max(overlap_chars + 25, 120)
    if sentences:
        last_sent = sentences[-1]
        if max(45, overlap_chars // 2) <= len(last_sent) <= max_sent_overlap:
            return last_sent
    tail = body[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 20:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def format_structured_fact_card(record: Dict[str, Any]) -> str:
    """
    Badiiy suvsiz, punktli Fakt-Karta tuzilmasini (`[Mavzu | Bo'lim]` + aniq faktlar /
    `Xato -> Sabab -> Yechim` / `Noto'g'ri kalka -> To'g'ri me'yor`) shakllantiradi.
    """
    if not isinstance(record, dict):
        return ""
    title = re.sub(r"\s+", " ", str(record.get("title") or record.get("sarlavha") or "").strip())
    section = re.sub(r"\s+", " ", str(record.get("section") or record.get("bolim") or "").strip())
    if title and section and section.lower() != title.lower():
        header = f"[{title} | {section}]"
    elif title:
        header = f"[{title}]"
    else:
        header = ""

    lines: List[str] = []
    if header:
        lines.append(header)

    err = str(record.get("error") or record.get("xato") or "").strip()
    cause = str(record.get("cause") or record.get("sabab") or "").strip()
    fix = str(record.get("fix") or record.get("yechim") or "").strip()
    wrong_f = str(record.get("wrong_form") or record.get("noto'g'ri") or "").strip()
    right_f = str(record.get("correct_form") or record.get("to'g'ri") or "").strip()
    rule = str(record.get("rule") or record.get("qoida") or "").strip()

    if err:
        lines.append(f"- Xato: {err}")
    if cause:
        lines.append(f"- Sabab: {cause}")
    if fix:
        lines.append(f"- Yechim: {fix}")
    if wrong_f:
        lines.append(f"- Noto'g'ri (kalka/xato): {wrong_f}")
    if right_f:
        lines.append(f"- To'g'ri me'yor: {right_f}")
    if rule:
        lines.append(f"- Qoida: {rule}")

    facts = record.get("facts") or record.get("bullets") or []
    if isinstance(facts, (list, tuple)):
        for item in facts:
            s = str(item or "").strip()
            if s:
                lines.append(s if s.startswith("-") else f"- {s}")
    elif isinstance(facts, str) and facts.strip():
        for ln in facts.splitlines():
            s = ln.strip()
            if s:
                lines.append(s if s.startswith("-") else f"- {s}")

    raw_body = str(record.get("text") or record.get("content") or "").strip()
    if raw_body:
        if header and raw_body.startswith(header):
            raw_body = raw_body[len(header) :].strip()
        if raw_body:
            lines.append(raw_body)

    return "\n".join(lines).strip()


def smart_chunk_rag_text(
    text: str,
    *,
    title: str = "",
    section: str = "",
    short_threshold: int = 1500,
    target_min: int = 600,
    target_max: int = 900,
    min_last_chunk: int = 200,
    overlap_chars: int = 100,
) -> List[str]:
    """
    Stage-4 Aqlli Bo'laklash (Smart Chunking):
    - `<= short_threshold` (1500) belgilik matnni bo'lmasdan 1 ta yaxlit yozuv qiladi.
    - Uzun matnlarni 600–900 belgi oralig'ida `\n\n` (xatboshi) va gap oxiri (`. `, `! `, `? `)
      chegaralaridan kesadi (jumla o'rtasidan kesmaydi).
    - Keyingi bo'lak boshida oldingi bo'lakning oxirgi ~100 belgisini (yoki oxirgi 1 gapini)
      overlap sifatida takrorlaydi.
    - Har bir bo'lak boshiga `[Sarlavha | Bo'lim]` yoki `[Sarlavha]` kontekst yorlig'ini qo'shadi.
    """
    cleaned = clean_rag_text(text)
    if not cleaned:
        return []

    clean_title = re.sub(r"\s+", " ", (title or "").strip())
    clean_section = re.sub(r"\s+", " ", (section or "").strip())
    if clean_title and clean_section and clean_section.lower() != clean_title.lower():
        prefix = f"[{clean_title} | {clean_section}]"
    elif clean_title:
        prefix = f"[{clean_title}]"
    else:
        prefix = ""

    def _apply_prefix(body_text: str) -> str:
        body_clean = body_text.strip()
        if not prefix:
            return body_clean
        if body_clean.startswith(prefix):
            return body_clean
        return f"{prefix}\n{body_clean}"

    if len(cleaned) <= max(200, int(short_threshold)):
        return [_apply_prefix(cleaned)]

    safe_max = max(350, int(target_max))
    safe_min = max(220, min(int(target_min), safe_max - 120))
    prefix_reserve = (len(prefix) + 1) if prefix else 0
    eff_max = max(280, safe_max - prefix_reserve)
    eff_min = max(180, min(safe_min - prefix_reserve, eff_max - 100))
    safe_overlap = max(0, min(int(overlap_chars), eff_max // 3))
    overlap_reserve = max(safe_overlap + 26, 122) if safe_overlap > 0 else 0

    # 1. Xatboshi va gap birliklariga ajratish
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    units: List[Tuple[str, str]] = []  # (unit_text, separator_before_if_continuing)
    for para in paragraphs:
        if len(para) <= eff_max:
            units.append((para, "\n\n"))
        else:
            sents = _split_paragraph_sentences(para)
            for s_idx, sent in enumerate(sents):
                sep = "\n\n" if s_idx == 0 else " "
                if len(sent) <= eff_max:
                    units.append((sent, sep))
                else:
                    for piece_idx, piece in enumerate(_wrap_long_unit(sent, eff_max)):
                        units.append((piece, sep if piece_idx == 0 else " "))

    if not units:
        return [_apply_prefix(cleaned)]

    # 2. Birliklarni 600–900 belgi oralig'ida yig'ish (keyingi bo'laklar uchun overlap joyini hisobga olib)
    raw_chunks: List[str] = []
    cur = ""
    for unit_text, unit_sep in units:
        chunk_cap = eff_max if not raw_chunks else max(240, eff_max - overlap_reserve)
        if not cur:
            cur = unit_text
            continue
        candidate = f"{cur}{unit_sep}{unit_text}"
        if len(candidate) <= chunk_cap:
            cur = candidate
        else:
            raw_chunks.append(cur)
            cur = unit_text
    if cur:
        raw_chunks.append(cur)

    # Oxirgi mayda qoldiq (< min_last_chunk) bo'lsa, target_max dan oshirmasdan oldingi bo'lakka qo'shamiz
    if len(raw_chunks) >= 2 and len(raw_chunks[-1]) < max(80, int(min_last_chunk)):
        prev_cap = eff_max if len(raw_chunks) == 2 else max(240, eff_max - overlap_reserve)
        merged = f"{raw_chunks[-2]}\n\n{raw_chunks[-1]}"
        if len(merged) <= prev_cap:
            raw_chunks[-2] = merged
            raw_chunks.pop()

    # 3. Overlap + Kontekst yorlig'i
    final_chunks: List[str] = []
    for idx, body in enumerate(raw_chunks):
        if idx > 0 and safe_overlap > 0:
            overlap_str = _extract_overlap_tail(raw_chunks[idx - 1], safe_overlap)
            if overlap_str and not body.startswith(overlap_str):
                body_with_overlap = f"{overlap_str} {body}"
            else:
                body_with_overlap = body
        else:
            body_with_overlap = body
        final_chunks.append(_apply_prefix(body_with_overlap))

    return final_chunks


def _configure_rag_connection(
    conn: sqlite3.Connection,
    *,
    temp_store_file: bool = True,
    ensure_wal: bool = False,
) -> None:
    conn.row_factory = sqlite3.Row
    # busy_timeout HAR DOIM birinchi o'rnatilishi shart — aks holda keyingi PRAGMA'lar
    # parallel yozuv paytida darhol "database is locked" xatosini beradi!
    conn.execute("PRAGMA busy_timeout=15000;")
    if ensure_wal:
        try:
            cur_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            if cur_mode != "wal":
                conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.OperationalError:
            pass
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(f"PRAGMA temp_store={'FILE' if temp_store_file else 'MEMORY'};")
    conn.execute("PRAGMA mmap_size=0;")
    conn.execute("PRAGMA cache_size=-4000;")


def get_rag_connection(
    skip_auto_init: bool = False,
    *,
    temp_store_file: bool = True,
    db_path_override: Optional[str] = None,
) -> sqlite3.Connection:
    db_path = os.path.abspath(db_path_override) if db_path_override else get_rag_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    cur_sig = _get_db_file_sig(db_path)
    cached_sig = _INITIALIZED_PATH_SIGS.get(db_path)
    inode_changed = bool(
        cur_sig is not None
        and cached_sig is not None
        and (cur_sig[0] != cached_sig[0] or cur_sig[1] != cached_sig[1])
    )
    need_init = (
        cur_sig is None
        or cur_sig[2] < 4096
        or (db_path not in _INITIALIZED_PATHS)
        or inode_changed
    )
    if need_init and not skip_auto_init:
        init_offline_rag_db(db_path_override=db_path)
        cur_sig = _get_db_file_sig(db_path)
        cached_sig = _INITIALIZED_PATH_SIGS.get(db_path)

    conn = sqlite3.connect(db_path, timeout=20.0)
    _configure_rag_connection(conn, temp_store_file=temp_store_file, ensure_wal=False)

    # In-place fayl ustidan yozish (masalan shutil.copyfile / backup tiklash) inode ni o'zgartirmasligi mumkin;
    # hajm/mtime o'zgarganda tezkor PRAGMA sxema tekshiruvi bilan eski bazani ushlaymiz.
    if (
        not skip_auto_init
        and cur_sig is not None
        and (cached_sig is None or cur_sig[2] != cached_sig[2] or cur_sig[3] != cached_sig[3])
    ):
        if _is_rag_schema_current(conn):
            with _INIT_LOCK:
                _INITIALIZED_PATH_SIGS[db_path] = cur_sig
        else:
            print(
                f"[OfflineRAG] Baza fayli o'zgargan va eskirgan sxema aniqlandi ({db_path}); "
                "xavfsiz migratsiya qayta ishga tushirilmoqda..."
            )
            conn.close()
            _invalidate_initialized_db_cache(db_path)
            init_offline_rag_db(db_path_override=db_path)
            conn = sqlite3.connect(db_path, timeout=20.0)
            _configure_rag_connection(conn, temp_store_file=temp_store_file, ensure_wal=False)

    return conn


def init_offline_rag_db(
    *,
    db_path_override: Optional[str] = None,
    seed_curated: bool = True,
) -> None:
    """
    `offline_rag.db` jadvallarini yaratadi, Stage-4 `stemmed_text`/`parent_key`/`content_hash`
    ustunlariga xavfsiz migratsiya qiladi va tasdiqlangan bilimlarni idempotent saqlaydi.
    """
    db_path = os.path.abspath(db_path_override) if db_path_override else get_rag_db_path()
    with _INIT_LOCK:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=20.0)
        try:
            _configure_rag_connection(conn, temp_store_file=True, ensure_wal=True)
            cur = conn.cursor()

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_key TEXT UNIQUE NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'tech_official',
                    category TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'Tasdiqlangan Manba',
                    version TEXT NOT NULL DEFAULT '2026.1',
                    title TEXT NOT NULL,
                    keywords TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    code_sample TEXT DEFAULT '',
                    code_lang TEXT DEFAULT 'text',
                    verified INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    parent_key TEXT DEFAULT '',
                    section TEXT DEFAULT '',
                    stemmed_text TEXT DEFAULT '',
                    content_hash TEXT DEFAULT ''
                );
                """
            )

            # Mavjud jadvallarni Stage-4 ustunlariga xavfsiz migratsiya qilish
            existing_cols = {
                str(r[1]) for r in cur.execute("PRAGMA table_info(rag_documents);").fetchall()
            }
            for col_name, col_def in (
                ("parent_key", "TEXT DEFAULT ''"),
                ("section", "TEXT DEFAULT ''"),
                ("stemmed_text", "TEXT DEFAULT ''"),
                ("content_hash", "TEXT DEFAULT ''"),
            ):
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE rag_documents ADD COLUMN {col_name} {col_def};")

            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_domain ON rag_documents(domain);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_parent_key ON rag_documents(parent_key);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_content_hash ON rag_documents(content_hash);")

            fts_cols = {
                str(r[1]) for r in cur.execute("PRAGMA table_info(rag_fts);").fetchall()
            }
            fts_needs_rebuild = bool(fts_cols) and ("stemmed_text" not in fts_cols)
            if fts_needs_rebuild:
                cur.execute("DROP TABLE IF EXISTS rag_fts;")

            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
                    title,
                    category,
                    domain,
                    source,
                    keywords,
                    content,
                    code_sample,
                    stemmed_text,
                    tokenize='unicode61 remove_diacritics 2'
                );
                """
            )

            changed = False
            if seed_curated:
                now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
                existing_by_key = {
                    row["doc_key"]: dict(row)
                    for row in cur.execute(
                        "SELECT id, doc_key, content, title, source, domain, category, keywords, code_sample, stemmed_text, parent_key, content_hash FROM rag_documents"
                    ).fetchall()
                }

                for doc_key, domain, category, source, title, keywords, content, code_sample, code_lang in CURATED_OFFLINE_DOCUMENTS:
                    stemmed_val = build_stemmed_text(f"{title} {category} {keywords} {content} {code_sample}")
                    c_hash = compute_rag_fingerprint(content)
                    p_key = extract_parent_article_key(title=title, parent_key=doc_key, doc_key=doc_key)
                    prev = existing_by_key.get(doc_key)
                    if prev is None:
                        cur.execute(
                            """
                            INSERT INTO rag_documents
                            (doc_key, domain, category, source, version, title, keywords, content, code_sample, code_lang, verified, created_at, parent_key, section, stemmed_text, content_hash)
                            VALUES (?, ?, ?, ?, '2026.1', ?, ?, ?, ?, ?, 1, ?, ?, '', ?, ?)
                            """,
                            (doc_key, domain, category, source, title, keywords, content, code_sample, code_lang, now, p_key, stemmed_val, c_hash),
                        )
                        new_id = cur.lastrowid
                        cur.execute(
                            """
                            INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (new_id, title, category, domain, source, keywords, content, code_sample, stemmed_val),
                        )
                        changed = True
                    elif (
                        prev.get("title") != title
                        or prev.get("content") != content
                        or prev.get("source") != source
                        or prev.get("domain") != domain
                        or prev.get("keywords") != keywords
                        or prev.get("code_sample") != code_sample
                        or prev.get("stemmed_text") != stemmed_val
                        or prev.get("parent_key") != p_key
                        or prev.get("content_hash") != c_hash
                    ):
                        doc_id = prev["id"]
                        cur.execute(
                            """
                            UPDATE rag_documents
                            SET domain = ?, category = ?, source = ?, title = ?, keywords = ?, content = ?, code_sample = ?, code_lang = ?, verified = 1, parent_key = ?, stemmed_text = ?, content_hash = ?
                            WHERE id = ?
                            """,
                            (domain, category, source, title, keywords, content, code_sample, code_lang, p_key, stemmed_val, c_hash, doc_id),
                        )
                        cur.execute("DELETE FROM rag_fts WHERE rowid = ?", (doc_id,))
                        cur.execute(
                            """
                            INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (doc_id, title, category, domain, source, keywords, content, code_sample, stemmed_val),
                        )
                        changed = True

            # FTS sinxronligi bo'sh yoki sxema yangilangan bo'lsa tiklash
            fts_cnt = cur.execute("SELECT COUNT(*) FROM rag_fts").fetchone()[0]
            doc_cnt = cur.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
            if fts_needs_rebuild or (doc_cnt > 0 and fts_cnt != doc_cnt):
                cur.execute("DELETE FROM rag_fts")
                for row in cur.execute(
                    "SELECT id, title, category, domain, source, keywords, content, code_sample, stemmed_text, parent_key, content_hash FROM rag_documents"
                ).fetchall():
                    st_val = (row["stemmed_text"] or "").strip()
                    if not st_val:
                        st_val = build_stemmed_text(
                            f"{row['title']} {row['category']} {row['keywords'] or ''} {row['content']} {row['code_sample'] or ''}"
                        )
                        p_val = row["parent_key"] or extract_parent_article_key(title=row["title"])
                        h_val = row["content_hash"] or compute_rag_fingerprint(row["content"])
                        cur.execute(
                            "UPDATE rag_documents SET stemmed_text = ?, parent_key = ?, content_hash = ? WHERE id = ?",
                            (st_val, p_val, h_val, row["id"]),
                        )
                    cur.execute(
                        """
                        INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["id"],
                            row["title"],
                            row["category"],
                            row["domain"],
                            row["source"],
                            row["keywords"] or "",
                            row["content"],
                            row["code_sample"] or "",
                            st_val,
                        ),
                    )
                changed = True

            # ------------------------------------------------------------------
            # 2-BOSQICH / PHASE 2.1: Texnik RAG (`tech_docs` + `tech_docs_fts`) —
            # `uzvikipediya` (`rag_documents`/`rag_fts`) dan alohida jadval,
            # `stemmed_text` va `parent_key` ustunlari bilan xavfsiz migratsiya.
            # ------------------------------------------------------------------
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS tech_docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_key TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL CHECK(category IN ('backend', 'frontend', 'security', 'devops')),
                    title TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'Murod Studio Texnik Baza',
                    content_hash TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    parent_key TEXT DEFAULT '',
                    stemmed_text TEXT DEFAULT ''
                );
                """
            )
            existing_tech_cols = {
                str(r[1]) for r in cur.execute("PRAGMA table_info(tech_docs);").fetchall()
            }
            for t_col, t_def in (
                ("parent_key", "TEXT DEFAULT ''"),
                ("stemmed_text", "TEXT DEFAULT ''"),
            ):
                if t_col not in existing_tech_cols:
                    cur.execute(f"ALTER TABLE tech_docs ADD COLUMN {t_col} {t_def};")
                    changed = True

            cur.execute("CREATE INDEX IF NOT EXISTS idx_tech_docs_category ON tech_docs(category);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_tech_docs_hash ON tech_docs(content_hash);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_tech_docs_parent_key ON tech_docs(parent_key);")

            tech_fts_cols = {
                str(r[1]) for r in cur.execute("PRAGMA table_info(tech_docs_fts);").fetchall()
            }
            tech_fts_needs_rebuild = bool(tech_fts_cols) and ("stemmed_text" not in tech_fts_cols)
            if tech_fts_needs_rebuild:
                cur.execute("DROP TABLE IF EXISTS tech_docs_fts;")
                changed = True

            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS tech_docs_fts USING fts5(
                    category,
                    title,
                    tags,
                    content,
                    stemmed_text,
                    tokenize='unicode61 remove_diacritics 2'
                );
                """
            )

            if seed_curated:
                from seed_tech_rag import TECH_RAG_SEED_DOCS

                now_tech = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
                existing_tech = {
                    str(row["doc_key"]): dict(row)
                    for row in cur.execute(
                        "SELECT id, doc_key, category, title, tags, content, source, content_hash, parent_key, stemmed_text FROM tech_docs"
                    ).fetchall()
                }
                for t_key, t_cat, t_title, t_tags, t_content, t_source in TECH_RAG_SEED_DOCS:
                    t_hash = compute_rag_fingerprint(f"{t_cat}|{t_title}|{t_content}")
                    t_parent = extract_parent_article_key(title=t_title, parent_key=t_key, doc_key=t_key)
                    t_stemmed = build_stemmed_text(f"{t_title} {t_tags} {t_content}", max_tokens=200)
                    prev_t = existing_tech.get(t_key)
                    if prev_t is None:
                        cur.execute(
                            """
                            INSERT INTO tech_docs
                            (doc_key, category, title, tags, content, source, content_hash, created_at, parent_key, stemmed_text)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (t_key, t_cat, t_title, t_tags, t_content, t_source, t_hash, now_tech, t_parent, t_stemmed),
                        )
                        new_tid = cur.lastrowid
                        cur.execute(
                            """
                            INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (new_tid, t_cat, t_title, t_tags, t_content, t_stemmed),
                        )
                        changed = True
                    elif (
                        prev_t.get("category") != t_cat
                        or prev_t.get("title") != t_title
                        or prev_t.get("tags") != t_tags
                        or prev_t.get("content") != t_content
                        or prev_t.get("source") != t_source
                        or prev_t.get("content_hash") != t_hash
                        or prev_t.get("parent_key") != t_parent
                        or prev_t.get("stemmed_text") != t_stemmed
                    ):
                        tid = int(prev_t["id"])
                        cur.execute(
                            """
                            UPDATE tech_docs
                            SET category = ?, title = ?, tags = ?, content = ?, source = ?, content_hash = ?, parent_key = ?, stemmed_text = ?
                            WHERE id = ?
                            """,
                            (t_cat, t_title, t_tags, t_content, t_source, t_hash, t_parent, t_stemmed, tid),
                        )
                        cur.execute("DELETE FROM tech_docs_fts WHERE rowid = ?", (tid,))
                        cur.execute(
                            """
                            INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (tid, t_cat, t_title, t_tags, t_content, t_stemmed),
                        )
                        changed = True

            # Eskirgan (stemmed_text/parent_key bo'sh) mavjud yozuvlarni xavfsiz backfill qilish (ma'lumot yo'qolmaydi)
            missing_tech_meta = cur.execute(
                "SELECT id, doc_key, category, title, tags, content, parent_key, stemmed_text FROM tech_docs WHERE COALESCE(stemmed_text, '') = '' OR COALESCE(parent_key, '') = ''"
            ).fetchall()
            if missing_tech_meta:
                for mrow in missing_tech_meta:
                    m_parent = (mrow["parent_key"] or "").strip() or extract_parent_article_key(
                        title=str(mrow["title"] or ""),
                        doc_key=str(mrow["doc_key"] or ""),
                    )
                    m_stemmed = (mrow["stemmed_text"] or "").strip() or build_stemmed_text(
                        f"{mrow['title']} {mrow['tags'] or ''} {mrow['content']}",
                        max_tokens=200,
                    )
                    cur.execute(
                        "UPDATE tech_docs SET parent_key = ?, stemmed_text = ? WHERE id = ?",
                        (m_parent, m_stemmed, int(mrow["id"])),
                    )
                tech_fts_needs_rebuild = True
                changed = True

            tech_doc_cnt = int(cur.execute("SELECT COUNT(*) FROM tech_docs").fetchone()[0])
            tech_fts_cnt = int(cur.execute("SELECT COUNT(*) FROM tech_docs_fts").fetchone()[0])
            if tech_fts_needs_rebuild or (tech_doc_cnt > 0 and tech_fts_cnt != tech_doc_cnt):
                cur.execute("DELETE FROM tech_docs_fts")
                for trow in cur.execute(
                    "SELECT id, category, title, tags, content, stemmed_text FROM tech_docs"
                ).fetchall():
                    t_st = (trow["stemmed_text"] or "").strip() or build_stemmed_text(
                        f"{trow['title']} {trow['tags'] or ''} {trow['content']}",
                        max_tokens=200,
                    )
                    cur.execute(
                        """
                        INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (trow["id"], trow["category"], trow["title"], trow["tags"] or "", trow["content"], t_st),
                    )
                changed = True

            if changed:
                conn.commit()
            needs_corpus_bootstrap = bool(
                os.path.abspath(db_path) == os.path.abspath(RAG_DB_PATH)
                and seed_curated
                and doc_cnt < 200
            )
            init_ok = True
        except Exception:
            init_ok = False
            raise
        finally:
            conn.close()
        if init_ok:
            _INITIALIZED_PATHS.add(db_path)
            final_sig = _get_db_file_sig(db_path)
            if final_sig is not None:
                _INITIALIZED_PATH_SIGS[db_path] = final_sig

    if needs_corpus_bootstrap:
        corpus_jsonl = os.path.join(os.path.dirname(db_path), "fact_cards_corpus.jsonl")
        if os.path.isfile(corpus_jsonl):
            try:
                from import_rag_corpus import import_rag_corpus
                import_rag_corpus(
                    input_path=corpus_jsonl,
                    db_path=db_path,
                    seed_curated=False,
                )
            except Exception as exc:
                print(f"[OfflineRAG] fact_cards_corpus.jsonl avto-yuklash ogohlantirishi: {exc}")


def _expand_query_terms(query: str) -> List[str]:
    nlp = analyze_uzbek_query(query)
    stems = nlp.get("stems", [])
    norm_q = nlp.get("normalized_query", query).lower()

    expanded_set: set[str] = set()

    def _add_term(raw_tok: str) -> None:
        clean = re.sub(r"[^a-zA-Z0-9]", "", (raw_tok or "").lower())
        if len(clean) >= 3 and clean not in MULTILINGUAL_STOPWORDS and clean not in CONVERSATIONAL_NOISE_WORDS:
            expanded_set.add(f'"{clean}"*')

    for s in stems:
        _add_term(s)
        _add_term(uzbek_stem_token(s))
        clean_key = re.sub(r"[^a-zA-Z0-9']", "", s.lower())
        for syn in TECHNICAL_SYNONYMS.get(clean_key, ()):
            _add_term(syn)
        for syn in lookup_russian_tech_synonyms(clean_key):
            _add_term(syn)

    for w in re.findall(r"[a-zA-Z0-9']+", norm_q):
        w_clean = w.strip("'")
        if len(w_clean) < 3 or w_clean in MULTILINGUAL_STOPWORDS or w_clean in CONVERSATIONAL_NOISE_WORDS:
            continue
        _add_term(w_clean)
        w_stem = uzbek_stem_token(w_clean)
        _add_term(w_stem)
        for syn in TECHNICAL_SYNONYMS.get(w_clean, ()):
            _add_term(syn)
        for syn in TECHNICAL_SYNONYMS.get(w_stem, ()):
            _add_term(syn)
        for syn in lookup_russian_tech_synonyms(w_clean):
            _add_term(syn)
        for syn in lookup_russian_tech_synonyms(w_stem):
            _add_term(syn)

    return list(expanded_set)[:18]


_OFFLINE_RAG_META_COMPLAINT_RE = re.compile(
    r"(?:"
    r"\b(?:uzilgan\s+oxirgi|kelgan\s+joyidan|davom\s+ettir)\b"
    r"|\b(?:kod|buni|shuni|uni)\s+(?:demadim|so'?ramadim|soramadim)\b"
    r")",
    re.IGNORECASE,
)


def search_offline_rag(
    query: str,
    top_k: int = 2,
    domains: Optional[Sequence[str]] = None,
    *,
    db_path_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    `offline_rag.db` FTS5 bazasidan Stage-1/Stage-4 filtrlari (Skip + Query Normalizer +
    O'zbekcha stemmer + BM25 reyting + har bir maqoladan faqat 1 ta eng yuqori balli bo'lak)
    bilan qidiradi.
    """
    from pipeline_router import MAX_RAG_DOCS, is_live_news_query, normalize_rag_query, should_skip_rag

    raw_q_orig = (query or "").strip()
    raw_q = (
        transliterate_to_latin(raw_q_orig)
        if re.search(r"[\u0400-\u04ff]", raw_q_orig)
        else raw_q_orig
    )
    skip_now, _ = should_skip_rag(raw_q, mode=None)
    if skip_now or is_live_news_query(raw_q):
        return []

    q_low = normalize_uzbek_text(raw_q).lower().strip()
    if not q_low or len(q_low) < 4:
        return []

    # Faqat haqiqiy davom ettirish / meta-e'tiroz buyruqlarini bloklaymiz —
    # "Salom, SQLite FTS5 qanday ishlaydi?" yoki "Bilasanmi, JWT..." kabi so'rovlarni o'tkazamiz!
    if _OFFLINE_RAG_META_COMPLAINT_RE.search(q_low):
        return []

    normalized_q = normalize_rag_query(raw_q)
    if not normalized_q or len(normalized_q) < 3:
        return []

    safe_top_k = max(1, min(int(top_k or MAX_RAG_DOCS), MAX_RAG_DOCS))
    terms = _expand_query_terms(normalized_q)
    if not terms:
        return []

    fts_match_query = " OR ".join(terms)
    domain_filter = [d.strip() for d in (domains or []) if d and d.strip()]
    fetch_limit = max(16, safe_top_k * 8)

    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        cur = conn.cursor()
        if domain_filter:
            placeholders = ",".join("?" for _ in domain_filter)
            sql = f"""
                SELECT
                    d.id,
                    d.doc_key,
                    d.domain,
                    d.category,
                    d.source,
                    d.version,
                    d.title,
                    d.keywords,
                    d.content,
                    d.code_sample,
                    d.code_lang,
                    d.verified,
                    d.parent_key,
                    d.section,
                    d.stemmed_text,
                    bm25(rag_fts, 3.0, 1.5, 1.0, 1.0, 2.5, 1.0, 1.2, 2.0) AS score
                FROM rag_fts
                JOIN rag_documents d ON d.id = rag_fts.rowid
                WHERE rag_fts MATCH ? AND d.domain IN ({placeholders})
                ORDER BY score ASC
                LIMIT ?;
            """
            params = (fts_match_query, *domain_filter, fetch_limit)
        else:
            sql = """
                SELECT
                    d.id,
                    d.doc_key,
                    d.domain,
                    d.category,
                    d.source,
                    d.version,
                    d.title,
                    d.keywords,
                    d.content,
                    d.code_sample,
                    d.code_lang,
                    d.verified,
                    d.parent_key,
                    d.section,
                    d.stemmed_text,
                    bm25(rag_fts, 3.0, 1.5, 1.0, 1.0, 2.5, 1.0, 1.2, 2.0) AS score
                FROM rag_fts
                JOIN rag_documents d ON d.id = rag_fts.rowid
                WHERE rag_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?;
            """
            params = (fts_match_query, fetch_limit)
        raw_rows = [dict(r) for r in cur.execute(sql, params).fetchall()]
    except Exception:
        raw_rows = []
    finally:
        conn.close()

    norm_q_low = normalize_uzbek_text(normalized_q).lower()
    wants_js = any(
        w in norm_q_low
        for w in (
            "javascript", "js", "node.js", "fetch", "debounce", "throttle",
            "closure", "memory leak", "event loop", "map", "filter", "reduce",
            "hoisting", "promise",
        )
    )
    wants_python = any(w in norm_q_low for w in ("python", "asyncio", "fastapi", "def "))

    query_raw_words = {
        w.strip("'") for w in re.findall(r"[a-z0-9']+", norm_q_low)
        if len(w.strip("'")) >= 3 and w.strip("'") not in MULTILINGUAL_STOPWORDS and w.strip("'") not in CONVERSATIONAL_NOISE_WORDS
    }
    if not query_raw_words:
        return []

    generic_lang_words = {
        "javascript", "python", "dasturlash", "algoritmlar", "hujjat", "qism",
        "farqi", "farq", "arxitektura", "arxitekturasi", "qoida", "qoidalari",
        "asosiy", "tizim", "loyiha", "kod", "funksiya", "funksiyalari", "usul",
        "usuli", "mezon", "tanlash", "misol", "jumla", "jumlada", "qisqa",
        "yaxshi", "yomon", "muammo", "yechim", "ishlash", "tushuntir", "afzallik",
        "kamchilik", "nima", "qanday", "qaysi", "jamoa", "kichik", "katta",
        "o'zbek", "ozbek", "o'zbekcha", "ozbekcha", "tili", "tilida", "faktlar",
        "bo'lib", "bolib", "bo'ldi", "boldi", "bo'ladi", "boladi", "bo'lgan", "bolgan",
        "o'tgan", "otgan", "kecha", "bugun", "ertaga", "nechchi", "necha", "qancha",
        "qachon", "qayerda", "hisob", "hisobi", "hisoblanadi", "hisoblanad", "mavjud",
        "berilgan", "atalgan", "tanilgan", "mashhur", "laqab", "laqabi", "laqabli",
        "unvon", "unvoni", "kimga", "kimni", "kimning", "kimdan", "deyiladi", "ataladi",
        "tarixda", "tarixdagi",
    }

    _GENERIC_ENTITY_TITLES = {
        "sulton", "amir", "mirzo", "shoh", "xon", "bek", "hoji", "xoja", "xo'ja",
        "vazir", "prezident", "hokim", "olim", "shoir", "yozuvchi", "sarkarda",
        "hukmdor", "davlat", "imperiya", "imperiyasi", "tarix", "tarixi", "yangi",
        "eski", "buyuk", "qadimgi", "zamonaviy", "o'zbekiston", "ozbekiston",
        "turkiston", "jahon", "sharq", "g'arb", "garb", "harakat", "harakati",
        "dastur", "dasturi", "qonun", "qonuni", "tizim", "tizimi", "markaz",
        "shahar", "shahri", "viloyat", "viloyati", "tuman", "tumani", "kitob",
        "asar", "asari", "ilmiy", "nazariya", "nazariyasi", "uslub", "usuli",
        "ibn", "abu", "ali", "muhammad", "ahmad",
    }
    _KNOWN_SUBJECT_ALIASES = {
        "avitsenna": {"sino"},
        "fatih": {"fotih"},
        "mehmet": {"mehmed"},
        "sohibqiron": {"temur"},
        "behbudiy": {"jadidchilik"},
        "avloniy": {"jadidchilik"},
        "fitrat": {"jadidchilik"},
        "cholpon": {"jadidchilik"},
        "cho'lpon": {"jadidchilik"},
        "qodiriy": {"jadidchilik"},
        "munavvar": {"jadidchilik"},
        "taragay": {"ulugbek", "ulug'bek"},
        "tarag'ay": {"ulugbek", "ulug'bek"},
    }
    is_who_is_query = bool(
        re.search(
            r"\b(?:kim|kimdir|kimlar|kim\s+bo'?lgan|kim\s+bolgan|kim\s+edi|kto\s+takoy)\b",
            q_low,
            re.IGNORECASE,
        )
    )

    # Har bir so'rov so'zining barcha morfologik va ko'p tilli variantlari (1 so'z = 1 birlik)
    qword_variants_map: Dict[str, set[str]] = {}
    specific_qwords: set[str] = set()
    core_entity_qwords: set[str] = set()
    for qw in query_raw_words:
        q_stem = uzbek_stem_token(qw)
        variants = {qw, qw.replace("'", "")}
        if len(q_stem.replace("'", "")) >= 3:
            variants.add(q_stem)
            variants.add(q_stem.replace("'", ""))
        for alias_k in list(variants):
            if alias_k in _KNOWN_SUBJECT_ALIASES:
                variants.update(_KNOWN_SUBJECT_ALIASES[alias_k])
            ru_syns = lookup_russian_tech_synonyms(alias_k)
            if ru_syns:
                variants.update(s.replace("'", "") for s in ru_syns if len(s.replace("'", "")) >= 3)
        qword_variants_map[qw] = variants
        if not (variants & generic_lang_words):
            specific_qwords.add(qw)
            if not (variants & _GENERIC_ENTITY_TITLES):
                core_entity_qwords.add(qw)

    def _expand_doc_token_set(text_val: str) -> set[str]:
        norm_val = normalize_uzbek_text(text_val).lower()
        toks: set[str] = set()
        for w in re.findall(r"[a-z0-9']+", norm_val):
            wc = w.strip("'")
            if len(wc) < 3 or wc in UZBEK_STOPWORDS:
                continue
            toks.add(wc)
            toks.add(wc.replace("'", ""))
            ws = uzbek_stem_token(wc)
            if len(ws.replace("'", "")) >= 3:
                toks.add(ws)
                toks.add(ws.replace("'", ""))
        return toks

    wants_uzbek_lang = (
        (len(domain_filter) == 1 and domain_filter[0] == "uzbek_lang")
        or is_uzbek_lang_query(raw_q)
    )

    filtered: List[Dict[str, Any]] = []
    for r in raw_rows:
        row_domain = str(r.get("domain") or "").strip().lower()
        if row_domain == "uzbek_lang" and not wants_uzbek_lang:
            continue
        cat_low = (r.get("category") or "").lower()
        if wants_js and not wants_python and "python" in cat_low:
            continue
        if wants_python and not wants_js and "javascript" in cat_low:
            continue

        pure_title_words = _expand_doc_token_set(r.get("title", ""))
        kw_words = _expand_doc_token_set(r.get("keywords", ""))
        title_words = pure_title_words | kw_words
        content_words = _expand_doc_token_set(r.get("content", ""))
        stemmed_col = (r.get("stemmed_text") or "").strip()
        if stemmed_col:
            content_words.update(t for t in stemmed_col.split() if len(t) >= 3)
        all_doc_words = title_words | content_words

        specific_title_matches = {
            qw for qw in specific_qwords if (qword_variants_map[qw] - generic_lang_words) & title_words
        }
        specific_body_matches = {
            qw for qw in specific_qwords if (qword_variants_map[qw] - generic_lang_words) & content_words
        }
        any_title_matches = {
            qw for qw in query_raw_words if qword_variants_map[qw] & title_words
        }

        # ZERO-POISONING ENTITY PRECISION GATE:
        # 1) "sulton sulaymon kim" -> "sulton" umumiy unvon, "sulaymon" esa asosiy shaxs nomi.
        #    Agar asosiy shaxs/obyekt so'zlari (`core_entity_qwords`) hujjatda umuman uchramasa — RAD ET!
        if core_entity_qwords:
            core_pure_title_matches = {
                qw for qw in core_entity_qwords
                if (qword_variants_map[qw] - generic_lang_words - _GENERIC_ENTITY_TITLES) & pure_title_words
            }
            core_any_doc_matches = {
                qw for qw in core_entity_qwords
                if (qword_variants_map[qw] - generic_lang_words - _GENERIC_ENTITY_TITLES) & all_doc_words
            }
            if not core_any_doc_matches:
                continue
            # 2) "chingizxon kim" / "sulton sulaymon kim" / "boyazid kim" kabi shaxs savollarida:
            #    so'ralgan shaxsning o'zi maqola SARLAVHASIDA (yoki aniq sinonim-alias orqali) bo'lishi shart!
            #    Boshqa hukmdor kartasining matnida raqib sifatida tilga olingani uchun karta o'g'irlanmasin.
            if is_who_is_query:
                if not core_pure_title_matches:
                    continue
                if len(core_entity_qwords) >= 2 and len(core_any_doc_matches) < len(core_entity_qwords):
                    continue

        # 3) 10-BOSQICH Shaxs/Nisba aniqlik filtri ("Mirzo Qutbiddin al-Xorazmiy" -> faqat "al-Xorazmiy"
        #    mos kelgani uchun IX asr Muhammad al-Xorazmiy maqolasi kontekstga tiqilmasin, "kim" bo'lmasa ham!)
        from pipeline_router import evaluate_rag_entity_specificity
        entity_spec = evaluate_rag_entity_specificity(
            raw_q,
            title=str(r.get("title") or ""),
            content=str(r.get("content") or ""),
            keywords=str(r.get("keywords") or ""),
        )
        if entity_spec.get("entity_mismatch"):
            continue

        if (
            not specific_title_matches
            and len(specific_body_matches) < 2
            and not (any_title_matches and len(query_raw_words) == 1)
        ):
            continue

        core_bonus = (
            len(
                {
                    qw for qw in core_entity_qwords
                    if (qword_variants_map[qw] - generic_lang_words - _GENERIC_ENTITY_TITLES) & pure_title_words
                }
            )
            * 3
            if core_entity_qwords
            else 0
        )
        r["_match_count"] = core_bonus + len(specific_title_matches) * 2 + len(specific_body_matches)
        r["_normalized_query"] = normalized_q
        r["_parent_article_key"] = extract_parent_article_key(
            title=str(r.get("title") or ""),
            parent_key=str(r.get("parent_key") or ""),
            doc_key=str(r.get("doc_key") or ""),
        )
        filtered.append(r)

    if not filtered:
        return []

    # Data Science IR Reranking: Okapi BM25+ + Phrase Proximity + Weighted RRF
    q_ir_tokens = tokenize_ir(normalized_q, remove_stopwords=True, stem=True)
    doc_ir_tokens = [
        tokenize_ir(
            f"{r.get('title', '')} {r.get('keywords', '')} {str(r.get('content', ''))[:900]}",
            remove_stopwords=True,
            stem=True,
        )
        for r in filtered
    ]
    bm25_plus_vals = bm25_plus_scores(q_ir_tokens, doc_ir_tokens)
    prox_vals = [compute_proximity_score(q_ir_tokens, dt) for dt in doc_ir_tokens]

    idx_range = list(range(len(filtered)))
    rank_match = [str(i) for i in sorted(idx_range, key=lambda j: (-int(filtered[j].get("_match_count") or 0), float(filtered[j].get("score") or 0.0)))]
    rank_fts = [str(i) for i in sorted(idx_range, key=lambda j: float(filtered[j].get("score") or 0.0))]
    rank_bm25p = [str(i) for i in sorted(idx_range, key=lambda j: bm25_plus_vals[j], reverse=True) if bm25_plus_vals[i] > 0.0]
    rank_prox = [str(i) for i in sorted(idx_range, key=lambda j: prox_vals[j], reverse=True) if prox_vals[i] > 0.0]
    rrf_map = reciprocal_rank_fusion(
        [(rank_match, 1.6), (rank_fts, 1.2), (rank_bm25p, 1.1), (rank_prox, 0.9)],
        k=60,
    )
    for i, r in enumerate(filtered):
        r["bm25_plus"] = round(float(bm25_plus_vals[i]), 4)
        r["proximity_score"] = round(float(prox_vals[i]), 4)
        r["rrf_score"] = float(rrf_map.get(str(i), 0.0))

    filtered.sort(
        key=lambda item: (
            -float(item.get("rrf_score") or 0.0),
            -int(item.get("_match_count") or 0),
            float(item.get("score") or 0.0),
        )
    )

    # Bir xil ota maqoladan ko'pi bilan 1 ta (eng yuqori balli) bo'lakni qoldiramiz
    deduped_by_article: List[Dict[str, Any]] = []
    seen_articles: set[str] = set()
    for cand in filtered:
        art_key = cand.get("_parent_article_key") or ""
        if art_key and art_key in seen_articles:
            continue
        if art_key:
            seen_articles.add(art_key)
        deduped_by_article.append(cand)

    if not deduped_by_article:
        return []

    # Sifat chegarasi: past balli aloqasiz 2-maqolani tashlab yuboramiz
    top_item = deduped_by_article[0]
    top_match = int(top_item.get("_match_count", 0))
    top_bm25_abs = abs(float(top_item.get("score") or 0.0))

    quality_pool: List[Dict[str, Any]] = [top_item]
    for cand in deduped_by_article[1:]:
        cand_match = int(cand.get("_match_count", 0))
        cand_bm25_abs = abs(float(cand.get("score") or 0.0))
        if cand_match < max(2, int(top_match * 0.5)):
            continue
        if top_bm25_abs > 0 and cand_bm25_abs < top_bm25_abs * 0.45:
            continue
        quality_pool.append(cand)

    # MMR diversifikatsiyasi: deyarli bir xil matnli takroriy bo'laklarni chiqarib tashlaydi
    return mmr_select(
        quality_pool,
        top_k=safe_top_k,
        score_fn=lambda c: float(c.get("rrf_score") or 0.0) + 0.002 * float(c.get("_match_count") or 0),
        text_fn=lambda c: f"{c.get('title', '')} {str(c.get('content', ''))[:500]}",
        lambda_param=0.80,
        hard_dedup_sim=0.84,
    )


def get_all_offline_documents(limit: int = 200, domain: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_rag_connection()
    try:
        cur = conn.cursor()
        lim = max(1, min(int(limit or 200), 500))
        if domain:
            rows = cur.execute(
                """
                SELECT id, doc_key, domain, category, source, version, title, keywords, content, code_sample, verified, created_at, parent_key, section
                FROM rag_documents WHERE domain = ? ORDER BY id DESC LIMIT ?
                """,
                (domain, lim),
            ).fetchall()
        else:
            rows = cur.execute(
                """
                SELECT id, doc_key, domain, category, source, version, title, keywords, content, code_sample, verified, created_at, parent_key, section
                FROM rag_documents ORDER BY id DESC LIMIT ?
                """,
                (lim,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def ingest_offline_document(
    title: str,
    category: str,
    full_text: str,
    *,
    domain: str = "custom_user",
    source: str = "Foydalanuvchi Hujjati",
    section: str = "",
    chunk_size: int = 800,
    overlap: int = 100,
    short_threshold: int = 1500,
    replace_existing: bool = True,
    db_path_override: Optional[str] = None,
) -> int:
    """
    Hujjatni `rag_documents` + `rag_fts` ga ishonchli upsert (content_hash + parent_key)
    bilan indekslaydi:
    - Aynan bir xil kontent qayta import qilinsa takroriy chunk yaratmaydi.
    - Xuddi shu `(parent_key, domain, section)` yangilangan kontent bilan kelsa, eski chunklarni
      atomar o'chirib yangi chunklar bilan almashtiradi.
    """
    cleaned = clean_rag_text(full_text)
    if not cleaned:
        return 0

    safe_max = max(400, int(chunk_size or 800))
    safe_min = 600 if safe_max >= 750 else max(250, int(safe_max * 0.72))
    chunks = smart_chunk_rag_text(
        cleaned,
        title=title,
        section=section,
        short_threshold=short_threshold,
        target_min=safe_min,
        target_max=safe_max,
        overlap_chars=max(0, int(overlap or 100)),
    )
    if not chunks:
        return 0

    sec_clean = (section or "").strip()
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_uzbek_text(title).lower()).strip("-")[:32] or "doc"
    parent_key = extract_parent_article_key(title=title, doc_key=f"USER-{slug}")
    new_hashes = [compute_rag_fingerprint(ch) for ch in chunks]

    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        cur = conn.cursor()
        existing_rows = cur.execute(
            """
            SELECT id, content_hash, category, source
            FROM rag_documents
            WHERE parent_key = ? AND domain = ? AND COALESCE(section, '') = ?
            ORDER BY id ASC
            """,
            (parent_key, domain, sec_clean),
        ).fetchall()

        if existing_rows:
            existing_hashes = [str(r["content_hash"] or "") for r in existing_rows]
            same_meta = all(
                str(r["category"] or "") == category and str(r["source"] or "") == source
                for r in existing_rows
            )
            if existing_hashes == new_hashes and same_meta:
                # Aynan bir xil hujjat qayta import qilindi -> dublikat yozmaymiz
                return len(existing_rows)
            if replace_existing:
                old_ids = [int(r["id"]) for r in existing_rows]
                ph = ",".join("?" for _ in old_ids)
                cur.execute(f"DELETE FROM rag_fts WHERE rowid IN ({ph})", tuple(old_ids))
                cur.execute(f"DELETE FROM rag_documents WHERE id IN ({ph})", tuple(old_ids))
        elif len(chunks) == 1:
            # Boshqa sarlavha bilan aynan bir xil kontent bo'lsa ham dublikat oldini olish (faqat bitta domen ichida)
            dup_same = cur.execute(
                "SELECT id FROM rag_documents WHERE content_hash = ? AND domain = ? AND parent_key = ? LIMIT 1",
                (new_hashes[0], domain, parent_key),
            ).fetchone()
            if dup_same is not None:
                return 1

        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        indexed_count = 0
        stamp = int(datetime.utcnow().timestamp() * 1000)

        for idx, (chunk, c_hash) in enumerate(zip(chunks, new_hashes)):
            sub_title = f"{title} (Qism {idx+1}/{len(chunks)})" if len(chunks) > 1 else title
            doc_key = f"USER-{slug}-{stamp}-{idx+1}"
            stemmed_val = build_stemmed_text(f"{title} {sec_clean} {category} {chunk}")
            cur.execute(
                """
                INSERT INTO rag_documents
                (doc_key, domain, category, source, version, title, keywords, content, code_sample, code_lang, verified, created_at, parent_key, section, stemmed_text, content_hash)
                VALUES (?, ?, ?, ?, 'user', ?, '', ?, '', 'text', 0, ?, ?, ?, ?, ?)
                """,
                (doc_key, domain, category, source, sub_title, chunk, now, parent_key, sec_clean, stemmed_val, c_hash),
            )
            new_id = cur.lastrowid
            cur.execute(
                """
                INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
                VALUES (?, ?, ?, ?, ?, '', ?, '', ?)
                """,
                (new_id, sub_title, category, domain, source, chunk, stemmed_val),
            )
            indexed_count += 1
        conn.commit()
        return indexed_count
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def add_offline_document(
    title: str,
    category: str,
    keywords: str,
    content: str,
    *,
    domain: str = "custom_user",
    source: str = "Foydalanuvchi Hujjati",
    section: str = "",
    verified: int = 0,
    db_path_override: Optional[str] = None,
) -> int:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_uzbek_text(title).lower()).strip("-")[:32] or "item"
    stamp = int(datetime.utcnow().timestamp() * 1000)
    sec_clean = (section or "").strip()
    parent_key = extract_parent_article_key(title=title, doc_key=f"USER-{slug}")
    c_hash = compute_rag_fingerprint(content)
    stemmed_val = build_stemmed_text(f"{title} {sec_clean} {category} {keywords} {content}")
    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        cur = conn.cursor()
        # Aynan bir xil kontent + parent_key + domain bo'lsa dublikat kiritmasdan mavjud ID ni qaytaramiz
        existing = cur.execute(
            """
            SELECT id FROM rag_documents
            WHERE parent_key = ? AND domain = ? AND COALESCE(section, '') = ? AND content_hash = ?
            LIMIT 1
            """,
            (parent_key, domain, sec_clean, c_hash),
        ).fetchone()
        if existing is not None:
            return int(existing["id"])

        # Unikal doc_key kafolati (bir millisekund ichida ikkita har xil matnli yozuv kelsa ham)
        doc_key = f"USER-{slug}-{stamp}-{c_hash[:6]}"
        cur.execute(
            """
            INSERT INTO rag_documents
            (doc_key, domain, category, source, version, title, keywords, content, code_sample, code_lang, verified, created_at, parent_key, section, stemmed_text, content_hash)
            VALUES (?, ?, ?, ?, 'user', ?, ?, ?, ?, 'text', ?, ?, ?, ?, ?, ?)
            """,
            (doc_key, domain, category, source, title, keywords, content, keywords, int(verified), now, parent_key, sec_clean, stemmed_val, c_hash),
        )
        new_id = cur.lastrowid or 0
        cur.execute(
            """
            INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id, title, category, domain, source, keywords, content, keywords, stemmed_val),
        )
        conn.commit()
        return new_id
    finally:
        conn.close()


_CHUNK_PART_TITLE_RE = re.compile(r"\s*\(Qism\s+\d+(?:\s*/\s*\d+)?\)\s*$", re.IGNORECASE)
_CHUNK_DOC_KEY_PREFIX_RE = re.compile(r"^((?:USER|CORPUS)-.+)-\d+$")


def delete_offline_document(
    item_id: int,
    *,
    delete_all_chunks: bool = True,
    db_path_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    `rag_documents` va `rag_fts` dan yozuvni o'chiradi.
    Agar yozuv ko'p-bo'lakli (`(Qism N/M)` yoki bir xil `doc_key` guruhiga tegishli) hujjatning
    bir qismi bo'lsa va `delete_all_chunks=True` bo'lsa, o'sha hujjatning BARCHA chunklari
    atomar tarzda o'chiriladi; alohida qo'shilgan yakka yozuvlarda esa faqat `item_id` o'chiriladi.
    """
    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT id, doc_key, title, category, domain, source, parent_key, section FROM rag_documents WHERE id = ?",
            (item_id,),
        ).fetchone()
        if not row:
            return None

        raw_title = str(row["title"] or "")
        base_title = _CHUNK_PART_TITLE_RE.sub("", raw_title).strip() or raw_title
        p_key = str(row["parent_key"] or "").strip()
        dom = str(row["domain"] or "")
        sec = str(row["section"] or "").strip()
        d_key = str(row["doc_key"] or "").strip()

        ids_to_delete: List[int] = [int(row["id"])]
        if delete_all_chunks:
            is_part_titled = bool(_CHUNK_PART_TITLE_RE.search(raw_title))
            m_prefix = _CHUNK_DOC_KEY_PREFIX_RE.match(d_key)
            if is_part_titled and p_key:
                sib_rows = cur.execute(
                    """
                    SELECT id FROM rag_documents
                    WHERE parent_key = ? AND domain = ? AND COALESCE(section, '') = ?
                    """,
                    (p_key, dom, sec),
                ).fetchall()
                ids_to_delete = sorted({int(r["id"]) for r in sib_rows} | {int(row["id"])})
            elif m_prefix:
                prefix_like = m_prefix.group(1) + "-%"
                sib_rows = cur.execute(
                    """
                    SELECT id, doc_key FROM rag_documents
                    WHERE doc_key LIKE ? AND domain = ? AND COALESCE(section, '') = ?
                    """,
                    (prefix_like, dom, sec),
                ).fetchall()
                matched_group = [
                    int(r["id"])
                    for r in sib_rows
                    if _CHUNK_DOC_KEY_PREFIX_RE.match(str(r["doc_key"] or ""))
                    and _CHUNK_DOC_KEY_PREFIX_RE.match(str(r["doc_key"] or "")).group(1) == m_prefix.group(1)
                ]
                if len(matched_group) > 1:
                    ids_to_delete = sorted(set(matched_group) | {int(row["id"])})

        ph = ",".join("?" for _ in ids_to_delete)
        cur.execute(f"DELETE FROM rag_fts WHERE rowid IN ({ph})", tuple(ids_to_delete))
        cur.execute(f"DELETE FROM rag_documents WHERE id IN ({ph})", tuple(ids_to_delete))
        conn.commit()
        return {
            "title": raw_title,
            "base_title": base_title,
            "category": str(row["category"]),
            "domain": dom,
            "source": str(row["source"]),
            "parent_key": p_key,
            "deleted_chunks": len(ids_to_delete),
        }
    finally:
        conn.close()


_TECH_RAG_VALID_CATEGORIES: Tuple[str, ...] = ("backend", "frontend", "security", "devops")

_TECH_QUERY_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "sqli": ("sql", "injection", "inyeksiya", "parameterized"),
    "inyeksiya": ("injection", "sqli", "sql"),
    "injection": ("sqli", "sql", "inyeksiya"),
    "xss": ("xss", "scripting", "innerhtml", "textcontent", "sanitize", "csp"),
    "csrf": ("csrf", "xsrf", "samesite", "origin", "token"),
    "ssrf": ("ssrf", "allowlist", "metadata", "ipaddress"),
    "traversal": ("path", "traversal", "realpath", "commonpath"),
    "idor": ("idor", "bola", "broken", "auth", "ownership"),
    "bola": ("idor", "bola", "broken", "auth", "ownership"),
    "parol": ("password", "hashing", "argon2", "bcrypt", "pbkdf2", "salt"),
    "xesh": ("hashing", "argon2", "bcrypt", "pbkdf2", "password"),
    "xeshlash": ("hashing", "argon2", "bcrypt", "pbkdf2", "password"),
    "hash": ("hashing", "argon2", "bcrypt", "pbkdf2", "password"),
    "sarlavha": ("headers", "csp", "hsts", "nosniff"),
    "headers": ("headers", "csp", "hsts", "nosniff", "security"),
    "xavfsizlik": ("security", "owasp", "zaiflik", "headers"),
    "zaiflik": ("security", "owasp", "sqli", "xss", "csrf", "ssrf"),
    "audit": ("audit", "owasp", "security", "zaiflik"),
    "parametrlangan": ("parameterized", "sqlite", "sql", "query"),
    "validatsiya": ("validation", "pydantic", "basemodel", "schema"),
    "autentifikatsiya": ("authentication", "jwt", "auth", "token", "cookie"),
    "xatolik": ("error", "exception"),
    "xato": ("error", "exception"),
    "asinxron": ("async", "asyncio", "await", "to_thread"),
    "sinxron": ("sync", "async", "blocking", "to_thread"),
    "oqim": ("sse", "streaming", "readablestream", "fetch"),
    "havola": ("url", "validation", "xss", "safe"),
    "konteyner": ("docker", "container", "dockerfile"),
    "proksi": ("proxy", "nginx", "caddy", "sse"),
    "cheklov": ("rate", "limit", "limiting", "429"),
    "kalit": ("secret", "leak", "api", "env"),
    "maxfiy": ("secret", "leak", "credentials", "env"),
}

_TECH_QUERY_STOPWORDS = {
    "nima", "qanday", "qaysi", "nega", "nimaga", "uchun", "haqida", "haqda",
    "bilan", "orqali", "kerak", "mumkin", "menga", "bizga", "iltimos", "ber",
    "bering", "yoz", "yozing", "tushuntir", "izohla", "misol", "keltir",
    "qil", "qilinadi", "qilish", "bo'ladi", "boladi", "bo'lsa", "bolsa",
    "va", "ham", "yoki", "bu", "shu", "eng", "yaxshi", "usul", "usuli",
    "qoida", "qoidalari", "standart", "bormi", "bor", "yoq", "emas",
    "the", "and", "for", "with", "how", "what", "why", "can", "from", "best",
    "kod", "kodda", "kodni", "dastur", "loyiha", "tizim", "sayt", "ilova",
}


def _extract_tech_fts_terms(query: str) -> Tuple[List[str], set[str]]:
    """
    Tezkor (<0.3ms) ko'p tilli (UZ/EN/RU) FTS5 token va sinonim ajratgich (SQLi/XSS/FastAPI/Vanilla JS/DevOps).
    """
    norm = normalize_uzbek_text(str(query or "")).lower()
    raw_tokens = re.findall(r"[a-z0-9_.\-+']+", norm)
    fts_terms: List[str] = []
    seen_fts: set[str] = set()
    match_roots: set[str] = set()

    def _push(tok: str) -> None:
        clean = re.sub(r"[^a-z0-9]", "", tok.lower())
        if len(clean) < 2 or clean in _TECH_QUERY_STOPWORDS or clean in MULTILINGUAL_STOPWORDS:
            return
        match_roots.add(clean)
        quoted = f'"{clean}"*' if len(clean) >= 3 else f'"{clean}"'
        if quoted not in seen_fts:
            seen_fts.add(quoted)
            fts_terms.append(quoted)

    for raw in raw_tokens:
        if raw == "n+1":
            match_roots.add("n+1")
            if '"n 1"' not in seen_fts:
                seen_fts.add('"n 1"')
                fts_terms.append('"n 1"')
            _push("explain")
            _push("indekslash")
            _push("selectinload")
            continue
        parts = [raw]
        if "-" in raw or "." in raw or "_" in raw or "+" in raw:
            parts.extend(p for p in re.split(r"[-._+]+", raw) if len(p) >= 2)
        for p in parts:
            pc = p.strip("-._+'")
            if not pc or len(pc) < 2 or pc in _TECH_QUERY_STOPWORDS or pc in MULTILINGUAL_STOPWORDS:
                continue
            _push(pc)
            st = uzbek_stem_token(pc)
            if st and len(st) >= 3 and st != pc:
                _push(st)
            for syn in _TECH_QUERY_SYNONYMS.get(pc, ()):
                _push(syn)
            for syn in _TECH_QUERY_SYNONYMS.get(st, ()):
                _push(syn)
            for syn in lookup_russian_tech_synonyms(pc):
                _push(syn)
            if st and st != pc:
                for syn in lookup_russian_tech_synonyms(st):
                    _push(syn)

    return fts_terms[:22], match_roots


_CYRILLIC_SCAN_RE = re.compile(r"[\u0400-\u04ff]")


def _score_tech_rows(
    rows: List[Dict[str, Any]],
    match_roots: set[str],
    *,
    is_fallback: bool = False,
) -> Tuple[List[Dict[str, Any]], List[List[str]]]:
    scored: List[Dict[str, Any]] = []
    doc_ir_tokens: List[List[str]] = []
    long_roots = [rt for rt in match_roots if len(rt) >= 4]
    has_n_plus_1 = "n+1" in match_roots
    for r in rows:
        head_raw = f"{r.get('title', '')} {r.get('tags', '')}"
        head_norm = transliterate_to_latin(head_raw) if _CYRILLIC_SCAN_RE.search(head_raw) else head_raw.lower()
        head_list = re.findall(r"[a-z0-9]{2,}", head_norm)

        stemmed_col = str(r.get("stemmed_text") or "").strip()
        if stemmed_col:
            stemmed_list = stemmed_col.split()
            stemmed_toks = set(stemmed_list)
            body_toks = stemmed_toks
        else:
            body_raw = str(r.get("content") or "")[:480]
            body_norm = transliterate_to_latin(body_raw) if _CYRILLIC_SCAN_RE.search(body_raw) else body_raw.lower()
            stemmed_list = re.findall(r"[a-z0-9]{2,}", body_norm)
            stemmed_toks = set(stemmed_list)
            body_toks = stemmed_toks

        head_toks = set(head_list) | {stem_ir_token(t) for t in head_list if len(t) >= 5}
        head_hits = len(match_roots & head_toks)
        for rt in long_roots:
            if rt not in head_toks and any(ht.startswith(rt) for ht in head_toks):
                head_hits += 1
        if has_n_plus_1 and "n+1" in head_norm:
            head_hits += 3

        body_hits = len(match_roots & body_toks)
        if has_n_plus_1 and "n+1" in str(r.get("content") or "").lower():
            body_hits += 2

        if head_hits == 0 and body_hits == 0:
            continue
        match_score = head_hits * 3 + body_hits
        r["_head_hits"] = head_hits
        r["_body_hits"] = body_hits
        r["_match_count"] = match_score
        r["domain"] = "tech_rag"
        r["source_ref"] = str(r.get("source") or f"Texnik Baza ({r.get('category', 'tech')})")
        r["confidence"] = min(98, 74 + min(24, match_score * 4))
        if is_fallback:
            r["category_fallback"] = True
        scored.append(r)
        # Precomputed stemmed_text dan foydalanamiz: 18 ta kandidatda warm latency <2.5ms saqlanadi
        doc_ir_tokens.append(head_list + stemmed_list[:64])
    return scored, doc_ir_tokens


def search_tech_docs_fts(
    query: str,
    *,
    categories: Optional[Sequence[str]] = None,
    top_k: int = 2,
    max_chars: int = 1400,
    candidate_limit: Optional[int] = None,
    allow_category_fallback: bool = True,
    db_path_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    2-BOSQICH / PHASE 2.1 TEXNIK RAG (`tech_docs_fts`) TEZKOR QIDIRUVI (<5ms):
    - Faqat `tech_docs` / `tech_docs_fts` (`stemmed_text` bilan) jadvallaridan qidiradi.
    - Kandidatlar soni konfiguratsiyalanadigan (`DEFAULT_TECH_RAG_CANDIDATE_LIMIT`, standart ~18).
    - Kategoriya filtri ustuvor; kuchli natija topilmasa qolgan texnik kategoriyalardan zaxira qidiradi.
    - Eng aniq Top-K qisqa bo'lakni (`max_chars` <= 1500 belgi ichida) qaytaradi.
    """
    import time as _time

    t0 = _time.perf_counter()
    raw_q_orig = (query or "").strip()
    raw_q = (
        transliterate_to_latin(raw_q_orig)
        if re.search(r"[\u0400-\u04ff]", raw_q_orig)
        else raw_q_orig
    )
    if len(raw_q) < 2:
        return []

    fts_terms, match_roots = _extract_tech_fts_terms(raw_q)
    if not fts_terms:
        return []

    safe_top_k = max(1, min(int(top_k or 2), 4))
    safe_max_chars = max(400, min(int(max_chars or 1400), 1500))
    valid_cats = [
        c.strip().lower()
        for c in (categories or [])
        if isinstance(c, str) and c.strip().lower() in _TECH_RAG_VALID_CATEGORIES
    ]
    fts_match = " OR ".join(fts_terms)
    base_cand = int(candidate_limit) if candidate_limit is not None else DEFAULT_TECH_RAG_CANDIDATE_LIMIT
    fetch_lim = max(6, min(60, max(base_cand, safe_top_k * 6)))

    def _run_fts_query(cur: sqlite3.Cursor, cats_filter: Optional[List[str]], exclude_cats: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        try:
            if cats_filter:
                ph = ",".join("?" for _ in cats_filter)
                sql = f"""
                    SELECT
                        d.id, d.doc_key, d.category, d.title, d.tags, d.content, d.source, d.parent_key, d.stemmed_text,
                        bm25(tech_docs_fts, 1.0, 4.0, 3.0, 1.0, 2.2) AS score
                    FROM tech_docs_fts
                    JOIN tech_docs d ON d.id = tech_docs_fts.rowid
                    WHERE tech_docs_fts MATCH ? AND d.category IN ({ph})
                    ORDER BY score ASC
                    LIMIT ?;
                """
                params: Tuple[Any, ...] = (fts_match, *cats_filter, fetch_lim)
            elif exclude_cats:
                ph = ",".join("?" for _ in exclude_cats)
                sql = f"""
                    SELECT
                        d.id, d.doc_key, d.category, d.title, d.tags, d.content, d.source, d.parent_key, d.stemmed_text,
                        bm25(tech_docs_fts, 1.0, 4.0, 3.0, 1.0, 2.2) AS score
                    FROM tech_docs_fts
                    JOIN tech_docs d ON d.id = tech_docs_fts.rowid
                    WHERE tech_docs_fts MATCH ? AND d.category NOT IN ({ph})
                    ORDER BY score ASC
                    LIMIT ?;
                """
                params = (fts_match, *exclude_cats, fetch_lim)
            else:
                sql = """
                    SELECT
                        d.id, d.doc_key, d.category, d.title, d.tags, d.content, d.source, d.parent_key, d.stemmed_text,
                        bm25(tech_docs_fts, 1.0, 4.0, 3.0, 1.0, 2.2) AS score
                    FROM tech_docs_fts
                    JOIN tech_docs d ON d.id = tech_docs_fts.rowid
                    WHERE tech_docs_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?;
                """
                params = (fts_match, fetch_lim)
            return [dict(r) for r in cur.execute(sql, params).fetchall()]
        except sqlite3.OperationalError as exc:
            if _is_schema_mismatch_error(exc):
                print(
                    f"[OfflineRAG] tech_docs_fts sxema nomuvofiqligi aniqlandi: {exc}. "
                    "Xavfsiz migratsiya orqali tiklanmoqda..."
                )
                raise
            print(f"[OfflineRAG] tech_docs_fts qidiruv xatosi: {exc}")
            return []
        except Exception as exc:
            print(f"[OfflineRAG] tech_docs_fts kutilmagan xato: {exc}")
            return []

    resolved_db_path = os.path.abspath(db_path_override) if db_path_override else get_rag_db_path()
    scored: List[Dict[str, Any]] = []
    doc_ir_tokens: List[List[str]] = []
    for attempt in range(2):
        conn = get_rag_connection(db_path_override=resolved_db_path)
        try:
            cur = conn.cursor()
            rows = _run_fts_query(cur, valid_cats or None)
            scored, doc_ir_tokens = _score_tech_rows(rows, match_roots, is_fallback=False)

            # Kuchli natija topilmasa (0 ta yoki faqat zaif/bitta umumiy so'zli moslik) — qolgan texnik kategoriyalardan fallback
            if valid_cats and allow_category_fallback:
                best_primary_match = max((int(r.get("_match_count") or 0) for r in scored), default=0)
                best_primary_head = max((int(r.get("_head_hits") or 0) for r in scored), default=0)
                needs_fallback = (
                    (not scored)
                    or (best_primary_head == 0 and best_primary_match < 4)
                    or (best_primary_head <= 1 and best_primary_match < 6)
                )
                if needs_fallback:
                    fb_rows = _run_fts_query(cur, None, exclude_cats=valid_cats)
                    fb_scored, fb_ir_tokens = _score_tech_rows(fb_rows, match_roots, is_fallback=True)
                    min_fb_head = 1 if best_primary_head == 0 else max(2, best_primary_head + 1)
                    min_fb_match = max(4, best_primary_match + 2) if best_primary_head == 0 else max(8, best_primary_match * 2)
                    strong_fb_pairs = [
                        (r, dt)
                        for r, dt in zip(fb_scored, fb_ir_tokens)
                        if int(r.get("_head_hits") or 0) >= min_fb_head
                        and int(r.get("_match_count") or 0) >= min_fb_match
                    ]
                    if strong_fb_pairs:
                        for r_fb, dt_fb in strong_fb_pairs:
                            scored.append(r_fb)
                            doc_ir_tokens.append(dt_fb)
            break
        except sqlite3.OperationalError as exc:
            if attempt == 0 and _is_schema_mismatch_error(exc):
                conn.close()
                _invalidate_initialized_db_cache(resolved_db_path)
                try:
                    init_offline_rag_db(db_path_override=resolved_db_path)
                    continue
                except Exception as mig_exc:
                    print(f"[OfflineRAG] tech_docs_fts qayta migratsiya muvaffaqiyatsiz: {mig_exc}")
                    return []
            print(f"[OfflineRAG] tech_docs_fts sxema xatosi qayta tiklanmadi: {exc}")
            return []
        finally:
            try:
                conn.close()
            except Exception:
                pass

    if not scored:
        return []

    # Weighted RRF (Head/Tag Match + FTS5 BM25 + Okapi BM25+ + Phrase Proximity) + MMR (<3ms)
    q_ir_tokens = tokenize_ir(raw_q, remove_stopwords=True, stem=True)
    # Ruscha/o'zbekcha sinonimlarni ham BM25+ va proximity ga qo'shamiz
    if match_roots:
        q_ir_set = set(q_ir_tokens)
        for rt in sorted(match_roots):
            st_rt = stem_ir_token(rt)
            if st_rt and st_rt not in q_ir_set:
                q_ir_tokens.append(st_rt)
                q_ir_set.add(st_rt)
    bm25_plus_vals = bm25_plus_scores(q_ir_tokens, doc_ir_tokens)
    prox_vals = [compute_proximity_score(q_ir_tokens, dt) for dt in doc_ir_tokens]

    t_idx = list(range(len(scored)))
    r_match = [str(i) for i in sorted(t_idx, key=lambda j: (-int(scored[j].get("_match_count") or 0), float(scored[j].get("score") or 0.0)))]
    r_fts = [str(i) for i in sorted(t_idx, key=lambda j: float(scored[j].get("score") or 0.0))]
    r_bm25p = [str(i) for i in sorted(t_idx, key=lambda j: bm25_plus_vals[j], reverse=True) if bm25_plus_vals[i] > 0.0]
    r_prox = [str(i) for i in sorted(t_idx, key=lambda j: prox_vals[j], reverse=True) if prox_vals[i] > 0.0]
    rrf_map = reciprocal_rank_fusion(
        [(r_match, 1.5), (r_fts, 1.2), (r_bm25p, 1.1), (r_prox, 1.0)],
        k=60,
    )
    for i, r in enumerate(scored):
        r["bm25_plus"] = round(float(bm25_plus_vals[i]), 4)
        r["proximity_score"] = round(float(prox_vals[i]), 4)
        r["rrf_score"] = float(rrf_map.get(str(i), 0.0))

    scored.sort(
        key=lambda x: (
            -float(x.get("rrf_score") or 0.0),
            -int(x.get("_match_count") or 0),
            float(x.get("score") or 0.0),
        )
    )
    mmr_pool = scored[: max(safe_top_k, safe_top_k * 2)]
    diversified = (
        mmr_select(
            mmr_pool,
            top_k=safe_top_k,
            score_fn=lambda c: float(c.get("rrf_score") or 0.0) + 0.002 * float(c.get("_match_count") or 0),
            text_fn=lambda c: f"{c.get('title', '')} {c.get('tags', '')} {str(c.get('content', ''))[:160]}",
            lambda_param=0.78,
            hard_dedup_sim=0.82,
        )
        if len(mmr_pool) > 1
        else mmr_pool
    )
    # Empirik tasdiqlangan adaptive_elbow_filter (siqilmagan _match_count + 1.5 * bm25_plus bo'yicha):
    # 1-hitli shovqinli ikkinchi kartani (masalan JWT -> FastAPI, SQLi -> Prompt Injection) olib tashlaydi,
    # lekin haqiqiy ikki mavzuli so'rovlarda (SQLi + Path Traversal, PostgreSQL + SQLite WAL) ikkalasini saqlaydi.
    if len(diversified) > 1:
        from ir_reranker import adaptive_elbow_filter
        elbow_scored = [
            (float(c.get("_match_count") or 0) + 1.5 * float(c.get("bm25_plus") or 0.0), c)
            for c in diversified
        ]
        diversified = adaptive_elbow_filter(
            elbow_scored,
            min_keep=1,
            max_keep=safe_top_k,
            relative_ratio=0.35,
        )

    # Top-K va jami belgi byudjeti (<= 1500 belgi) chegarasini qat'iy ta'minlash
    per_doc_cap = max(320, safe_max_chars // safe_top_k)
    elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 3)
    results: List[Dict[str, Any]] = []
    used_chars = 0
    for item in diversified:
        if len(results) >= safe_top_k:
            break
        remaining = safe_max_chars - used_chars
        if remaining < 120:
            break
        body = str(item.get("content") or "").strip()
        cap = min(per_doc_cap, remaining)
        if len(body) > cap:
            body = body[: max(80, cap - 3)].rstrip() + "..."
        item["content"] = body
        item["elapsed_ms"] = elapsed_ms
        used_chars += len(body)
        results.append(item)

    return results


def _chunk_tech_markdown(content: str, *, max_chunk_chars: int = 700, overlap: int = 60) -> List[Tuple[str, str]]:
    """
    Texnik `.md` / `.txt` hujjatni sarlavhalar (`## ...`) va paragraflar bo'yicha
    ixcham (~700 belgi) bo'laklarga ajratadi (kod bloklarini iloji boricha butun saqlaydi).
    Qaytaradi: `[(section_heading, chunk_body), ...]`.
    """
    raw = str(content or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []

    # 1) Markdown sarlavhalar bo'yicha seksiyalarga bo'lish
    sections: List[Tuple[str, str]] = []
    cur_heading = ""
    cur_lines: List[str] = []
    in_fence = False
    for ln in raw.split("\n"):
        stripped = ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            cur_lines.append(ln)
            continue
        if not in_fence and re.match(r"^#{1,3}\s+\S+", stripped):
            prev_body = "\n".join(cur_lines).strip()
            if prev_body:
                sections.append((cur_heading, prev_body))
            cur_heading = re.sub(r"^#{1,3}\s+", "", stripped).strip()[:100]
            cur_lines = []
        else:
            cur_lines.append(ln)
    tail_body = "\n".join(cur_lines).strip()
    if tail_body:
        sections.append((cur_heading, tail_body))
    if not sections:
        sections = [("", raw)]

    # 2) Har bir seksiyani max_chunk_chars ga sig'dirish
    chunks: List[Tuple[str, str]] = []
    cap = max(320, min(int(max_chunk_chars or 700), 1200))
    for heading, body in sections:
        if len(body) <= cap:
            chunks.append((heading, body))
            continue
        paras = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
        buf = ""
        for p in paras:
            if len(p) > cap:
                if buf:
                    chunks.append((heading, buf))
                    buf = ""
                start = 0
                while start < len(p):
                    end = min(len(p), start + cap)
                    piece = p[start:end].strip()
                    if piece:
                        chunks.append((heading, piece))
                    if end >= len(p):
                        break
                    start = max(start + 1, end - max(0, min(overlap, 120)))
            elif not buf:
                buf = p
            elif len(buf) + len(p) + 2 <= cap:
                buf = f"{buf}\n\n{p}"
            else:
                chunks.append((heading, buf))
                buf = p
        if buf:
            chunks.append((heading, buf))
    return chunks


def import_tech_document(
    *,
    title: str,
    category: str,
    content: str,
    tags: str = "",
    source: str = "Custom Tech Import",
    chunk_size: int = 700,
    replace_existing: bool = True,
    db_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Yangi texnik hujjatni (`.md` / `.txt`) `tech_docs` va `tech_docs_fts` (`stemmed_text` bilan)
    jadvallariga xavfsiz, parametrlangan va upsert (content_hash + parent_key) bilan import qiladi.
    """
    cat_clean = (category or "").strip().lower()
    if cat_clean not in _TECH_RAG_VALID_CATEGORIES:
        raise ValueError(
            f"Noto'g'ri kategoriya: '{category}'. Ruxsat etilganlar: {', '.join(_TECH_RAG_VALID_CATEGORIES)}"
        )
    title_clean = re.sub(r"\s+", " ", (title or "").strip())[:180]
    if not title_clean:
        raise ValueError("Hujjat sarlavhasi (title) bo'sh bo'lishi mumkin emas.")
    content_clean = str(content or "").replace("\x00", "").strip()
    if len(content_clean) < 10:
        raise ValueError("Hujjat matni juda qisqa (kamida 10 belgi bo'lishi kerak).")

    tags_clean = re.sub(r"\s+", " ", (tags or "").strip())[:300]
    source_clean = re.sub(r"\s+", " ", (source or "Custom Tech Import").strip())[:120] or "Custom Tech Import"
    pieces = _chunk_tech_markdown(content_clean, max_chunk_chars=chunk_size)
    if not pieces:
        raise ValueError("Hujjatdan indekslanadigan matn ajratib bo'lmadi.")

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_uzbek_text(title_clean).lower()).strip("-")[:28] or "doc"
    parent_key = extract_parent_article_key(title=title_clean, doc_key=f"TECH-IMP-{cat_clean.upper()}-{slug}")
    stamp = int(datetime.utcnow().timestamp() * 1000)

    prepared_chunks: List[Tuple[str, str, str, str]] = []
    for idx, (sec_heading, body) in enumerate(pieces, 1):
        chunk_title = (
            f"{title_clean} — {sec_heading}"
            if sec_heading and sec_heading.lower() != title_clean.lower()
            else (f"{title_clean} ({idx}/{len(pieces)})" if len(pieces) > 1 else title_clean)
        )[:200]
        c_hash = compute_rag_fingerprint(f"{cat_clean}|{chunk_title}|{body}")
        stemmed_val = build_stemmed_text(f"{chunk_title} {tags_clean} {body}", max_tokens=200)
        prepared_chunks.append((chunk_title, body, c_hash, stemmed_val))

    conn = get_rag_connection(db_path_override=db_path_override)
    inserted_ids: List[int] = []
    skipped_duplicates = 0
    replaced_chunks = 0
    try:
        cur = conn.cursor()
        existing_parent_rows = cur.execute(
            "SELECT id, content_hash, tags, source FROM tech_docs WHERE parent_key = ? AND category = ? ORDER BY id ASC",
            (parent_key, cat_clean),
        ).fetchall()

        new_hashes = [p[2] for p in prepared_chunks]
        if existing_parent_rows:
            old_hashes = [str(r["content_hash"] or "") for r in existing_parent_rows]
            same_meta = all(
                str(r["tags"] or "") == tags_clean and str(r["source"] or "") == source_clean
                for r in existing_parent_rows
            )
            if old_hashes == new_hashes and same_meta:
                return {
                    "ok": True,
                    "title": title_clean,
                    "category": cat_clean,
                    "parent_key": parent_key,
                    "imported_chunks": 0,
                    "skipped_duplicates": len(prepared_chunks),
                    "replaced_chunks": 0,
                    "total_chunks": len(pieces),
                    "doc_ids": [],
                }
            if replace_existing:
                old_ids = [int(r["id"]) for r in existing_parent_rows]
                ph = ",".join("?" for _ in old_ids)
                cur.execute(f"DELETE FROM tech_docs_fts WHERE rowid IN ({ph})", tuple(old_ids))
                cur.execute(f"DELETE FROM tech_docs WHERE id IN ({ph})", tuple(old_ids))
                replaced_chunks = len(old_ids)

        for idx, (chunk_title, body, c_hash, stemmed_val) in enumerate(prepared_chunks, 1):
            dup = cur.execute(
                "SELECT id FROM tech_docs WHERE content_hash = ?",
                (c_hash,),
            ).fetchone()
            if dup is not None:
                skipped_duplicates += 1
                continue
            doc_key = f"TECH-IMP-{cat_clean.upper()}-{slug}-{stamp}-{idx}"
            cur.execute(
                """
                INSERT INTO tech_docs (doc_key, category, title, tags, content, source, content_hash, created_at, parent_key, stemmed_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_key, cat_clean, chunk_title, tags_clean, body, source_clean, c_hash, now, parent_key, stemmed_val),
            )
            new_id = int(cur.lastrowid or 0)
            cur.execute(
                """
                INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (new_id, cat_clean, chunk_title, tags_clean, body, stemmed_val),
            )
            inserted_ids.append(new_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {
        "ok": True,
        "title": title_clean,
        "category": cat_clean,
        "parent_key": parent_key,
        "imported_chunks": len(inserted_ids),
        "skipped_duplicates": skipped_duplicates,
        "replaced_chunks": replaced_chunks,
        "total_chunks": len(pieces),
        "doc_ids": inserted_ids,
    }


def update_tech_document(
    item_id: int,
    *,
    title: Optional[str] = None,
    category: Optional[str] = None,
    content: Optional[str] = None,
    tags: Optional[str] = None,
    source: Optional[str] = None,
    db_path_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Mavjud `tech_docs` yozuvini ID bo'yicha yangilaydi va `tech_docs_fts` (`stemmed_text` bilan)
    indeksini tranzaksiya ichida atomar sinxronlaydi. Ko'p-chunkli hujjatda `title` yoki `category`
    o'zgartirilsa, barcha qardosh (sibling) chunklarning `parent_key`/`category` hamda FTS5
    yozuvlari ham birga sinxronlanadi (orphan qolmaydi).
    """
    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        cur = conn.cursor()
        row = cur.execute(
            "SELECT id, doc_key, category, title, tags, content, source, parent_key FROM tech_docs WHERE id = ?",
            (int(item_id),),
        ).fetchone()
        if not row:
            conn.rollback()
            return None

        old_cat = str(row["category"] or "").strip().lower()
        old_parent = str(row["parent_key"] or "").strip()
        old_doc_key = str(row["doc_key"] or "")

        new_cat = (category if category is not None else old_cat).strip().lower()
        if new_cat not in _TECH_RAG_VALID_CATEGORIES:
            raise ValueError(
                f"Noto'g'ri kategoriya: '{new_cat}'. Ruxsat etilganlar: {', '.join(_TECH_RAG_VALID_CATEGORIES)}"
            )
        new_title = re.sub(r"\s+", " ", (title if title is not None else str(row["title"])).strip())[:200]
        if not new_title:
            raise ValueError("Hujjat sarlavhasi (title) bo'sh bo'lishi mumkin emas.")
        new_content = str(content if content is not None else row["content"]).replace("\x00", "").strip()
        if len(new_content) < 10:
            raise ValueError("Hujjat matni juda qisqa (kamida 10 belgi bo'lishi kerak).")
        new_tags = re.sub(r"\s+", " ", (tags if tags is not None else str(row["tags"] or "")).strip())[:300]
        new_source = re.sub(r"\s+", " ", (source if source is not None else str(row["source"] or "")).strip())[:120] or "Custom Tech Import"

        new_hash = compute_rag_fingerprint(f"{new_cat}|{new_title}|{new_content}")
        new_parent = old_parent if title is None else extract_parent_article_key(
            title=new_title,
            doc_key=old_doc_key,
        )
        if not new_parent:
            new_parent = extract_parent_article_key(title=new_title, doc_key=old_doc_key)
        new_stemmed = build_stemmed_text(f"{new_title} {new_tags} {new_content}", max_tokens=200)

        # Ko'p-chunkli guruhdagi qardosh chunklarni o'zgarishdan OLDIN aniqlaymiz
        sibling_by_id: Dict[int, sqlite3.Row] = {}
        if old_parent:
            for srow in cur.execute(
                "SELECT id, doc_key, category, title, tags, content, source, parent_key "
                "FROM tech_docs WHERE parent_key = ? AND category = ? AND id != ? ORDER BY id ASC",
                (old_parent, old_cat, int(item_id)),
            ).fetchall():
                sibling_by_id[int(srow["id"])] = srow
        batch_prefix = _extract_tech_batch_prefix(old_doc_key)
        if batch_prefix:
            for srow in cur.execute(
                "SELECT id, doc_key, category, title, tags, content, source, parent_key "
                "FROM tech_docs WHERE doc_key LIKE ? AND id != ? ORDER BY id ASC",
                (f"{batch_prefix}%", int(item_id)),
            ).fetchall():
                sibling_by_id[int(srow["id"])] = srow

        cur.execute(
            """
            UPDATE tech_docs
            SET category = ?, title = ?, tags = ?, content = ?, source = ?, content_hash = ?, parent_key = ?, stemmed_text = ?
            WHERE id = ?
            """,
            (new_cat, new_title, new_tags, new_content, new_source, new_hash, new_parent, new_stemmed, int(item_id)),
        )
        cur.execute("DELETE FROM tech_docs_fts WHERE rowid = ?", (int(item_id),))
        cur.execute(
            """
            INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (int(item_id), new_cat, new_title, new_tags, new_content, new_stemmed),
        )

        synced_siblings = 0
        if sibling_by_id and (new_parent != old_parent or new_cat != old_cat):
            for sid, srow in sibling_by_id.items():
                s_title = str(srow["title"] or "")
                s_tags = str(srow["tags"] or "")
                s_content = str(srow["content"] or "")
                s_hash = compute_rag_fingerprint(f"{new_cat}|{s_title}|{s_content}")
                s_stemmed = build_stemmed_text(f"{s_title} {s_tags} {s_content}", max_tokens=200)
                cur.execute(
                    """
                    UPDATE tech_docs
                    SET category = ?, content_hash = ?, parent_key = ?, stemmed_text = ?
                    WHERE id = ?
                    """,
                    (new_cat, s_hash, new_parent, s_stemmed, sid),
                )
                cur.execute("DELETE FROM tech_docs_fts WHERE rowid = ?", (sid,))
                cur.execute(
                    """
                    INSERT INTO tech_docs_fts(rowid, category, title, tags, content, stemmed_text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (sid, new_cat, s_title, s_tags, s_content, s_stemmed),
                )
                synced_siblings += 1

        conn.commit()
        return {
            "ok": True,
            "id": int(item_id),
            "doc_key": old_doc_key,
            "category": new_cat,
            "title": new_title,
            "tags": new_tags,
            "source": new_source,
            "parent_key": new_parent,
            "updated_chunks": 1 + synced_siblings,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def delete_tech_document(
    item_id: Optional[int] = None,
    *,
    doc_key: Optional[str] = None,
    title: Optional[str] = None,
    category: Optional[str] = None,
    delete_all_chunks: bool = True,
    db_path_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    `tech_docs` va `tech_docs_fts` dan texnik hujjatni (va `delete_all_chunks=True` bo'lsa,
    bir xil `parent_key` + `category` yoki import batchiga tegishli barcha chunklarini) atomar o'chiradi.
    """
    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        cur = conn.cursor()
        row = None
        if item_id is not None:
            row = cur.execute(
                "SELECT id, doc_key, category, title, parent_key FROM tech_docs WHERE id = ?",
                (int(item_id),),
            ).fetchone()
        elif doc_key:
            row = cur.execute(
                "SELECT id, doc_key, category, title, parent_key FROM tech_docs WHERE doc_key = ?",
                (str(doc_key).strip(),),
            ).fetchone()
        elif title:
            p_lookup = extract_parent_article_key(title=str(title).strip())
            if category:
                row = cur.execute(
                    "SELECT id, doc_key, category, title, parent_key FROM tech_docs WHERE parent_key = ? AND category = ? LIMIT 1",
                    (p_lookup, str(category).strip().lower()),
                ).fetchone()
            else:
                row = cur.execute(
                    "SELECT id, doc_key, category, title, parent_key FROM tech_docs WHERE parent_key = ? LIMIT 1",
                    (p_lookup,),
                ).fetchone()

        if not row:
            conn.rollback()
            return None

        target_id = int(row["id"])
        target_doc_key = str(row["doc_key"] or "")
        p_key = str(row["parent_key"] or "").strip()
        cat = str(row["category"] or "")
        if delete_all_chunks:
            id_set = {target_id}
            if p_key:
                sib_rows = cur.execute(
                    "SELECT id FROM tech_docs WHERE parent_key = ? AND category = ?",
                    (p_key, cat),
                ).fetchall()
                id_set.update(int(r["id"]) for r in sib_rows)
            batch_prefix = _extract_tech_batch_prefix(target_doc_key)
            if batch_prefix:
                batch_rows = cur.execute(
                    "SELECT id FROM tech_docs WHERE doc_key LIKE ?",
                    (f"{batch_prefix}%",),
                ).fetchall()
                id_set.update(int(r["id"]) for r in batch_rows)
            ids_to_delete = sorted(id_set)
        else:
            ids_to_delete = [target_id]

        ph = ",".join("?" for _ in ids_to_delete)
        cur.execute(f"DELETE FROM tech_docs_fts WHERE rowid IN ({ph})", tuple(ids_to_delete))
        cur.execute(f"DELETE FROM tech_docs WHERE id IN ({ph})", tuple(ids_to_delete))
        conn.commit()
        return {
            "id": target_id,
            "doc_key": target_doc_key,
            "title": str(row["title"]),
            "category": cat,
            "parent_key": p_key,
            "deleted_chunks": len(ids_to_delete),
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_tech_rag_stats(db_path_override: Optional[str] = None) -> Dict[str, Any]:
    """`offline_rag.db` ichidagi `tech_docs` statistikasini qaytaradi."""
    conn = get_rag_connection(db_path_override=db_path_override)
    try:
        cur = conn.cursor()
        total = int(cur.execute("SELECT COUNT(*) FROM tech_docs").fetchone()[0])
        cat_rows = cur.execute(
            "SELECT category, COUNT(*) AS cnt FROM tech_docs GROUP BY category"
        ).fetchall()
        by_category = {str(r["category"]): int(r["cnt"]) for r in cat_rows}
        return {
            "total_docs": total,
            "by_category": by_category,
            "categories": list(_TECH_RAG_VALID_CATEGORIES),
        }
    finally:
        conn.close()


def get_offline_rag_stats() -> Dict[str, Any]:
    db_path = get_rag_db_path()
    conn = get_rag_connection()
    try:
        cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
        verified_cnt = cur.execute("SELECT COUNT(*) FROM rag_documents WHERE verified = 1").fetchone()[0]
        domain_rows = cur.execute(
            "SELECT domain, COUNT(*) AS cnt FROM rag_documents GROUP BY domain"
        ).fetchall()
        by_domain = {str(r["domain"]): int(r["cnt"]) for r in domain_rows}
        tech_total = 0
        tech_by_category: Dict[str, int] = {}
        try:
            tech_total = int(cur.execute("SELECT COUNT(*) FROM tech_docs").fetchone()[0])
            t_rows = cur.execute(
                "SELECT category, COUNT(*) AS cnt FROM tech_docs GROUP BY category"
            ).fetchall()
            tech_by_category = {str(r["category"]): int(r["cnt"]) for r in t_rows}
        except Exception:
            pass
        size_kb = round(os.path.getsize(db_path) / 1024, 1) if os.path.exists(db_path) else 0.0
        return {
            "db_path": db_path,
            "db_file": os.path.basename(db_path),
            "size_kb": size_kb,
            "total_docs": int(total),
            "verified_docs": int(verified_cnt),
            "by_domain": by_domain,
            "domain_labels": DOMAIN_LABELS,
            "tech_docs_total": tech_total,
            "tech_by_category": tech_by_category,
        }
    finally:
        conn.close()
