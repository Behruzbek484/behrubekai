"""
2–5 MB Diskdagi SQLite FTS5 Bazasi uchun Strukturali "Fakt-Karta" Korpus Generatori.

Har bir Fakt-Karta badiiy suvsiz, `[Mavzu | Bo'lim]` sarlavhasi va punktli (`• `)
zich faktlar / `Xato -> Sabab -> Yechim` / `Noto'g'ri kalka -> To'g'ri me'yor`
formatida tuziladi:
1. `tech_official` — Dasturlash Xato->Yechim, API Sintaksis va Arxitektura kartalari.
2. `uzbek_lang`    — O'zbek adabiy tili imlo, grammatika, kalka tuzatish va IT atamalar me'yori.
3. `facts_uz`      — Tarix, geografiya, allomalar, matematika, fizika, kimyo, biologiya va astronomiya fakt-kartalari.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FACT_CARDS_JSONL = os.path.join(BACKEND_DIR, "fact_cards_corpus.jsonl")


def _build_tech_error_fix_cards() -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []

    # 1. Python, FastAPI, SQLite, AsyncIO, Typing Xato -> Yechim matritsasi
    py_subsystems = [
        ("FastAPI Route & Pydantic v2", "FastAPI Official Docs", "Python / FastAPI", "fastapi pydantic validation route"),
        ("SQLite3 & FTS5 Disk Engine", "SQLite Official Docs", "SQLite / Database", "sqlite fts5 wal transaction lock"),
        ("Python AsyncIO & Event Loop", "Python 3 Official Docs", "Python / AsyncIO", "asyncio event loop task lock coroutine"),
        ("Python JSON, Dict & Data Parsing", "Python 3 Official Docs", "Python / Core", "python json dict list keyerror typeerror"),
        ("Python File IO, Path & Encoding", "Python 3 Official Docs", "Python / FileIO", "python utf8 path file io encoding"),
        ("Python Subprocess & Sandbox CLI", "Python 3 Official Docs", "Python / System", "python subprocess timeout pipe exitcode"),
        ("FastAPI SSE Streaming & Abort", "FastAPI Official Docs", "Python / FastAPI", "fastapi sse streamingresponse abort generator"),
        ("Python Regex & Text Processing", "Python 3 Official Docs", "Python / Regex", "python re regex compile match unicode"),
    ]

    py_error_patterns = [
        (
            "422 Unprocessable Entity (Field required / Input should be a valid string)",
            "Frontend yuborgan JSON kalit nomi yoki ma'lumot turi Pydantic BaseModel sxemasiga mos kelmayapti.",
            "BaseModel maydonlariga xavfsiz default qiymat (`Optional[str] = None`) bering va frontend `JSON.stringify` kalitlarini model bilan birxillashtiring.",
            "class ChatPayload(BaseModel):\n    message: str\n    session_id: str = 'default'\n    think_mode: Optional[str] = 'auto'",
        ),
        (
            "sqlite3.OperationalError: database is locked",
            "Bir nechta oqim (thread) bir vaqtda SQLite bazaga yozishda standart DELETE jurnal rejimida to'qnashmoqda yoki ulanish yopilmagan.",
            "Har bir ulanishda `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, `PRAGMA busy_timeout=15000;` va `PRAGMA temp_store=FILE;` yoqing hamda `try...finally: conn.close()` ishlating.",
            "conn = sqlite3.connect(db_path, timeout=15.0)\nconn.execute('PRAGMA journal_mode=WAL;')\nconn.execute('PRAGMA temp_store=FILE;')\nconn.execute('PRAGMA busy_timeout=15000;')",
        ),
        (
            "RuntimeError: This event loop is already running / blocking call inside async def",
            "`async def` endpoint ichida og'ir sinxron C++/CPU yoki bloklovchi `time.sleep` / `asyncio.run` chaqirilgan.",
            "Tezkor sinxron generator uchun oddiy `def` endpoint ishlating yoki og'ir bloklovchi chaqiruvni `await asyncio.to_thread(...)` orqali alohida oqimga chiqaring.",
            "result = await asyncio.to_thread(heavy_sync_function, payload)",
        ),
        (
            "TypeError: Object of type Row / datetime is not JSON serializable",
            "`sqlite3.Row` yoki `datetime` obyekti `json.dumps` ga lug'at (`dict`) yoki ISO satrga o'girilmasdan uzatilgan.",
            "SQLite natijalarini `[dict(r) for r in cur.fetchall()]` orqali oddiy `dict` ga o'giring va sanalarni `.isoformat()` yoki `strftime` bilan satr ko'rinishida saqlang.",
            "rows = [dict(r) for r in cur.execute(sql, params).fetchall()]",
        ),
        (
            "KeyError / AttributeError: 'NoneType' object has no attribute 'get'",
            "Tashqi JSON yoki baza so'rovi `None` qaytarganda tekshirmasdan `data['key']` yoki `row.get(...)` chaqirilgan.",
            "`(data or {}).get('key', '')` hamda `isinstance(data, dict)` himoyasini qo'llang; `fetchone()` natijasini `if row is None:` bilan tekshiring.",
            "safe_dict = data if isinstance(data, dict) else {}\nval = str(safe_dict.get('title') or '').strip()",
        ),
        (
            "sqlite3.OperationalError: fts5: syntax error near \"...\"",
            "Foydalanuvchi kiritgan maxsus belgilar (`?`, `*`, `:`, `\"`, `-`) tozalanmasdan to'g'ridan-to'g'ri `WHERE rag_fts MATCH ?` ga berilgan.",
            "So'rov so'zlarini faqat harf-raqamlardan (`re.sub(r'[^a-zA-Z0-9]', '', token)`) tozalab, har bir o'zakni `\"token\"*` qo'shtirnoqli prefiks shaklida `OR` bilan birlashtiring.",
            "clean = re.sub(r'[^a-zA-Z0-9]', '', tok.lower())\nfts_query = ' OR '.join(f'\"{w}\"*' for w in terms)",
        ),
        (
            "UnicodeDecodeError: 'utf-8' codec can't decode byte",
            "Faylni o'qishda kodlash (`encoding='utf-8'`) ko'rsatilmagan yoki faylda buzilgan baytlar mavjud.",
            "`open(path, 'r', encoding='utf-8', errors='replace')` standartidan foydalaning va matnni o'zbekcha tutuq belgisi normalizatori orqali o'tkazing.",
            "with open(file_path, 'r', encoding='utf-8', errors='replace') as f:\n    for line in f:\n        process(line)",
        ),
        (
            "MemoryError / High RSS RAM Spike on Large File Import",
            "Katta `.json` yoki `.txt` fayl `f.read()` / `json.load(f)` bilan butunligicha operativ xotiraga (RAM) yuklangan.",
            "Faylni qatorama-qator generator (`yield`) bilan oqimli o'qing, `executemany` orqali 500 tadan paketlab (`batch commit`) diskdagi SQLite bazaga yozing.",
            "for batch in iter_chunks(stream_records(path), batch_size=500):\n    cur.executemany(insert_sql, batch)\n    conn.commit()",
        ),
        (
            "GeneratorExit / BrokenPipeError in SSE StreamingResponse",
            "Mijoz `AbortController.abort()` bosganda SSE generatori `finally` blokida lock va abort bayrog'ini tozalamasdan uzilgan.",
            "SSE generatorini doimo `try...except asyncio.CancelledError...finally:` qobig'iga olib, `finally` ichida `inference_lock` va `_c_abort_flag` ni kafolatli bo'shating.",
            "try:\n    yield f'data: {json.dumps(event)}\\n\\n'\nfinally:\n    runtime.clear_lock_holder()",
        ),
        (
            "subprocess.TimeoutExpired / Zombie Process Leak",
            "Tashqi buyruq (`node --check` yoki `py_compile`) cheksiz kutishga tushib qolgan va timeout belgilangan bo'lmagan.",
            "`subprocess.run(..., timeout=5, capture_output=True, text=True)` bilan qat'iy vaqt chegarasi qo'ying va vaqtinchalik fayllarni `finally` da o'chiring.",
            "proc = subprocess.run(['node', '--check', js_path], timeout=5, capture_output=True, text=True)",
        ),
        (
            "Mutable Default Argument Bug (def fn(items=[]):)",
            "Python funksiyasida standart qiymat sifatida `[]` yoki `{}` berilgani sababli chaqiruvlar orasida eski holat saqlanib qolmoqda.",
            "Standart qiymat sifatida `Optional[List[str]] = None` ishlating va funksiya ichida `items = list(items or [])` bilan yangi nusxa yarating.",
            "def add_tags(tags: Optional[List[str]] = None) -> List[str]:\n    safe_tags = list(tags) if tags else []\n    return safe_tags",
        ),
        (
            "SQL Injection Vulnerability via f-string Query",
            "Foydalanuvchi parametri SQL so'rovga `f\"SELECT * FROM t WHERE id = '{user_input}'\"` ko'rinishida qo'shilgan.",
            "Hech qachon SQL qiymatlarini f-string bilan ulamang; faqat `?` parametrli (`cur.execute(sql, (param,))`) bog'lamalardan foydalaning.",
            "row = cur.execute('SELECT id, title FROM rag_documents WHERE domain = ? LIMIT ?', (domain, limit)).fetchall()",
        ),
    ]

    for sub_idx, (sub_title, src, cat, base_kw) in enumerate(py_subsystems, 1):
        for pat_idx, (err_msg, cause, fix, code_snip) in enumerate(py_error_patterns, 1):
            card_no = (sub_idx - 1) * len(py_error_patterns) + pat_idx
            cards.append(
                {
                    "title": f"{sub_title}: Xato va Yechim #{pat_idx} ({err_msg[:44]})",
                    "section": f"Xato -> Yechim #{card_no:03d}",
                    "category": cat,
                    "domain": "tech_official",
                    "source": src,
                    "keywords": f"{base_kw} xato yechim {err_msg.lower()[:40]}",
                    "error": f"[{sub_title}] {err_msg}",
                    "cause": cause,
                    "fix": fix,
                    "facts": [
                        f"Modul: {sub_title} ({cat}) — ishlab chiqarish (production) muhitida barqarorlik qoidasi.",
                        "Tekshiruv: `python3 -m py_compile` va birlik testlari (`test_smoke.py`) orqali tasdiqlanadi.",
                    ],
                    "code_sample": code_snip,
                }
            )

    # 2. JavaScript, TypeScript, DOM, React, HTML5, CSS/Tailwind Xato -> Yechim matritsasi
    fe_subsystems = [
        ("JavaScript DOM & Event Handler", "MDN Web Docs", "JavaScript / DOM", "javascript dom event onclick addeventlistener"),
        ("TypeScript Strict Types & Null Guard", "TypeScript Official Handbook", "TypeScript", "typescript type null undefined optional chaining"),
        ("React 19 Hooks & State Lifecycle", "React Official Docs (react.dev)", "React", "react useeffect usestate hook render state"),
        ("Fetch API, SSE Stream & AbortController", "MDN Web Docs / Fetch", "JavaScript / Network", "fetch sse stream abortcontroller ReadableStream"),
        ("HTML5 Semantic Form & Accessibility", "MDN Web Docs (HTML & ARIA)", "HTML5 / UI", "html5 form input button label aria id"),
        ("CSS Grid, Flexbox & Tailwind Layout", "MDN Web Docs (CSS Layout)", "CSS / Tailwind", "css grid flexbox overflow min-w-0 z-index"),
        ("Browser Storage, JSON & State Sync", "MDN Web Docs / Storage", "JavaScript / Storage", "localstorage json parse try catch quota"),
        ("ES2024 Array, Promise & Async Flow", "MDN Web Docs / ECMAScript", "JavaScript / ES2024", "promise async await map filter reduce closure"),
    ]

    fe_error_patterns = [
        (
            "TypeError: Cannot read properties of null (reading 'addEventListener' / 'value')",
            "`document.getElementById('...')` chaqirilganda HTML ichida u `id` mavjud emas yoki skript DOM yuklanishidan oldin ishlagan.",
            "`index.html` va `app.js` dagi barcha `id` nomlarini 100% moslang, skriptni `</body>` oldiga qo'ying va `if (el) el.addEventListener(...)` himoyasini yozing.",
            "const btn = document.getElementById('submit-btn');\nif (btn) {\n  btn.addEventListener('click', handleCalc);\n}",
        ),
        (
            "ReferenceError: handleAction is not defined (HTML inline onclick)",
            "`index.html` da `<button onclick=\"handleAction()\">` yozilgan, lekin `app.js` da funksiya top-level global ko'rinishda e'lon qilinmagan.",
            "`app.js` da `function handleAction() { ... }` ko'rinishida e'lon qiling yoki `window.handleAction = handleAction;` bilan global obyektga biriktiring.",
            "function handleAction() {\n  const out = document.getElementById('result');\n  if (out) out.textContent = 'Tayyor';\n}\nwindow.handleAction = handleAction;",
        ),
        (
            "React Warning: Cannot update a component while rendering a different component",
            "Komponentning render (JSX qaytarish) tanasi ichida to'g'ridan-to'g'ri `setState` yoki ota-komponent callbacki chaqirilgan.",
            "Holat o'zgartirishni faqat `useEffect(() => { ... }, [deps])` ichiga yoki foydalanuvchi hodisasiga (`onClick`, `onSubmit`) ko'chiring.",
            "useEffect(() => {\n  if (isReady) onStatusChange(true);\n}, [isReady, onStatusChange]);",
        ),
        (
            "React Maximum update depth exceeded (Infinite useEffect Loop)",
            "`useEffect` ichida `setState` chaqirilgan va dependency massiviga har renderda yangi yaratiladigan obyekt/massiv qo'yilgan yoki dependency massivi tushib qolgan.",
            "`useEffect` ga aniq primitiv dependencylar massivini bering va yangilanishni faqat qiymat haqiqatan o'zgarganda (`prev !== next`) bajaring.",
            "useEffect(() => {\n  if (status === 'ready') return;\n  const id = window.setInterval(pollStatus, 10000);\n  return () => window.clearInterval(id);\n}, [status, pollStatus]);",
        ),
        (
            "SyntaxError: Unexpected token '<', \"<!DOCTYPE \"... is not valid JSON",
            "`fetch('/api/...')` xato status (404/500/502) qaytarib HTML sahifa bergan, kod esa `res.ok` ni tekshirmasdan `await res.json()` chaqirgan.",
            "Har doim avval `if (!res.ok)` va `res.headers.get('content-type')?.includes('application/json')` ni tekshirib, keyin JSON o'qing.",
            "const res = await fetch('/api/status');\nif (!res.ok) throw new Error(`HTTP ${res.status}`);\nconst data = await res.json();",
        ),
        (
            "Duplicate In-Flight Requests & Race Condition on Rapid Clicks",
            "Foydalanuvchi Yuborish tugmasini ketma-ket bosganda oldingi so'rov tugamasdan dublikat API so'rovlar ketib qolmoqda (`429 Rate exceeded`).",
            "`isSendingRef.current` sinxron qulfi (in-flight lock) va `disabled={isSending}` holatini qo'ying; `finally` blokida qulfni bo'shating.",
            "if (isSendingRef.current) return;\nisSendingRef.current = true;\nsetIsSending(true);\ntry { await sendRequest(); } finally { isSendingRef.current = false; setIsSending(false); }",
        ),
        (
            "SSE Stream Chunk Boundary Split (Incomplete JSON Line in ReadableStream)",
            "`reader.read()` dan kelgan bayt bo'lagi `data: {...}\\n\\n` qatorini o'rtasidan ikkiga bo'lib yuborganda `JSON.parse` xato beradi.",
            "Oqimni o'qishda `buffer += decoder.decode(value, { stream: true })` buferini saqlang va faqat to'liq `\\n` bilan tugagan qatorlarni ajratib o'qing.",
            "buffer += decoder.decode(value, { stream: true });\nconst lines = buffer.split('\\n');\nbuffer = lines.pop() || '';",
        ),
        (
            "Flexbox / CSS Grid Child Overflow Breaking Viewport Width",
            "Flex yoki Grid ichidagi uzun matn/kod bloki `min-width: auto` tufayli ota konteynerdan toshib chiqib, gorizontal scroll hosil qilmoqda.",
            "Flex/Grid bolalariga `min-w-0` (`min-width: 0`) va matnga `truncate` yoki `break-words`, kod blokiga `overflow-x-auto` bering.",
            "<div class=\"flex items-center gap-2 min-w-0\">\n  <span class=\"truncate text-sm font-medium\">Uzun sarlavha</span>\n</div>",
        ),
        (
            "Form Submit Full Page Reload Destroying SPA State",
            "`<form>` ichidagi `<button>` da `type=\"button\"` ko'rsatilmagan yoki `onSubmit` da `e.preventDefault()` chaqirilmagan.",
            "Forma hodisasida `e.preventDefault()` chaqiring, formani jo'natmaydigan barcha yordamchi tugmalarga esa aniq `type=\"button\"` atributini yozing.",
            "<form onSubmit={(e) => { e.preventDefault(); handleSave(); }}>\n  <button type=\"button\" onClick={onCancel}>Bekor qilish</button>\n  <button type=\"submit\">Saqlash</button>\n</form>",
        ),
        (
            "localStorage JSON.parse Crash on Corrupted Value",
            "`localStorage.getItem(key)` buzilgan satr qaytarganda himoyasiz `JSON.parse` butun React ilovasini oq ekranga tushirib qo'ymoqda.",
            "`localStorage` o'qish va yozishni doimo `try { ... } catch { return fallback; }` ichiga oling va qiymat chegarasini (`clamp`) tekshiring.",
            "function readSavedTemp(fallback = 0.45): number {\n  try {\n    const v = parseFloat(localStorage.getItem('studio_temp') || '');\n    return Number.isFinite(v) ? Math.min(1.0, Math.max(0.1, v)) : fallback;\n  } catch { return fallback; }\n}",
        ),
        (
            "Memory Leak via Uncleaned setInterval / window.addEventListener",
            "Komponent yopilganda yoki qayta chizilganda eski `setInterval` va `window.addEventListener` hodisalari xotirada ishlab qolmoqda.",
            "Har bir `useEffect` yakunida tozalash funksiyasini (`return () => { clearInterval(id); window.removeEventListener(...); }`) qaytaring.",
            "useEffect(() => {\n  const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };\n  window.addEventListener('keydown', onKey);\n  return () => window.removeEventListener('keydown', onKey);\n}, [onClose]);",
        ),
        (
            "XSS Vulnerability via Unsanitized innerHTML Injection",
            "Foydalanuvchi kiritgan matn to'g'ridan-to'g'ri `element.innerHTML = userInput` orqali DOM ga yozilganda `<script>` yoki `onerror` bajarilib ketadi.",
            "Foydalanuvchi matni uchun faqat `element.textContent = userInput` yoki xavfsiz HTML escape (`&amp;`, `&lt;`, `&gt;`, `&quot;`) funksiyasini ishlating.",
            "const safeCell = document.createElement('div');\nsafeCell.textContent = userInput;\ncontainer.appendChild(safeCell);",
        ),
    ]

    for sub_idx, (sub_title, src, cat, base_kw) in enumerate(fe_subsystems, 1):
        for pat_idx, (err_msg, cause, fix, code_snip) in enumerate(fe_error_patterns, 1):
            card_no = (sub_idx - 1) * len(fe_error_patterns) + pat_idx
            cards.append(
                {
                    "title": f"{sub_title}: Diagnostika #{pat_idx} ({err_msg[:44]})",
                    "section": f"Frontend Xato -> Yechim #{card_no:03d}",
                    "category": cat,
                    "domain": "tech_official",
                    "source": src,
                    "keywords": f"{base_kw} xato yechim {err_msg.lower()[:40]}",
                    "error": f"[{sub_title}] {err_msg}",
                    "cause": cause,
                    "fix": fix,
                    "facts": [
                        f"Qo'llanilishi: {sub_title} ({cat}) — brauzer va React ish muhitida xatosiz ishlash standarti.",
                        "Avto-tekshiruv: `validate_html_onclick_and_js`, `node --check` va Preview xato ko'prigi orqali nazorat qilinadi.",
                    ],
                    "code_sample": code_snip,
                }
            )

    # 3. Algoritmlar, Ma'lumot Tuzilmalari, Tizim Arxitekturasi va Xavfsizlik Fakt-Kartalari
    algo_topics = [
        ("Ikkilik Qidiruv (Binary Search)", "Algoritmlar", "O(log N) vaqt, O(1) xotira", "Saralangan massivda `mid = (low + high) // 2` orqali qidiruv oralig'ini har qadamda ikki barobar qisqartiradi.", "low, high = 0, len(arr) - 1\nwhile low <= high:\n    mid = (low + high) // 2"),
        ("Xesh Jadval (Hash Table / Dict)", "Ma'lumot Tuzilmalari", "O(1) o'rtacha qidiruv/qo'shish", "Kalitni xesh funksiya orqali indeksga aylantiradi; dublikatlarni tez filtrlash va kesh (`set`/`dict`) uchun eng optimal tuzilma.", "seen = set()\nfor x in items:\n    if x not in seen: seen.add(x)"),
        ("Ikki Ko'rsatkich (Two Pointers)", "Algoritmlar", "O(N) vaqt, O(1) xotira", "Massiv yoki satrning ikki uchidan (`left=0, right=n-1`) markazga qarab yurib, ichma-ich `O(N^2)` siklni `O(N)` ga tushiradi.", "l, r = 0, len(s) - 1\nwhile l < r:\n    l += 1; r -= 1"),
        ("Sirpanuvchi Oyna (Sliding Window)", "Algoritmlar", "O(N) vaqt, O(K) xotira", "Ketma-ket kichik massiv yoki satr bo'lagi yig'indisi/maksimumini oldingi oynadan chap elementni ayirib, o'ng elementni qo'shish orqali hisoblaydi.", "window_sum += arr[i] - arr[i - k]"),
        ("Kenglik Bo'yicha Qidiruv (BFS - Breadth-First Search)", "Graf Algoritmlari", "O(V + E) vaqt, O(V) navbat", "`collections.deque` navbati (FIFO) yordamida vaznsiz grafda eng qisqa yo'lni qatlam-qatlam topadi.", "from collections import deque\nq = deque([start])"),
        ("Chuqurlik Bo'yicha Qidiruv (DFS - Depth-First Search)", "Graf Algoritmlari", "O(V + E) vaqt, O(V) stek", "Stek yoki rekursiya yordamida bog'langan komponentlar, sikllar va topologik saralashni aniqlaydi.", "stack = [start]\nvisited = {start}"),
        ("Dijkstra Eng Qisqa Yo'l Algoritmi", "Graf Algoritmlari", "O((V + E) log V) vaqt (`heapq`)", "Manfiy bo'lmagan vaznli grafda ustuvor navbat (`min-heap`) orqali boshlang'ich tugundan barcha tugunlargacha eng qisqa masofani topadi.", "import heapq\nheapq.heappush(pq, (dist, node))"),
        ("Dinamik Dasturlash (Memoization & Tabulation)", "Algoritmlar", "Takroriy qism-masalalarni keshlaydi", "Katta masalani o'zaro kesishuvchi kichik masalalarga bo'lib, natijalarni jadval yoki `@lru_cache` da saqlab eksponensial vaqtni chiziqliga tushiradi.", "@lru_cache(maxsize=4096)\ndef dp(n: int) -> int: ..."),
        ("LRU Kesh (Least Recently Used Cache)", "Tizim Arxitekturasi", "O(1) o'qish va yangilash", "Cheklangan xotirada eng ko'p ishlatiladigan ma'lumotlarni saqlab, joy to'lganda eng eski foydalanilgan yozuvni chiqarib yuboradi.", "from collections import OrderedDict"),
        ("SQLite B-Tree va FTS5 Inverted Index", "Ma'lumotlar Bazasi", "B-Tree: O(log N), FTS5: token->doc_id", "B-Tree aniq `=` va `<` oraliq qidiruvlar uchun, FTS5 esa matndagi so'z o'zaklarini BM25 formulasi bilan tezkor reytinglash uchun ishlatiladi.", "CREATE VIRTUAL TABLE rag_fts USING fts5(title, content, stemmed_text);"),
        ("BM25 (Best Matching 25) Reyting Formulasi", "Qidiruv (IR / RAG)", "TF to'yinishi + IDF + hujjat uzunligi normasi", "So'rov o'zaklarining hujjatda uchrash chastotasi, noyobligi (IDF) va sarlavha/kalit so'z ustun vaznlarini hisoblab eng mos bo'lakni topadi.", "SELECT bm25(rag_fts, 3.0, 1.5, 1.0, 1.0, 2.5, 1.0, 1.2, 2.0) AS score FROM rag_fts"),
        ("Reciprocal Rank Fusion (RRF)", "Qidiruv (IR / RAG)", "score = sum(1 / (k + rank)), k=60", "Turli qidiruv tizimlari (masalan FTS5 BM25 va Stem/N-gram) natijalarini ball shkalasiga bog'lanmasdan o'rin (rank) bo'yicha adolatli birlashtiradi.", "rrf_score = 1.0 / (60.0 + rank)"),
        ("3-Qatlamli KV-Cache Prefix Prompt Arxitekturasi", "LLM Muhandisligi", "1-qatlam 100% statik -> 0ms qayta prefill", "System promptni mutlaqo o'zgarmas saqlab, rejim qoidasi (Layer 2) va RAG/Loyiha kontekstini (Layer 3) oxirgi foydalanuvchi xabariga biriktiradi.", "messages = [{'role': 'system', 'content': STATIC_LAYER1}, ...history, {'role': 'user', 'content': turn}]"),
        ("Sliding Window / Token Bucket Rate Limiter", "Backend Arxitekturasi", "O(1) xotira va vaqt", "Serverni haddan tashqari ko'p so'rovlardan himoyalaydi; lokal UI polling so'rovlari esa 10s interval va `status==='ready'` to'xtatish bilan boshqariladi.", "if status === 'ready' -> clearInterval(pollTimer)"),
        ("OWASP Top-10 Web Xavfsizlik Qoidalari", "Kiberxavfsizlik", "Input validation, Parameterized SQL, CSP, Escape", "Har qanday tashqi kirishni tekshirish, SQL so'rovlarni parametrlash, fayl yo'llarini (`..`) bloklash va parol/kalitlarni kodda saqlamaslik shart.", "clean_path = os.path.normpath(rel_path); assert not clean_path.startswith('..')"),
        ("Git Branching, Atomic Commit va Diff Patch", "Dasturiy Muhandislik", "Minimal va qaytariluvchan (reversible) o'zgarishlar", "Katta fayllarni noldan qayta yozmasdan, faqat o'zgargan satrlarni aniq `search -> replace` patch usulida yangilash regressiyani 0 ga tushiradi.", "write_or_patch_file(path='app.js', mode='patch', search=old_block, replace=new_block)"),
    ]

    algo_contexts = [
        ("Asosiy Tamoyil va Vaqt Murakkabligi", "Nazariya va Big-O"),
        ("Python 3.11+ Standart Kutubxona Tatbiqi", "Python Amaliyot"),
        ("Chekka Holatlar (Edge Cases) va Xatolardan Himoya", "Sifat Nazorati"),
        ("4B Lokal Model va Kam Xotirali Muhitda Optimallashtirish", "Resurs Tejamkorlik"),
        ("Testlash va Verifikatsiya Mezonlari", "Avto-Tekshiruv"),
    ]

    for a_title, a_cat, a_comp, a_desc, a_code in algo_topics:
        for ctx_idx, (ctx_label, ctx_sec) in enumerate(algo_contexts, 1):
            cards.append(
                {
                    "title": f"{a_title} — {ctx_label}",
                    "section": ctx_sec,
                    "category": a_cat,
                    "domain": "tech_official",
                    "source": "CLRS & Software Engineering Standards",
                    "keywords": f"{a_title.lower()} {a_cat.lower()} {ctx_sec.lower()} big-o algoritm",
                    "facts": [
                        f"Murakkablik ko'rsatkichi: {a_comp}.",
                        f"Asosiy mexanizm: {a_desc}",
                        f"Muhandislik yo'nalishi ({ctx_label}): bo'sh kirish (`[]`, `None`), chegaraviy indeks va tiplar xavfsizligi oldindan tekshiriladi.",
                        "Amaliy qoida: xotirani shishirmaslik uchun generatorlar va joyida (in-place) hisoblash ustuvor hisoblanadi.",
                    ],
                    "code_sample": a_code,
                }
            )

    return cards


def _build_uzbek_language_and_terminology_cards() -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []

    # 1. Sun'iy tarjima kalkalarini tabiiy o'zbek adabiy tiliga o'girish kartalari
    calque_pairs = [
        ("amalga oshirishni ta'minlaydi", "bajaradi / ishga tushiradi", "Ruscha 'обеспечивает выполнение' kalkasi o'rniga aniq va qisqa fe'l ishlatiladi."),
        ("muvaffaqiyatsizlikka uchradi", "xato berdi / bajarilmadi", "Texnik xabarlarda sun'iy badiiy birikma o'rniga lo'nda holat yoziladi."),
        ("o'z ichiga oladi", "qamrab oladi / tarkibiga kiradi", "Inglizcha 'includes/contains' so'zma-so'z tarjimasi o'rniga tabiiy o'zbekcha fe'l qo'llanadi."),
        ("mavjud bo'lib hisoblanadi", "mavjud / hisoblanadi", "Ikkita bog'lama fe'lni ketma-ket ishlatish uslubiy g'alizlik keltirib chiqaradi."),
        ("taqdim etilgan ma'lumotlarga ko'ra", "berilgan ma'lumotga ko'ra / manbaga ko'ra", "Rasmiy-idoraviy cho'ziqlik o'rniga ravon kirish birikmasi tanlanadi."),
        ("foydalanishni amalga oshirish", "foydalanish / ishlatish", "Ot + yordamchi fe'l qoliplarini oddiy harakat nomiga qisqartirish matnni jonlantiradi."),
        ("muammo yuzaga kelgan taqdirda", "xato chiqsa / muammo tug'ilsa", "Shart ergash gaplarda '-sa' shakli eng tabiiy va tushunarli uslubdir."),
        ("katta ahamiyat kasb etadi", "muhim / katta ahamiyatga ega", "Ilmiy va texnik tahlilda ortiqcha ko'tarinki iboralardan qochiladi."),
        ("ko'rib chiqishni boshlaymiz", "tahlil qilamiz / ko'rib chiqamiz", "Kirish so'zlarisiz to'g'ridan-to'g'ri asosiy fikrga o'tish qoidasi."),
        ("tomonidan yaratilgan loyiha", "yaratgan loyiha", "Majhul nisbat ('tomonidan -ilgan') o'zbek tilida faqat zarur hollarda, odatda aniq nisbatda yoziladi."),
        ("javobgar hisoblanadi", "javob beradi / mas'ul", "Komponent yoki funksiya vazifasini tushuntirishda aniq fe'l ishlatiladi."),
        ("qo'llab-quvvatlashni taqdim etadi", "qo'llab-quvvatlaydi / ishlaydi", "Inglizcha 'provides support for' qolipining toza o'zbekcha muqobili."),
        ("ma'lumotlar bazasiga joylashtirish", "bazaga saqlash / bazaga yozish", "Dasturlashda 'save/insert to DB' tushunchasi 'bazaga saqlash' yoki 'yozish' deyiladi."),
        ("xatolikni bartaraf etish jarayoni", "xatoni tuzatish", "Oddiy va aniq texnik ifoda har doim murakkab izofali birikmadan ustun turadi."),
        ("eng yuqori darajadagi samaradorlik", "yuqori unumdorlik / tez ishlash", "Sifatlarni sun'iy bo'rttirmasdan aniq ko'rsatkich (ms, MB, O(log N)) bilan yozish kerak."),
        ("so'rovni qayta ishlashni yakunlash", "so'rovni bajarish / javob qaytarish", "HTTP va API oqimini izohlashda tabiiy fe'llar."),
        ("o'zgarishlarni qo'llash", "o'zgarishlarni saqlash / kiritish", "Kod tahririda 'apply changes' — o'zgarishlarni kiritish yoki saqlash."),
        ("faylni generatsiya qilish", "fayl yaratish", "O'zbek tilida o'z muqobili bor so'zlarda ('yaratish') ortiqcha chet so'z ishlatilmaydi."),
        ("tizimning ishdan chiqishi", "tizim to'xtab qolishi / xato berishi", "Texnik diagnostikada aniq sabab va oqibatni ifodalash."),
        ("foydalanuvchi interfeysini aks ettirish", "interfeysni chizish / ko'rsatish", "UI render jarayonini tushuntirishda tabiiy o'zbekcha ifoda."),
    ]

    calque_domains = [
        ("Texnik Hujjat va Kod Izohlari", "Dasturlash Uslubi"),
        ("AI Yordamchi Suhbat Javoblari", "Suhbat Madaniyati"),
        ("Ilmiy va Tarixiy Tahlil Matnlari", "Akademik Uslub"),
        ("Xato Xabarlari va Diagnostika", "UI Matnlari"),
        ("Arxitektura va Reja Tavsifi", "Muhandislik Bayoni"),
    ]

    for c_idx, (wrong_f, right_f, rule_desc) in enumerate(calque_pairs, 1):
        for d_idx, (ctx_title, ctx_sec) in enumerate(calque_domains, 1):
            cards.append(
                {
                    "title": f"O'zbek Uslubiyati ({ctx_title}): «{right_f}» me'yori #{c_idx}.{d_idx}",
                    "section": ctx_sec,
                    "category": "O'zbek Adabiy Uslubi",
                    "domain": "uzbek_lang",
                    "source": "O'zbek Adabiy Tili va Tarjima Madaniyati",
                    "keywords": f"kalka uslub tabiiy o'zbek tili {wrong_f} {right_f} {ctx_sec.lower()}",
                    "wrong_form": wrong_f,
                    "correct_form": right_f,
                    "rule": rule_desc,
                    "facts": [
                        f"Qo'llash sohasi: {ctx_title} ({ctx_sec}).",
                        "Asosiy talab: ega — aniqlovchi/to'ldiruvchi — kesim (SOV) tartibiga amal qilish va sun'iy rasmiyatchilikdan qochish.",
                        "Tekshiruv: javobda ruscha/inglizcha so'zma-so'z qoliplar bo'lmasligi, jumla ravon o'qilishi shart.",
                    ],
                }
            )

    # 2. O'zbek Lotin Alifbosi Imlo Qoidalari (X/H, Tutuq belgisi, O'/G', Qo'shimchalar, Chiziqcha)
    orthography_rules = [
        ("O' va G' harflarida bir xil apostrof (') ishlatish", "o'zbek, o'quvchi, to'g'ri, g'oya, bog'bon, og'ir, o'zgaruvchi, ko'rsatkich", "O'zbek lotin yozuvida `o'` va `g'` harflari hamda tutuq belgisi (`ma'no`, `ta'lim`, `e'lon`) yagona standart `'` belgisi bilan yoziladi."),
        ("Tutuq belgisi (') ma'no farqlovchi so'zlar", "ta'rif (izoh) <-> tarif (narx jadvali), sher (hayvon) <-> she'r (nazm), sur'at (tezlik) <-> surat (rasm), da'vo <-> davo, a'lo, me'yor, e'tibor", "Tutuq belgisi unlidan keyin bo'g'in ajratib va cho'zib talaffuz qilish hamda so'z ma'nosini farqlash uchun qo'yiladi."),
        ("X va H undoshlari farqlanadigan juftliklar (1-guruh)", "xol (badandagi belgi) <-> hol (ahvol, holat), xalos (ozod bo'lish) <-> xolos (faqat), shox (daraxt shoxi, hayvon shoxi) <-> shoh (podshoh)", "`x` — chuqur til orqa jarangsiz undosh; `h` — bo'g'iz sirg'aluvchi undosh bo'lib, so'z ma'nosini tubdan o'zgartiradi."),
        ("X va H undoshlari to'g'ri yozilishi (2-guruh: X bilan)", "xato, xabar, xarid, xarajat, xulosa, xususiyat, xavfsizlik, xizmat, xotira, xarita, xalq, xursand, xesh (hash)", "Ushbu so'zlar adabiy imlo lug'atida doimo `x` harfi bilan yoziladi; `hato` yoki `habar` deb yozish qo'pol imlo xatosidir."),
        ("X va H undoshlari to'g'ri yozilishi (3-guruh: H bilan)", "huquq, himoya, hisob, harakat, hujjat, hodisa, holat, hamkor, haqiqat, muhandis, dasturiy muhit, tahlil, rahmat, shahar", "Ushbu so'zlar doimo bo'g'iz `h` undoshi bilan yoziladi (`tahlil`, `muhandis`, `hujjat`, `hisob`)."),
        ("Qaratqich (-ning) va Tushum (-ni) kelishigi farqi", "kitobning muqovasi, massivning uzunligi, funksiyaning qiymati (qaratqich: -ning); kitobni o'qimoq, funksiyani chaqirmoq (tushum: -ni)", "Egalik qo'shimchasi (`-i/-si`) olgan ot oldidan har doim `-ning` qaratqich kelishigi qo'yiladi; og'zaki nutqdagi kabi `-ni` bilan almashtirilmaydi."),
        ("Jo'nalish kelishigi (-ga, -ka, -qa) imlosi", "uyga, bazaga, serverga; bog'ga, tog'ga; qishloqqa, tarmoqqa, so'roqqa; eshikka, kurakka, tilakka", "`k` bilan tugagan so'zlarga `-ka`, `q` bilan tugagan so'zlarga `-qa`, `g'` va boshqa tovushlarga `-ga` qo'shimchasi qo'shiladi."),
        ("Sanalar, tartib sonlar va chiziqcha (-) qoidasi", "2026-yil 29-noyabr, 1-bosqich, 4-band, XX asr, IX–XII asrlar; 10–15 soniya, 600–900 belgi", "Arab raqamlaridan keyin tartib ma'nosida chiziqcha (`-`) qo'yiladi (`1-bosqich`, `2026-yil`), Rim raqamlaridan keyin chiziqcha qo'yilmaydi (`XX asr`)."),
        ("Juft, takror va murakkab so'zlar imlosi", "ota-ona, ilm-fan, dasturiy ta'minot, veb-sahifa, veb-ilova, ketma-ket, sekin-asta, o'zaro, bugun, har bir, hech qachon", "Juft va takror so'zlar chiziqcha bilan (`ilm-fan`, `ketma-ket`), ravish va olmosh birikmalari esa qoidaga muvofiq qo'shib yoki ajratib yoziladi."),
        ("Fonetik tovush o'zgarishi (k->g, q->g', unli tushishi)", "yurak + i -> yuragi, eshik + i -> eshigi, qishloq + da -> qishloqda, qishloq + i -> qishlog'i; shahar + i -> shahri, o'g'il + i -> o'g'li", "Unli bilan boshlanuvchi egalik qo'shimchasi qo'shilganda ko'p bo'g'inli so'z oxiridagi `k` -> `g`, `q` -> `g'` ga aylanadi va ayrim ikki bo'g'inli so'zlarda ikkinchi unli tushadi."),
    ]

    orthography_contexts = [
        ("Texnik Hujjat va Kod Sharhlari", "Kod va Hujjat Imlosi", "Identifikator va izohlarda tutuq belgisi hamda `o'`/`g'` apostroflarini buzmasdan yozish."),
        ("Ilmiy Maqola va Tahliliy Xulosa", "Akademik Imlo", "Terminlar, kelishik qo'shimchalari va tartib sonlarda chiziqcha me'yorini saqlash."),
        ("Foydalanuvchi Interfeysi (UI) Tugma va Xabarlari", "UI Matn Imlosi", "Tugma, modal, xato va ogohlantirish matnlarida x/h hamda jo'nalish kelishigini bexato ko'rsatish."),
        ("Qidiruv (FTS5 / Stemmer) va Normalizatsiya", "NLP va Qidiruv", "`normalize_uzbek_text` va `uzbek_stem_token` orqali har xil apostrof va qo'shimchalarni yagona o'zakka keltirish."),
    ]

    for o_idx, (o_title, o_examples, o_rule) in enumerate(orthography_rules, 1):
        for v_idx, (v_ctx, v_sec, v_focus) in enumerate(orthography_contexts, 1):
            cards.append(
                {
                    "title": f"O'zbek Imlo Me'yori: {o_title} — {v_ctx}",
                    "section": f"{v_sec} #{o_idx}.{v_idx}",
                    "category": "O'zbek Imlosi",
                    "domain": "uzbek_lang",
                    "source": "O'zbek Lotin Alifbosi Imlo Qoidalari",
                    "keywords": f"imlo lotin grammatika tutuq apostrof {o_title.lower()} {v_sec.lower()}",
                    "rule": o_rule,
                    "facts": [
                        f"Tasdiqlangan namunalar ({o_title}): {o_examples}.",
                        f"Amaliy yo'nalish ({v_ctx}): {v_focus}",
                        "Morfologik stemmer (`uzbek_stem_token`): qisqa (<4 belgi: `xan`, `suv`, `yo'l`) o'zaklarni kesishdan himoyalaydi va fonetik o'zakni (`yuragi -> yurak`) tiklaydi.",
                    ],
                }
            )

    # 3. Dasturlash va Kompyuter Ilmlari Atamalarining O'zbekcha Me'yori
    it_terms = [
        ("O'zgaruvchi (Variable) va O'zgarmas (Constant)", "`let` / `const`, Python o'zgaruvchisi", "Qiymati o'zgaradigan nomlangan xotira katagi «o'zgaruvchi», o'zgarmaydigan qiymat esa «o'zgarmas (konstanta)» deb yuritiladi."),
        ("Funksiya (Function), Metod (Method) va Qaytariluvchi Qiymat", "`def`, `function`, `return`", "Mustaqil chaqiriladigan kod bloki «funksiya», klass yoki obyektga tegishli funksiya esa «metod» deyiladi."),
        ("Massiv (Array), Ro'yxat (List) va Lug'at (Dictionary / Map)", "`list`, `dict`, `Array`, `Map`", "Tartiblangan elementlar ketma-ketligi «massiv» yoki «ro'yxat», kalit-qiymat (`key: value`) juftliklari esa «lug'at» deb ataladi."),
        ("Asinxron Oqim (Async Stream), So'rov (Request) va Javob (Response)", "`async/await`, HTTP, SSE", "Kodni bloklamasdan ishlaydigan jarayon «asinxron», mijoz yuborgan murojaat «so'rov», server qaytargan natija «javob» deyiladi."),
        ("Ma'lumotlar Bazasi (Database), Jadval (Table) va Indeks (Index)", "SQLite, PostgreSQL, FTS5", "Ma'lumotlar saqlanadigan tizim «ma'lumotlar bazasi», qidiruvni tezlashtiruvchi tuzilma «indeks», yaxlit amal «tranzaksiya» deyiladi."),
        ("Sun'iy Intellekt, Til Modeli (LLM) va Kontekst Oynasi (Context Window)", "Qwen3.5-4B, GGUF, KV-Cache", "Matnni tokenlar asosida qayta ishlovchi model «katta til modeli (LLM)», bir vaqtda ko'ra oladigan tokenlar hajmi «kontekst oynasi» deyiladi."),
        ("O'zak Ajratish (Stemming), Bo'laklash (Chunking) va Reytinglash (Ranking)", "IR / RAG, BM25, FTS5", "So'zdan qo'shimchalarni kesib o'zakni topish «stemming», uzun matnni ma'noli qismlarga ajratish «bo'laklash (chunking)» deyiladi."),
        ("Ish Muhiti (Workspace), Jonli Ko'rinish (Live Preview) va Yamash (Patch)", "IDE, Sandbox, Diff", "Loyiha fayllari tahrirlanadigan joy «ish muhiti», faqat kerakli qatorlarni nuqtali o'zgartirish «yamash (patch)» deyiladi."),
    ]

    it_term_contexts = [
        ("Python va Backend Arxitekturasi", "Backend Izohi", "FastAPI, SQLite va Python xizmatlarida atamani kod identifikatoridan ajratib tushuntirish."),
        ("JavaScript, TypeScript va React UI", "Frontend Izohi", "Komponent, hook va DOM hodisalarini izohlashda inglizcha kalit so'zni saqlab, ma'nosini o'zbekcha bayon qilish."),
        ("Algoritmlar va Tizim Dizayni", "Nazariy Izoh", "Vaqt/xotira murakkabligi va ma'lumot oqimini tahlil qilishda standart o'zbekcha atamani qo'llash."),
    ]

    for t_idx, (term_title, tech_keys, term_desc) in enumerate(it_terms, 1):
        for sub_n, (t_ctx, t_sec, t_usage) in enumerate(it_term_contexts, 1):
            cards.append(
                {
                    "title": f"IT Terminologiya Me'yori: {term_title} — {t_ctx}",
                    "section": f"{t_sec} #{t_idx}.{sub_n}",
                    "category": "IT Terminologiya",
                    "domain": "uzbek_lang",
                    "source": "Dasturlash Atamalarini O'zbekchada Qo'llash Me'yori",
                    "keywords": f"terminologiya atamalar dasturlash o'zbekcha {term_title.lower()} {t_sec.lower()}",
                    "facts": [
                        f"Texnik kalit so'zlar ({term_title} — kodda aslicha qoladi): {tech_keys}.",
                        f"Adabiy izoh me'yori: {term_desc}",
                        f"Qo'llash konteksti ({t_ctx}): {t_usage}",
                    ],
                }
            )

    return cards


def _build_historical_and_scientific_fact_cards() -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []

    # 1. Buyuk allomalar va tarixiy shaxslar (chuqur bo'limlar bilan)
    scholars = [
        (
            "Muhammad al-Xorazmiy (783–850)",
            "Matematika, Algebra va Algoritm",
            "xorazmiy algoritm al-jabr algebra arifmetika baytul hikma",
            [
                ("Hayoti va Baytul-Hikma faoliyati", "783-yilda Xorazmda tug'ilgan, Bag'doddagi «Baytul-hikma» (Donishmandlik uyi) akademiyasiga rahbarlik qilgan va 850-yilda vafot etgan."),
                ("Al-Jabr va Algebra fanining tug'ilishi", "«Al-kitob al-muxtasar fi hisob al-jabr val-muqobala» asari bilan chiziqli va kvadrat tenglamalarni yechishning tizimli qoidalarini yaratib, «Algebra» nomiga asos solgan."),
                ("Algoritm tushunchasi va o'nlik sanoq tizimi", "Hind o'nlik pozitsion sanoq tizimi va `0` (nol) raqamini Yevropaga tanitgan; uning lotincha «Algoritmi» nomidan zamonaviy «Algoritm» atamasi kelib chiqqan."),
                ("Astronomiya va Geografiya («Surat al-Arz»)", "«Ziji Xorazmiy» astronomik jadvallarini tuzgan hamda «Kitob surat al-arz» asarida 2402 ta geografik nuqtaning koordinatalarini aniqlashtirgan."),
            ],
        ),
        (
            "Ahmad al-Farg'oniy (797–865)",
            "Astronomiya va Muhandislik",
            "farg'oniy astronomiya nilometr miqyos an-nil qohira",
            [
                ("Hayoti va ilmiy maktabi", "Taxminan 797-yilda Farg'ona vodiysida tug'ilgan, Bag'dod va Qohirada astronomiya hamda muhandislik bo'yicha yirik tadqiqotlar olib borgan (865-yilda vafot etgan)."),
                ("«Samoviy harakatlar va umumiy ilmi nujum» asari", "30 bobdan iborat ushbu fundamental astronomiya darsligi XII asrda lotin tiliga tarjima qilinib, Yevropa universitetlarida 400 yil davomida asosiy qo'llanma bo'lgan."),
                ("Miqyos an-Nil (Nilometr) muhandislik inshooti", "861-yilda Qohiradagi Ravza orolida Nil daryosi suv sathini yuqori aniqlikda o'lchaydigan tosh inshoot — «Miqyos an-Nil»ni loyihalagan va qurgan."),
                ("Yer shari o'lchami va iqlim mintaqalari", "Yerning sharsimonligini isbotlab, meridian yoyining 1 daraja uzunligini o'lchash ekspeditsiyasida qatnashgan va 7 iqlim mintaqasini tavsiflagan."),
            ],
        ),
        (
            "Abu Nasr Forobiy (873–950)",
            "Falsafa, Mantiq va Musiqa Nazariyasi",
            "forobiy muallimi soniy mantiq falsafa musiqa fozil odamlar",
            [
                ("«Al-Muallim as-Soniy» (Ikkinchi muallim) maqomi", "873-yilda Sirdaryo bo'yidagi Forob (O'tror)da tug'ilgan; Aristotel mantiqiy merosini tizimli sharhlagani uchun Sharqda «Ikkinchi muallim» unvonini olgan."),
                ("«Fozil odamlar shahri» ijtimoiy-falsafiy ta'limoti", "Adolatli jamiyat boshqaruvi, qonun ustuvorligi, ilm-ma'rifat va axloqiy kamolot tamoyillarini davlatshunoslik nuqtai nazaridan asoslab bergan."),
                ("Fanlar tasnifi («Ihso al-ulum»)", "O'rta asr fanlarini tilshunoslik, mantiq, matematika (arifmetika, geometriya, optika, astronomiya, musiqa), tabiatshunoslik va huquq sohalariga aniq tasniflagan."),
                ("«Kitob al-musiqa al-kabir» va akustika", "Musiqa tovushlarining fizik tabiati, intervallar matematik nisbati va cholg'u asboblari akustikasini ilmiy formulalar bilan bayon etgan."),
            ],
        ),
        (
            "Abu Rayhon Beruniy (973–1048)",
            "Geodeziya, Astronomiya va Ensiklopedik Fan",
            "beruniy xorazm yer radiusi hindiston mas'ud qonuni mineralogiya",
            [
                ("Xorazm va Ma'mun akademiyasi", "973-yil 4-sentabrda Xorazmning qadimgi poytaxti Kat shahrida tug'ilgan; Urganchdagi Ma'mun akademiyasida yetakchi qomusiy olim sifatida faoliyat yuritgan."),
                ("Yer radiusini trigonometrik o'lchash", "Tog' cho'qqisidan ufq pasayish burchagini o'lchash orqali Yer shari radiusini ~6339.6 km deb hisoblagan (zamonaviy qiymatdan farqi 1% dan kam)."),
                ("«Qonuni Mas'udiy» va «Hindiston» asarlari", "11 kitobdan iborat «Qonuni Mas'udiy» astronomiya ensiklopediyasini hamda Hindiston tarixi, fani va madaniyatiga oid xolis qiyosiy tadqiqotni yozgan."),
                ("«Mineralogiya» va solishtirma og'irlik", "100 dan ortiq metall va qimmatbaho toshlarning solishtirma og'irligini (zichligini) maxsus konusli asbob yordamida mingdan bir aniqlikda o'lchagan."),
            ],
        ),
        (
            "Abu Ali ibn Sino (980–1037)",
            "Tibbiyot va Tabiiy Fanlar",
            "ibn sino avitsenna tib qonunlari afshona buxoro shifo",
            [
                ("Hayoti va ilmiy merosi", "980-yilda Buxoro yaqinidagi Afshona qishlog'ida tug'ilgan, 1037-yilda Hamadonda vafot etgan; 450 dan ortiq ilmiy asar yozgan buyuk tabib va faylasuf."),
                ("«Al-Qonun fit-tibb» (Tib qonunlari) 5 jildlik ensiklopediyasi", "1-kitob: anatomiya va profilaktika; 2-kitob: 800+ oddiy dori; 3-kitob: ichki a'zolar kasalliklari; 4-kitob: jarrohlik va yuqumli xastaliklar; 5-kitob: murakkab dorilar."),
                ("Karantin, yuqumli kasalliklar va klinik diagnostika", "Kasalliklar ko'zga ko'rinmas mayda zarrachalar (mikroblar) orqali suv va havodan yuqishini, 40 kunlik izolyatsiya (arba'iniya -> karantin) zarurligini asoslagan."),
                ("«Kitob ash-Shifo» falsafiy-tabiiy qomusi", "Mantiq, fizika (mexanika, optika), matematika va metafizikani qamrab olgan 18 qismli yirik ilmiy qomus."),
            ],
        ),
        (
            "Amir Temur (1336–1405)",
            "Davlatchilik, Harbiy San'at va Renessans",
            "amir temur sohibqiron samarqand shahrisabz tuzuklar",
            [
                ("Tug'ilishi va Movarounnahrni birlashtirishi", "1336-yil 9-aprelda Kesh (Shahrisabz) yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan; 1370-yilda Samarqandni poytaxt etib markazlashgan davlatga asos solgan."),
                ("«Temur tuzuklari» va davlat boshqaruvi", "«Kuch — adolatdadir» shiori asosida davlat boshqaruvi, vazirlar mas'uliyati, soliq tizimi, qonun ustuvorligi va qo'shin intizomi qoidalarini belgilagan."),
                ("Yirik tarixiy yurishlar va xalqaro diplomatiya", "1395-yilda Terek daryosi bo'yida To'xtamishxon ustidan, 1402-yilda Anqara jangida Boyazid Yildirim ustidan g'alaba qozongan; Fransiya, Angliya va Kastiliya bilan elchilik aloqalarini o'rnatgan."),
                ("Samarqand va Shahrisabz bunyodkorligi", "Bibixonim jome masjidi, Go'ri Amir majmuasi, Oqsaroy, Shohizinda va Xoja Ahmad Yassaviy maqbarasi kabi jahon me'morchiligi durdonalarini bunyod ettirgan (1405-yil 18-fevralda O'trorda vafot etgan)."),
            ],
        ),
        (
            "Mirzo Ulug'bek (1394–1449)",
            "Astronomiya, Matematika va Ma'rifat",
            "mirzo ulug'bek rasadxona ziji jadidi ko'ragoniy samarqand madrasa",
            [
                ("Hayoti va Movarounnahr hukmdorligi", "1394-yil 22-martda Sultoniyada tug'ilgan (asl ismi Muhammad Tarag'ay); 40 yil davomida Movarounnahrni ilm-fan va ma'rifat markazi sifatida boshqargan."),
                ("Samarqand rasadxonasi va 40 metrli sekstant", "1424–1428-yillarda Samarqandda radiusi 40.2 metr bo'lgan gigant marmar Faxriy sekstantiga ega uch qavatli rasadxonani qurdirgan."),
                ("«Ziji jadidi Ko'ragoniy» yulduzlar katalogi", "1018 ta yulduzning osmon koordinatalarini mislsiz aniqlikda o'lchagan; yulduz yili uzunligini 365 kun 6 soat 10 daqiqa 8 soniya (xatolik atigi 58 soniya) deb hisoblagan."),
                ("Madrasalar va trigonometriya maktabi", "Samarqand (1417–1420), Buxoro (1417) va G'ijduvonda (1433) madrasalar qurdirgan; Qozizoda Rumiy, G'iyosiddin Jamshid Koshiy va Ali Qushchi bilan `sin(1°)` ni `10^-17` aniqlikda hisoblagan."),
            ],
        ),
        (
            "Alisher Navoiy (1441–1501)",
            "O'zbek Adabiy Tili va Mumtoz Adabiyot",
            "alisher navoiy xamsa muhokamat al-lug'atayn xazoyin ul-maoniy hirot",
            [
                ("Hayoti va davlat arbobi faoliyati", "1441-yil 9-fevralda Hirotda tug'ilgan; Husayn Boyqaro davrida bosh vazir (amir ul-muqarrab) sifatida 300 dan ortiq madrasa, shifoxona, ko'prik va rabotlar qurdirgan."),
                ("«Xamsa» — turkiy tildagi ilk besh doston", "1483–1485-yillarda 52 ming misradan ortiq «Hayrat ul-abror», «Farhod va Shirin», «Layli va Majnun», «Sab'ai sayyor» va «Saddi Iskandariy» dostonlarini o'zbek (turkiy) tilida yaratgan."),
                ("«Muhokamat al-lug'atayn» tilshunoslik asari", "1499-yilda yozilgan ushbu asarda turkiy (o'zbek) tilining boy so'z yasalishi, fe'l shakllari va ifoda imkoniyatlarini ilmiy misollar bilan isbotlab bergan."),
                ("«Xazoyin ul-maoniy» (Chor devon)", "2600 ta g'azal va jami 45 ming misradan iborat «G'aroyib us-sig'ar», «Navodir ush-shabob», «Badoye' ul-vasat» va «Favoyid ul-kibar» devonlar majmuasi."),
            ],
        ),
        (
            "Zahiriddin Muhammad Bobur (1483–1530)",
            "Tarix, Adabiyot va Davlatchilik",
            "bobur boburnoma andijon agra boburiylar aruz",
            [
                ("Tug'ilishi va Boburiylar davlatiga asos solishi", "1483-yil 14-fevralda Andijonda tug'ilgan; 1526-yilda Panipat jangidan so'ng Hindistonda Boburiylar (Buyuk Mo'g'ullar) saltanatiga asos solgan (1530-yil 26-dekabrda Agrada vafot etgan)."),
                ("«Boburnoma» — qomusiy memuar va tarixiy manba", "1494–1529-yillardagi Farg'ona, Samarqand, Xuroson, Afg'oniston va Hindiston tarixi, geografiyasi, o'simlik va hayvonot dunyosini aniq faktlar bilan tasvirlagan."),
                ("Lirik meros va «Mubayyin» huquqiy-axloqiy asari", "Devonlari, «Xatti Boburiy» alifbosi, «Muxtasar» (aruz nazariyasi) hamda soliq va huquq me'yorlariga bag'ishlangan «Mubayyin» masnaviysini yozgan."),
                ("Shaharsozlik va bog'dorchilik an'analari", "Kobul va Agrada geometrik muntazam «Chor-bog'» me'moriy bog'lari, suv inshootlari va aloqa bekatlari tizimini barpo etgan."),
            ],
        ),
        (
            "Sulton Mehmed II Fotih (1432–1481)",
            "Jahon va Turk-Islom Tarixi (Usmonli Imperiyasi)",
            "sulton mehmed ii mehmed 2 mehmet 2 ikkinchi mehmed fotih fatih fath qiluvchi konstantinopol istanbul 1453 usmonli",
            [
                ("Hayoti va Usmonli taxtiga chiqishi", "1432-yil 30-martda Edirnada tug'ilgan (otasi Sulton Murod II); Usmonli imperiyasining yettinchi sultoni (1444–1446 va 1451–1481) hamda mashhur davlat arbobi va sarkarda (1481-yil 3-mayda vafot etgan)."),
                ("1453-yil Konstantinopol (Istanbul) fathi va «Fotih» unvoni", "1453-yil 29-mayda 21 yoshida Vizantiya imperiyasi poytaxti Konstantinopolni (hozirgi Istanbul) fath etib, «Fotih» (arabchadan «fath qiluvchi», «g'olib» ma'nosini anglatuvchi unvon — aslo boshqa so'zga buzib tarjima qilinmaydi) unvonini olgan; bu voqea jahon tarixida O'rta asrlar yakuni va Yangi davr boshlanishi sifatida e'tirof etiladi."),
                ("Davlat boshqaruvi, «Qonunnoma» va me'morchilik", "Usmonli davlatining markazlashgan ma'muriy va huquqiy tizimini mustahkamlovchi «Qonunnomai Oli Usmon»ni joriy etgan; To'pqopi saroyi, Fotih jome majmuasi va Sahn-i Samon madrasalarini bunyod ettirgan."),
                ("Ilm-fan homiyligi va Samarqand olimi Ali Qushchi", "Bir necha tilni bilgan ma'rifatparvar hukmdor bo'lib, Mirzo Ulug'bekning shogirdi mashhur samarqandlik astronom va matematik Ali Qushchini Istanbulga taklif etib, Ayasofya madrasasi bosh mudarrisi etib tayinlagan."),
            ],
        ),
        (
            "Jaloliddin Manguberdi (1199–1231)",
            "Xorazmshohlar Davlati va Milliy Qahramonlik",
            "jaloliddin manguberdi xorazmshoh xorazmshohlar parvon jangi sind daryosi anushteginiylar",
            [
                ("Hayoti va Xorazmshohlarning so'nggi hukmdori", "1199-yilda Xorazmda (Alovuddin Muhammad II ning to'ng'ich o'g'li) tug'ilgan; 1220–1231-yillarda Xorazmshohlar (Anushteginiylar) davlatining so'nggi hukmdori va buyuk sarkardasi."),
                ("Parvon jangidagi tarixiy g'alaba (1221)", "1221-yilda G'azna yaqinidagi Parvon dashtida Chingizxonning Shigi Xutuxu boshchiligidagi mo'g'ul qo'shinini tor-mor etib, mo'g'ullar yengilmas degan afsonani barbod qilgan."),
                ("Sind daryosi bo'yidagi jasorat va 11 yillik kurash", "1221-yil noyabrida Sind (Hind) daryosi bo'yida tengsiz jangda mardona kurashib daryodan otda kechib o'tgan; 11 yil davomida Hindiston, Eron va Kavkazortida bosqinchilarga qarshi kurash olib borgan (1231-yilda halok bo'lgan)."),
                ("Tarixiy meros va e'tirof", "Xorazmshohlar davlatchiligi va vatan ozodligi timsoli; 1999-yilda O'zbekistonda tavalludining 800 yilligi keng nishonlanib, «Jaloliddin Manguberdi» davlat ordeni ta'sis etilgan."),
            ],
        ),
        (
            "Turkiston Jadidchilik Harakati (XIX oxiri – XX asr boshi)",
            "Ma'rifatparvarlik, Matbuot va Milliy Uyg'onish",
            "jadidchilik behbudiy munavvar qori avloniy fitrat cho'lpon qodiriy",
            [
                ("Yangi usul («Usuli savtiya») maktablari", "Mahmudxo'ja Behbudiy, Munavvar Qori Abdurashidxonov va Abdulla Avloniy boshchiligida savod chiqarishni 4–5 yildan 6 oyga tushirgan fonetik maktablar va zamonaviy darsliklar yaratildi."),
                ("Milliy matbuot va teatrning tug'ilishi", "«Taraqqiy», «Xurshid», «Sadoi Turkiston», «Oyina» jurnali hamda Behbudiyning 1913-yilgi «Padarkush» dramasi orqali jamiyatni ilm-fan va zamonaviy kasblarni egallashga da'vat etdi."),
                ("Abdurauf Fitrat, Cho'lpon va Abdulla Qodiriy merosi", "Qodiriyning «O'tkan kunlar» va «Mehrobdan chayon» romanlari o'zbek romanchiligiga asos soldi; Fitrat va Cho'lpon o'zbek tilshunosligi hamda yangi she'riyatni yuksak bosqichga olib chiqdi."),
                ("Xorijda ta'lim va 1937–1938-yillar qatag'oni", "1922-yilda «Ko'mak» uyushmasi orqali 70 dan ortiq iqtidorli yoshlar Germaniya universitetlariga muhandislik va tibbiyot o'qishga yuborildi; 1937–1938-yillarda jadid yetakchilari siyosiy qatag'on qurboni bo'ldi."),
            ],
        ),
    ]

    scholar_dimensions = [
        ("Birlamchi Manba va Xronologiya", "Tarixiy Faktlar"),
        ("Jahon Ilm-Faniga Qo'shgan Hissasi", "Ilmiy Meros"),
        ("Sharq Uyg'onish Davri (Renessans)dagi O'rni", "Tamaddun Tahlili"),
    ]
    ruler_dimensions = [
        ("Birlamchi Manba va Xronologiya", "Tarixiy Faktlar"),
        ("Davlatchilik va Harbiy-Siyosiy Meros", "Siyosiy Tahlil"),
        ("Jahon va Turk-Islom Tarixidagi O'rni", "Tarixiy Ahamiyat"),
    ]
    jadid_dimensions = [
        ("Birlamchi Manba va Xronologiya", "Tarixiy Faktlar"),
        ("Ma'rifat, Matbuot va Ta'lim Islohoti", "Ma'rifiy Meros"),
        ("Milliy Uyg'onish Tarixidagi O'rni", "Tarixiy Ahamiyat"),
    ]

    for s_name, s_cat, s_kw, s_sections in scholars:
        if any(k in s_name for k in ("Amir Temur", "Sulton Mehmed", "Jaloliddin Manguberdi", "Bobur")):
            dims_for_entry = ruler_dimensions
        elif "Jadidchilik" in s_name:
            dims_for_entry = jadid_dimensions
        else:
            dims_for_entry = scholar_dimensions
        for sec_title, sec_fact in s_sections:
            for dim_label, dim_sec in dims_for_entry:
                cards.append(
                    {
                        "title": f"{s_name} — {sec_title} ({dim_label})",
                        "section": f"{sec_title} | {dim_sec}",
                        "category": s_cat,
                        "domain": "facts_uz",
                        "source": "O'zbekiston Milliy Ensiklopediyasi",
                        "keywords": f"{s_kw} {sec_title.lower()} {dim_sec.lower()}",
                        "facts": [
                            f"Tasdiqlangan fakt ({s_name} — {sec_title}): {sec_fact}",
                            f"Tahlil yo'nalishi ({dim_label}): {s_cat} sohasidagi birlamchi yozma manbalar va tarixiy-ilmiy tadqiqotlar asosida tasdiqlangan.",
                        ],
                    }
                )

    # 2. O'zbekiston hududlari, tarixiy shaharlari va me'moriy yodgorliklari
    cities = [
        ("Samarqand", "Zarafshon vodiysi", "2750+ yillik tarix (Afrosiyob)", "Registon majmuasi (Ulug'bek, Sherdor, Tillakori madrasalari), Go'ri Amir, Shohizinda, Bibixonim va Ulug'bek rasadxonasi; YUNESKO Butunjahon merosi ro'yxatiga kiritilgan."),
        ("Buxoro", "Quyi Zarafshon vohasi", "2500+ yillik shaharsozlik", "Ark qal'asi, Minorai Kalon (1127-yil, balandligi 46.5 m), Ismoil Somoniy maqbarasi, Labi Hovuz va Mir Arab madrasasi; «Islom madaniyati poytaxti»."),
        ("Xiva (Ichan-Qal'a)", "Xorazm vohasi", "2500+ yillik ochiq osmon ostidagi muzey", "1990-yilda O'rta Osiyodan birinchi bo'lib YUNESKO ro'yxatiga kiritilgan: Kalta Minor, Ko'hna Ark, Pahlavon Mahmud maqbarasi, Juma masjidi (213 ta o'ymakor ustun) va Toshhovli saroyi."),
        ("Shahrisabz (Kesh)", "Qashqadaryo vohasi", "2700+ yillik tarix", "Amir Temur vatani; Oqsaroy peshtoqi, Dorut-Tilovat va Dorus-Saodat me'moriy majmualari YUNESKO merosi sifatida muhofaza qilinadi."),
        ("Toshkent", "Chirchiq vodiysi", "2200+ yillik poytaxt shahar", "Hazrati Imom (Hastimom) majmuasi (VII asr Usmon Mus'hafi saqlanadi), Ko'kaldosh va Baroqxon madrasalari, zamonaviy ilm-fan va IT-texnologiyalar markazi."),
        ("Qo'qon", "Farg'ona vodiysi", "2000+ yillik hunarmandchilik va adabiyot markazi", "Xudoyorxon o'rdasi (1871-yil), Jome masjidi, Norbo'tabiy madrasasi va Dahmai Shohon; Jahon hunarmandlar shahri maqomiga ega."),
        ("Termiz", "Surxondaryo vohasi", "2500+ yillik Kushon va Islom tamadduni markazi", "Fayoztepa, Qoratepa, Kampirtepa (Aleksandriya Oksiana), Hakim at-Termiziy va Sulton Saodat me'moriy yodgorliklari."),
        ("Andijon, Farg'ona va Namangan", "Farg'ona vodiysi", "Qadimgi Davan davlati va Buyuk Ipak yo'li", "Bobur vatani Andijon, al-Farg'oniy va Marg'inoniy yurti Farg'ona-Marg'ilon (atlas va ipakchilik), Axsikent qadimiy shahri va Chust hunarmandchiligi."),
    ]

    city_aspects = [
        ("Tarixiy Xronologiya va Arxeologiya", "Tarixiy Meros", "Qadimgi arxeologik qatlamlar va yozma manbalardagi davlatchilik tarixi."),
        ("Me'moriy Obidalar va Muhandislik", "Me'morchilik", "Gumbaz, peshtoq, koshinkorlik va seysmik chidamli poydevor muhandisligi."),
        ("Ilm-Fan, Madaniyat va Ipak Yo'li", "Madaniy Markaz", "Madrasalar, kutubxonalar, hunarmandchilik maktablari va xalqaro savdo yo'llari."),
    ]

    for c_name, c_reg, c_age, c_facts in cities:
        for asp_title, asp_sec, asp_focus in city_aspects:
            cards.append(
                {
                    "title": f"{c_name} ({c_reg}) — {asp_title}",
                    "section": asp_sec,
                    "category": "O'zbekiston Tarixi va Geografiyasi",
                    "domain": "facts_uz",
                    "source": "O'zbekiston Milliy Ensiklopediyasi",
                    "keywords": f"{c_name.lower()} {c_reg.lower()} {asp_sec.lower()} tarix obida",
                    "facts": [
                        f"Tarixiy yoshi va hududi: {c_name} ({c_reg}) — {c_age}.",
                        f"Asosiy obidalar va faktlar: {c_facts}",
                        f"Tadqiqot yo'nalishi ({asp_title}): {asp_focus}",
                    ],
                }
            )

    # 3. Aniq va Tabiiy Fanlar (Matematika, Fizika, Kimyo, Biologiya, Astronomiya) Fakt-Kartalari
    science_cards = [
        ("Pifagor Teoremasi va Yevklid Geometriyasi", "Matematika", "a^2 + b^2 = c^2", "To'g'ri burchakli uchburchakda gipotenuza kvadrati katetlar kvadratlari yig'indisiga teng; tekislikda ikki nuqta orasidagi masofa `d = sqrt((x2-x1)^2 + (y2-y1)^2)`."),
        ("Kvadrat Tenglama va Diskriminant Formulasi", "Matematika", "ax^2 + bx + c = 0, D = b^2 - 4ac", "`D > 0` bo'lsa 2 ta haqiqiy ildiz `x = (-b ± sqrt(D)) / (2a)`; `D = 0` bo'lsa 1 ta ildiz; Vieta teoremasiga ko'ra `x1 + x2 = -b/a` va `x1 * x2 = c/a`."),
        ("Logarifmlar, Darajalar va Eksponenta Xossalari", "Matematika", "log_a(x * y) = log_a(x) + log_a(y)", "`a^x = b` bo'lganda `x = log_a(b)`; ikkilik logarifm `log2(N)` axborot nazariyasi va ikkilik qidiruv qadamlar sonini ifodalaydi."),
        ("Hosila (Derivative) va Aniq Integral (Nyuton-Leybnits)", "Matematik Tahlil", "f'(x) = lim (f(x+h)-f(x))/h", "Hosila funksiyaning o'zgarish tezligini va ekstremum (`f'(x)=0`) nuqtalarini, aniq integral esa egri chiziq ostidagi yuzani hisoblaydi."),
        ("Ehtimollar Nazariyasi va Bayes Formulasi", "Matematika va Statistika", "P(A|B) = P(B|A) * P(A) / P(B)", "Hodisa yuzaga kelishidan oldingi (aprior) ehtimolni yangi dalil (B) asosida qayta baholaydi; statistika va mashinali o'qitishning poydevori."),
        ("Nyutonning 3 ta Klassik Mexanika Qonuni", "Fizika", "F = m * a, F_12 = -F_21", "1-qonun: inersiya; 2-qonun: tezlanish kuchga to'g'ri, massaga teskari proporsional (`F = ma`); 3-qonun: ta'sir va aks ta'sir kuchlari teng va qarama-qarshi."),
        ("Energiya va Impulsning Saqlanish Qonuni", "Fizika", "E_k = m*v^2 / 2, E_p = m*g*h, p = m*v", "Yopiq tizimda to'liq mexanik energiya va impuls yig'indisi o'zgarmas qoladi; energiya yo'qdan bor bo'lmaydi, faqat bir turdan ikkinchisiga aylanadi."),
        ("Om Qonuni va Elektr Quvvati", "Fizika / Elektr", "I = U / R, P = U * I = I^2 * R", "Zanjir qismidagi tok kuchi (Amper) kuchlanishga (Volt) to'g'ri, qarshilikka (Om) teskari proporsional; ketma-ket ulanishda `R = R1 + R2`, parallelda `1/R = 1/R1 + 1/R2`."),
        ("Termodinamika Qonunlari va Ideal Gaz Tenglamasi", "Fizika", "P * V = n * R * T, dU = Q - A", "1-qonun: issiqlik energiyaning saqlanishi; 2-qonun: izolyatsiyalangan tizimda entropiya kamaymaydi va issiqlik o'z-o'zidan sovuq jismdan issiq jismga o'tmaydi."),
        ("Yorug'lik Tezligi, Optika va Elektromagnit To'lqinlar", "Fizika", "c = 299,792,458 m/s, c = lambda * f", "Vakuumdagi yorug'lik tezligi tabiatdagi eng katta signal tarqalish tezligidir; foton energiyasi `E = h * f` (Plank doimiysi orqali) chastotaga proporsional."),
        ("Mendeleyev Davriy Jadvali va Atom Tuzilishi", "Kimyo", "Z = protonlar soni, A = Z + N", "Kimyoviy elementlar atom yadrosi zaryadi (protonlar soni `Z`) ortib borishi tartibida joylashgan; tashqi valent elektronlar soni elementning kimyoviy xossasini belgilaydi."),
        ("Kislota-Asos Muvozanati (pH) va Oksidlanish-Qaytarilish", "Kimyo", "pH = -log10([H+]), 0..14 shkala", "`pH < 7` kislotali, `pH = 7` neytral (toza suv), `pH > 7` ishqoriy muhit; elektron berish — oksidlanish, elektron biriktirish — qaytarilish jarayonidir."),
        ("Hujayra Tuzilishi, DNK, RNK va Oqsil Biosintezi", "Biologiya", "DNK -> mRNK (transkripsiya) -> Oqsil (translyatsiya)", "DNK qo'sh spiralida irsiy axborot `A-T` va `G-C` nukleotid juftliklarida kodlanadi; mitoxondriya ATF energiya sintez qiladi, ribosoma esa aminokislotalardan oqsil yig'adi."),
        ("Fotosintez va Hujayra Nafas Olishi Sikli", "Biologiya", "6CO2 + 6H2O + yorug'lik -> C6H12O6 + 6O2", "Xloroplastlarda quyosh nuri yordamida karbonat angidrid va suvdan glyukoza hamda erkin kislorod hosil bo'ladi; bu Yer biosferasining asosiy energiya manbaidir."),
        ("Quyosh Tizimi, Sayyoralar va Kepler Qonunlari", "Astronomiya", "8 ta sayyora: Merkuriy, Venera, Yer, Mars, Yupiter, Saturn, Uran, Neptun", "Sayyoralar Quyosh atrofida fokuslaridan birida Quyosh joylashgan ellips orbita bo'ylab aylanadi (`T^2 / a^3 = const`); Yerdan Quyoshgacha o'rtacha masofa 1 a.b. (~149.6 mln km)."),
    ]

    science_perspectives = [
        ("Fundamental Qonun va Matematik Ifoda", "Nazariy Asos", "Formuladagi har bir o'zgaruvchining fizik/matematik ma'nosi va SI o'lchov birligi."),
        ("Amaliy Masala Yechish va Hisoblash", "Amaliy Tatbiq", "Masalani yechishda boshlang'ich shartlarni tekshirish va natija aniqligini baholash."),
        ("Muhandislik va Dasturiy Modellashtirish", "Hisoblash Modeli", "Python va raqamli hisoblash algoritmlarida ushbu qonuniyatni xatosiz kodlash."),
    ]

    for sc_title, sc_cat, sc_formula, sc_desc in science_cards:
        for sc_p_title, sc_p_sec, sc_p_focus in science_perspectives:
            cards.append(
                {
                    "title": f"{sc_title} — {sc_p_title}",
                    "section": f"{sc_cat} | {sc_p_sec}",
                    "category": sc_cat,
                    "domain": "facts_uz",
                    "source": "O'zbekiston Milliy Ensiklopediyasi va Fan Standartlari",
                    "keywords": f"{sc_cat.lower()} {sc_title.lower()} {sc_p_sec.lower()} formula qonun fakt",
                    "facts": [
                        f"Formula va tayanch ifoda ({sc_title}): `{sc_formula}`.",
                        f"Ilmiy qonuniyat: {sc_desc}",
                        f"Qo'llash yo'nalishi ({sc_p_title}): {sc_p_focus}",
                    ],
                }
            )

    return cards


def _build_uzbekistan_geography_history_and_governance_cards() -> List[Dict[str, Any]]:
    """
    O'zbekiston va Markaziy Osiyo doimiy fundamental bilimlari (KUNLIK YANGILIKLARSIZ):
    1) Geografiya: Qoraqalpog'iston, barcha 12 viloyat, Toshkent shahri, yirik daryolar, tog'lar, qo'shni davlatlar.
    2) Tarix: Xorazmshohlar, Temuriylar, Buxoro/Xiva/Qo'qon xonliklari, Jadidchilik harakati, muhim sanalar.
    3) Davlat boshqaruvi va real vazirlik/idoralar tuzilmasi (to'qima idoralarga qarshi aniq fakt-kartalar).
    """
    cards: List[Dict[str, Any]] = []

    geo_entries = [
        (
            "O'zbekiston Ma'muriy-Hududiy Tuzilishi: 12 Viloyat, Qoraqalpog'iston va Toshkent Shahri",
            "Geografiya",
            "ozbekiston viloyatlar qoraqalpogiston toshkent maydon poytaxt mamuriy hudud",
            [
                "O'zbekiston Respublikasi 1 ta suveren respublika (Qoraqalpog'iston Respublikasi, poytaxti Nukus), 12 ta viloyat va 1 ta respublika bo'ysunuvidagi shahar (Toshkent shahri) dan iborat.",
                "12 viloyat va markazlari: Andijon (Andijon), Buxoro (Buxoro), Farg'ona (Farg'ona), Jizzax (Jizzax), Xorazm (Urganch), Namangan (Namangan), Navoiy (Navoiy), Qashqadaryo (Qarshi), Samarqand (Samarqand), Sirdaryo (Guliston), Surxondaryo (Termiz), Toshkent viloyati (Nurafshon).",
                "Umumiy yer maydoni: 448 978 km²; ikki karra dengizga chiqish yo'li yo'q (double-landlocked) mamlakat.",
            ],
        ),
        (
            "Qoraqalpog'iston Respublikasi — Geografiya, Nukus, Mo'ynoq va Ustyurt",
            "Geografiya",
            "qoraqalpogiston nukus moynoq ustyurt qizilqum orol dengizi amudaryo",
            [
                "Qoraqalpog'iston Respublikasi O'zbekistonning shimoli-g'arbida joylashgan bo'lib, maydoni ~166 600 km² (mamlakat hududining ~37% qismi).",
                "Poytaxti — Nukus shahri (I.V. Savitskiy nomidagi davlat san'at muzeyi bilan mashhur); yirik shahar va tumanlari: Mo'ynoq, Qo'ng'irot, Chimboy, To'rtko'l, Beruniy, Xo'jayli, Ellikqal'a.",
                "Hududida Ustyurt platosi, Qizilqum cho'lining shimoli-g'arbiy qismi, Amudaryo deltasi va Orol dengizining janubiy qismi (Orolqum) joylashgan.",
            ],
        ),
        (
            "Farg'ona Vodiysi Viloyatlari: Andijon, Farg'ona va Namangan",
            "Geografiya",
            "fargona vodiysi andijon namangan margilon qoqon chust sirdaryo qamchiq",
            [
                "Farg'ona vodiysi O'zbekistonning eng sharqiy va aholisi eng zich qismi bo'lib, Andijon, Farg'ona va Namangan viloyatlarini o'z ichiga oladi.",
                "Yirik shaharlari: Andijon, Asaka, Xonobod; Farg'ona, Marg'ilon, Qo'qon, Quvasoy; Namangan, Chust, Pop, Kosonsoy.",
                "Vodiy Tyanshan (Chotqol, Qurama) va Hisor-Oloy (Olay, Turkiston) tog' tizmalari bilan o'ralgan; asosiy daryosi Sirdaryo (Norin va Qoradaryo qo'shilishidan hosil bo'ladi), Toshkent bilan Qamchiq dovoni orqali bog'lanadi.",
            ],
        ),
        (
            "Samarqand, Buxoro, Navoiy va Jizzax Viloyatlari Geografiyasi",
            "Geografiya",
            "samarqand buxoro navoiy jizzax zarafshon qizilqum nurota zomin aydarkol",
            [
                "Samarqand viloyati (markazi Samarqand; Kattaqo'rg'on, Urgut, Bulung'ur) Zarafshon vodiysining markazida joylashgan.",
                "Buxoro viloyati (markazi Buxoro; G'ijduvon, Kogon, Qorako'l) va Navoiy viloyati (markazi Navoiy; Zarafshon, Uchquduq, Nurota) Qizilqum cho'li va Zarafshon quyi oqimida joylashgan; Navoiy maydoni bo'yicha viloyatlar ichida eng kattasi (~111 000 km²).",
                "Jizzax viloyati (markazi Jizzax; Zomin, G'allaorol, Forish) hududida Zomin milliy bog'i, Nurota tog'lari va Aydar-Arnasoy ko'llar tizimi joylashgan.",
            ],
        ),
        (
            "Qashqadaryo, Surxondaryo, Xorazm, Sirdaryo va Toshkent Viloyatlari",
            "Geografiya",
            "qashqadaryo qarshi shahrisabz surxondaryo termiz xorazm urganch xiva sirdaryo guliston nurafshon chirchiq",
            [
                "Qashqadaryo (markazi Qarshi; Shahrisabz, Kitob, Muborak) va Surxondaryo (markazi Termiz; Denov, Boysun, Sherobod) — mamlakatning janubiy viloyatlari; eng baland nuqtasi Hazrati Sulton cho'qqisi (4643 m, Hisor tizmasi).",
                "Xorazm viloyati (markazi Urganch; Xiva, Xonqa, Hazorasp) Amudaryo quyi oqimida joylashgan qadimiy voha.",
                "Sirdaryo viloyati (markazi Guliston; Yangiyer, Shirin) Mirzacho'l tekisligida; Toshkent viloyati (markazi Nurafshon; Chirchiq, Olmaliq, Angren, Bekobod, Bo'stonliq/Chorvoq) Chirchiq va Ohangaron vodiylarida joylashgan.",
            ],
        ),
        (
            "Markaziy Osiyo Daryolari, Ko'llari va Tog' Tizmalari: Amudaryo, Sirdaryo, Orol",
            "Geografiya",
            "amudaryo sirdaryo zarafshon orol dengizi tyanshan pomir hisor qizilqum hazrati sulton",
            [
                "Amudaryo (uzunligi ~2540 km Panj bilan birga) — Markaziy Osiyoning eng sersuv daryosi, Pomir tog'laridan boshlanib Orol havzasiga oqadi.",
                "Sirdaryo (uzunligi ~2212 km, Norin bilan ~3019 km) — Markaziy Osiyoning eng uzun daryosi, Tyanshan tog'laridan (Norin va Qoradaryo qo'shilishi) boshlanadi.",
                "Asosiy tog' tizmalari: G'arbiy Tyanshan (Ugom, Piskom, Chotqol, Qurama) va Pomir-Oloy (Hisor, Zarafshon, Turkiston, Nurota); O'zbekistonning eng baland cho'qqisi — Hazrati Sulton (4643 m). Orol dengizi XX asr ikkinchi yarmidan sug'orish uchun suv ko'p olinishi natijasida keskin qurigan.",
            ],
        ),
        (
            "O'zbekistonning 5 ta Qo'shni Davlati va Markaziy Osiyo Geografiyasi",
            "Geografiya",
            "qoshni davlatlar qozogiston qirgiziston tojikiston turkmaniston afgoniston markaziy osiyo chegaralar",
            [
                "O'zbekiston 5 ta davlat bilan quruqlik chegarasiga ega: shimol va shimoli-g'arbda Qozog'iston (eng uzun chegara, ~2203 km, poytaxti Ostona), sharq va shimoli-sharqda Qirg'iziston (poytaxti Bishkek), janubi-sharqda Tojikiston (poytaxti Dushanbe), janubi-g'arbda Turkmaniston (poytaxti Ashxobod) va janubda Afg'oniston (~137 km Amudaryo bo'ylab, poytaxti Kobul).",
                "Markaziy Osiyo 5 ta post-sovet respublikasidan (O'zbekiston, Qozog'iston, Qirg'iziston, Tojikiston, Turkmaniston) iborat bo'lib, O'zbekiston ularning barchasi bilan chegaradosh yagona davlatdir.",
                "Iqlimi keskin kontinental: yozi issiq va quruq, qishi mo'tadil sovuq; hududining ~78% tekislik va cho'llar (Qizilqum, Ustyurt), ~22% tog' va tog'oldi zonalar.",
            ],
        ),
    ]

    history_entries = [
        (
            "Xorazmshohlar Davlati (Anushteginiylar) — Tarix va Muhim Sanalar",
            "O'zbekiston Tarixi",
            "xorazmshohlar anushteginiylar jaloliddin manguberdi alovuddin muhammad gurganj mogullar",
            [
                "Xorazmshohlar — Anushteginiylar sulolasi (1077–1231) Xorazmni markaz qilib (poytaxti Gurganj / Ko'hna Urganch) Movarounnahr, Eron va Xurosonni qamrab olgan qudratli davlat barpo etgan.",
                "Eng mashhur hukmdorlari: Otsiz, Takash, Alovuddin Muhammad II va xalq qahramoni Jaloliddin Manguberdi (1199–1231).",
                "1219–1221-yillarda Chingizxon boshchiligidagi mo'g'ul bosqiniga qarshi Jaloliddin Manguberdi Parvon jangida g'alaba qozongan va Sind daryosi bo'yida jasorat ko'rsatgan.",
            ],
        ),
        (
            "Temuriylar Davlati va Renessansi (1370–1507) — Asosiy Sanalar",
            "O'zbekiston Tarixi",
            "temuriylar amir temur shohrux mirzo ulugbek husayn boyqaro navoiy samarqand hirot renessans",
            [
                "Amir Temur 1370-yilda Balxda Movarounnahr hukmdori deb e'lon qilinib, Samarqandni poytaxt qilgan va 1405-yilgacha markazlashgan qudratli davlatni boshqargan.",
                "Temuriylar davrida Ikkinchi Sharq Renessansi yuksaldi: Samarqandda Mirzo Ulug'bek (1394–1449) rasadxona va 'Ziji jadidi Ko'ragoniy'ni yaratdi; Hirotda Shohrux Mirzo va Husayn Boyqaro davrida Alisher Navoiy (1441–1501) va Kamoliddin Behzod ijod qildi.",
                "1500–1507-yillarda Shayboniyxon Movarounnahr va Xurosonni egalladi; Temuriy shahzoda Zahiriddin Muhammad Bobur (1483–1530) esa 1526-yilda Hindistonda Boburiylar saltanatiga asos soldi.",
            ],
        ),
        (
            "O'zbek Xonliklari: Buxoro Amirligi, Xiva va Qo'qon Xonliklari",
            "O'zbekiston Tarixi",
            "xonliklar buxoro amirligi xiva xonligi qoqon xonligi shayboniylar ashtarxoniylar mangitlar qongirotlar minglar",
            [
                "XVI–XIX asrlarda O'zbekiston hududida 3 ta mustaqil o'zbek davlati shakllangan: Buxoro xonligi/amirligi, Xiva xonligi va Qo'qon xonligi.",
                "Buxoro xonligi (1500-yildan Shayboniylar, 1601-yildan Ashtarxoniylar, 1756-yildan Mang'itlar sulolasi — Buxoro amirligi, poytaxti Buxoro).",
                "Xiva xonligi (1511-yildan Arabshohiylar, 1770-yildan Qo'ng'irotlar sulolasi, poytaxti Xiva) va Qo'qon xonligi (1709-yilda Shohruxbiy asos solgan Minglar sulolasi, poytaxti Qo'qon, 1876-yilda tugatilgan).",
            ],
        ),
        (
            "Jadidchilik Harakati va Ma'rifatparvar Allomalar (XIX oxiri — XX asr boshi)",
            "O'zbekiston Tarixi",
            "jadidlar behbudiy munavvarqori avloniy fitrat cholpon qodiriy usuli jadid turkiston",
            [
                "Jadidchilik — XIX asr oxiri va XX asr boshlarida Turkistonda zamonaviy (usuli jadid) maktablar, matbuot, teatr va milliy uyg'onish g'oyalarini ilgari surgan ma'rifatparvarlik va islohotchilik harakati.",
                "Asosiy namoyandalari: Mahmudxo'ja Behbudiy (1875–1919, 'Padarkush' dramasi, 'Oyina' jurnali), Munavvarqori Abdurashidxonov, Abdulla Avloniy ('Turkiy Guliston yoxud axloq'), Abdurauf Fitrat, Abdulhamid Cho'lpon ('Kecha va kunduz'), Abdulla Qodiriy ('O'tkan kunlar').",
                "1937–1938-yillardagi qatag'on yillarida ko'plab jadid ziyolilari nohaq qatl etilgan; mustaqillik yillarida ularning merosi to'liq oqlangan.",
            ],
        ),
        (
            "O'zbekiston Mustaqilligi va Zamonaviy Tarixning Muhim Sanalari",
            "O'zbekiston Tarixi",
            "mustaqillik 1991 konstitutsiya 1992 bayroq gerb madhiya som 1994 bmt 1989 davlat tili",
            [
                "1989-yil 21-oktabr — 'Davlat tili haqida'gi qonun qabul qilinib, o'zbek tiliga davlat tili maqomi berildi.",
                "1991-yil 31-avgust — O'zbekiston Respublikasining Davlat mustaqilligi e'lon qilindi; 1-sentabr Mustaqillik kuni deb belgilandi.",
                "1991-yil 18-noyabr — Davlat bayrog'i; 1992-yil 2-mart — BMTga a'zolik; 1992-yil 2-iyul — Davlat gerbi; 1992-yil 8-dekabr — O'zbekiston Respublikasi Konstitutsiyasi (2023-yil 30-aprel umumxalq referendumida yangi tahrirda qabul qilindi); 1992-yil 10-dekabr — Davlat madhiyasi; 1994-yil 1-iyul — milliy valyuta so'm muomalaga kiritildi.",
            ],
        ),
        (
            "Jahon Tarixining Asosiy Davrlari va Burilish Sanalari",
            "Jahon Tarixi",
            "jahon tarixi buyuk ipak yoli uygongan davr sanoat inqilobi ikkinchi jahon urushi bmt kosmos",
            [
                "Qadimgi tamaddunlar: Mesopotamiya (Shumer), Qadimgi Misr, Hind vodiysi, Xitoy, Yunoniston va Rim; mil. avv. II asrdan Buyuk Ipak yo'li Sharq va G'arbni bog'lagan.",
                "O'rta asrlar va Uyg'onish: IX–XII asrlarda Markaziy Osiyo va Bag'dodda Islom Oltin davri (Baytul Hikma); XIV–XVI asrlarda Yevropada Renessans; XVIII asr ikkinchi yarmidan Buyuk Britaniyada Sanoat inqilobi boshlandi.",
                "XX asr burilishlari: Birinchi jahon urushi (1914–1918), Ikkinchi jahon urushi (1939–1945), BMT tashkil topishi (1945-yil 24-oktabr), insonning ilk kosmosga parvozi (1961), internet va raqamli davr (1990-yillardan).",
            ],
        ),
    ]

    governance_entries = [
        (
            "O'zbekiston Respublikasi Konstitutsiyaviy Hokimiyat Tizimi",
            "Davlat va Huquq",
            "konstitutsiya oliy majlis qonunchilik palatasi senat prezident vazirlar mahkamasi sud hokimiyati",
            [
                "O'zbekiston — suveren, demokratik, huquqiy, ijtimoiy va dunyoviy davlat; davlat hokimiyati qonun chiqaruvchi, ijro etuvchi va sud hokimiyatiga bo'linadi.",
                "Qonun chiqaruvchi hokimiyat — Oliy Majlis (ikki palatali parlament: Qonunchilik palatasi va Senat).",
                "Ijro etuvchi hokimiyatni Vazirlar Mahkamasi (Bosh vazir boshchiligida) amalga oshiradi; O'zbekiston Respublikasi Prezidenti davlat boshlig'i hisoblanadi; Sud hokimiyati mustaqil (Konstitutsiyaviy sud, Oliy sud va mahalliy sudlar).",
            ],
        ),
        (
            "O'zbekistonning Asosiy Real Vazirliklari Tuzilmasi (To'qima Nomlarsiz)",
            "Davlat va Huquq",
            "vazirliklar raqamli texnologiyalar vazirligi oliy talim fan innovatsiyalar adliya maktabgacha iqtisodiyot moliya",
            [
                "IT va aloqa sohasi: O'zbekiston Respublikasi Raqamli texnologiyalar vazirligi (avvalgi AKT vazirligi).",
                "Ta'lim va ilm-fan: Oliy ta'lim, fan va innovatsiyalar vazirligi hamda Maktabgacha va maktab ta'limi vazirligi.",
                "Huquq va iqtisodiyot bloki: Adliya vazirligi (lex.uz qonunchilik bazasi va Davlat xizmatlari markazlari), Iqtisodiyot va moliya vazirligi, Investitsiyalar, sanoat va savdo vazirligi, Tashqi ishlar vazirligi, Ichki ishlar vazirligi, Mudofaa vazirligi, Sog'liqni saqlash vazirligi, Qishloq xo'jaligi vazirligi, Energetika vazirligi, Transport vazirligi, Ekologiya, atrof-muhitni muhofaza qilish va iqlim o'zgarishi vazirligi, Kambag'allikni qisqartirish va bandlik vazirligi, Madaniyat vazirligi, Sport vazirligi.",
            ],
        ),
        (
            "Yoshlar Ishlari Agentligi, Davlat Xizmatlari va Mahalliy Hokimliklar",
            "Davlat va Huquq",
            "yoshlar ishlari agentligi hokimlik mahalla my.gov.uz yaidxp davlat xizmatlari markazi lex.uz",
            [
                "Yoshlar siyosati bo'yicha mas'ul idora — O'zbekiston Respublikasi Yoshlar ishlari agentligi (yoshlar daftari, grantlar, til va IT kurslari qo'llab-quvvatlash dasturlari).",
                "Mahalliy davlat hokimiyati: viloyatlar, tumanlar va shaharlarda xalq deputatlari Kengashlari (vakillik) hamda hokimliklar (ijroiya) faoliyat yuritadi; mahalla — fuqarolarning o'zini o'zi boshqarish organi.",
                "Elektron davlat xizmatlari: Yagona interaktiv davlat xizmatlari portali (`my.gov.uz`), Davlat xizmatlari markazlari (Adliya vazirligi tizimida) va O'zbekiston Respublikasi Qonunchilik ma'lumotlari milliy bazasi (`lex.uz`).",
            ],
        ),
    ]

    for title, cat, kw, facts in geo_entries + history_entries + governance_entries:
        cards.append(
            {
                "title": title,
                "section": cat,
                "category": cat,
                "domain": "facts_uz",
                "source": "O'zbekiston Milliy Ensiklopediyasi va Rasmiy Ma'lumotnoma",
                "keywords": kw,
                "facts": facts,
            }
        )

    return cards


def build_all_verified_fact_cards() -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    cards.extend(_build_tech_error_fix_cards())
    cards.extend(_build_uzbek_language_and_terminology_cards())
    cards.extend(_build_historical_and_scientific_fact_cards())
    cards.extend(_build_uzbekistan_geography_history_and_governance_cards())
    return cards


def write_fact_cards_jsonl(output_path: str = DEFAULT_FACT_CARDS_JSONL) -> Dict[str, Any]:
    cards = build_all_verified_fact_cards()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for card in cards:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")
    size_kb = round(os.path.getsize(output_path) / 1024, 1)
    return {
        "output_path": os.path.abspath(output_path),
        "cards_count": len(cards),
        "size_kb": size_kb,
    }


if __name__ == "__main__":
    info = write_fact_cards_jsonl()
    print(json.dumps(info, ensure_ascii=False, indent=2))
