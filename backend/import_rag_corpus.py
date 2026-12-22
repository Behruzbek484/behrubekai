"""
100 MB+ Toza O'zbekcha Korpus uchun Oqimli (Streaming) SQLite FTS5 Import Skripti.

Xususiyatlari:
- Faylni hech qachon to'liq RAM ga yuklamaydi (qatorama-qator .jsonl/.ndjson/.csv/.tsv/.txt
  va 64 KB blokli .json massiv dekoderi).
- Disk barqarorligi uchun PRAGMA journal_mode=WAL, synchronous=NORMAL, temp_store=FILE.
- Shovqin (cookie, menyu, HTML, URL spam, juda qisqa matnlar) va dublikat filtrlari.
- Stage-4 Smart Chunking (600-900 belgi, gap/xatboshi chegarasi, ~100 belgi overlap,
  [Sarlavha | Bo'lim] kontekst yorlig'i) + uzbek_stem_token (`stemmed_text` FTS5 ustuni).
- Har 500-1000 ta yozuvda batch `executemany` va `commit()`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from offline_rag_db import (
    RAG_DB_PATH,
    clean_rag_text,
    compute_rag_fingerprint,
    extract_parent_article_key,
    format_structured_fact_card,
    init_offline_rag_db,
    is_noisy_rag_text,
    smart_chunk_rag_text,
)
from uzbek_nlp import build_stemmed_text, normalize_uzbek_text

csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))

_FACT_CARD_STRUCT_KEYS = (
    "error",
    "xato",
    "cause",
    "sabab",
    "fix",
    "yechim",
    "wrong_form",
    "noto'g'ri",
    "correct_form",
    "to'g'ri",
    "rule",
    "qoida",
    "facts",
    "bullets",
)


def _normalize_record_dict(
    raw: Dict[str, Any],
    *,
    default_domain: str,
    default_source: str,
    default_category: str,
    fallback_idx: int,
) -> Optional[Dict[str, str]]:
    if not isinstance(raw, dict):
        return None
    has_struct_fields = any(bool(raw.get(k)) for k in _FACT_CARD_STRUCT_KEYS)
    if has_struct_fields:
        text = format_structured_fact_card(raw)
    else:
        text = (
            raw.get("text")
            or raw.get("content")
            or raw.get("body")
            or raw.get("article")
            or ""
        )
        if not isinstance(text, str):
            text = str(text)
    title = str(
        raw.get("title")
        or raw.get("sarlavha")
        or raw.get("subject")
        or raw.get("name")
        or f"Maqola #{fallback_idx}"
    ).strip()
    section = str(raw.get("section") or raw.get("bolim") or raw.get("subsection") or "").strip()
    category = str(raw.get("category") or raw.get("kategoriya") or default_category).strip() or default_category
    domain = str(raw.get("domain") or default_domain).strip() or default_domain
    source = str(raw.get("source") or raw.get("manba") or default_source).strip() or default_source
    keywords = str(raw.get("keywords") or raw.get("tags") or "").strip()
    code_sample = str(raw.get("code_sample") or raw.get("syntax") or "").strip()
    code_lang = str(raw.get("code_lang") or ("python" if code_sample else "text")).strip() or "text"
    return {
        "title": title[:220],
        "section": section[:140],
        "category": category[:100],
        "domain": domain[:60],
        "source": source[:140],
        "keywords": keywords[:300],
        "text": text,
        "code_sample": code_sample[:1200],
        "code_lang": code_lang[:32],
        "is_fact_card": "1" if has_struct_fields else "",
    }


def _iter_json_array_stream(file_path: str, chunk_bytes: int = 65536) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    buf = ""
    in_array = False
    eof = False
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            if not eof and len(buf) < chunk_bytes:
                more = f.read(chunk_bytes)
                if not more:
                    eof = True
                else:
                    buf += more

            buf = buf.lstrip()
            if not buf:
                if eof:
                    break
                continue

            if not in_array:
                if buf.startswith("["):
                    buf = buf[1:]
                    in_array = True
                    continue
                if buf.startswith("{"):
                    # Single JSON object or NDJSON fallback
                    try:
                        obj, idx = decoder.raw_decode(buf)
                        if isinstance(obj, dict):
                            yield obj
                        buf = buf[idx:]
                        continue
                    except json.JSONDecodeError:
                        if eof:
                            break
                        more = f.read(chunk_bytes)
                        if not more:
                            break
                        buf += more
                        continue
                break

            if buf.startswith(","):
                buf = buf[1:]
                continue
            if buf.startswith("]"):
                break

            try:
                obj, idx = decoder.raw_decode(buf)
                if isinstance(obj, dict):
                    yield obj
                buf = buf[idx:]
            except json.JSONDecodeError:
                if eof:
                    break
                more = f.read(chunk_bytes)
                if not more:
                    break
                buf += more


def _iter_txt_blocks_stream(file_path: str) -> Iterator[Dict[str, Any]]:
    title = os.path.splitext(os.path.basename(file_path))[0].replace("_", " ").strip() or "Hujjat"
    buf_lines: List[str] = []
    cur_title = title
    cur_section = ""

    def _flush() -> Optional[Dict[str, Any]]:
        body = "\n".join(buf_lines).strip()
        buf_lines.clear()
        if not body:
            return None
        return {"title": cur_title, "section": cur_section, "text": body}

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if stripped == "---" or stripped.startswith("=== ["):
                rec = _flush()
                if rec:
                    yield rec
                if stripped.startswith("=== ["):
                    m_title = re.search(r"\[MAVZU:\s*([^\]]+)\]", stripped)
                    if m_title:
                        cur_title = m_title.group(1).strip()
                continue
            if stripped.startswith("# "):
                if buf_lines:
                    rec = _flush()
                    if rec:
                        yield rec
                cur_title = stripped[2:].strip() or title
                cur_section = ""
                continue
            if stripped.startswith("## "):
                if sum(len(x) for x in buf_lines) > 800:
                    rec = _flush()
                    if rec:
                        yield rec
                cur_section = stripped[3:].strip()
                continue
            buf_lines.append(line.rstrip("\n"))
            if sum(len(x) + 1 for x in buf_lines) >= 12000 and stripped == "":
                rec = _flush()
                if rec:
                    yield rec
    rec = _flush()
    if rec:
        yield rec


def iter_corpus_records(
    input_path: str,
    *,
    default_domain: str = "facts_uz",
    default_source: str = "O'zbekcha Korpus",
    default_category: str = "Umumiy Bilimlar",
) -> Iterator[Dict[str, str]]:
    """
    Berilgan fayl yoki papkadagi yozuvlarni RAM ga to'liq yuklamasdan oqim (stream) tarzda o'qiydi.
    """
    if os.path.isdir(input_path):
        for root, _dirs, files in sorted(os.walk(input_path)):
            for fname in sorted(files):
                if fname.lower().endswith((".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt", ".md")):
                    yield from iter_corpus_records(
                        os.path.join(root, fname),
                        default_domain=default_domain,
                        default_source=default_source,
                        default_category=default_category,
                    )
        return

    ext = os.path.splitext(input_path)[1].lower()
    idx = 0

    if ext in (".jsonl", ".ndjson"):
        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    raw = json.loads(s)
                except Exception:
                    continue
                idx += 1
                norm = _normalize_record_dict(
                    raw,
                    default_domain=default_domain,
                    default_source=default_source,
                    default_category=default_category,
                    fallback_idx=idx,
                )
                if norm:
                    yield norm
    elif ext == ".json":
        for raw in _iter_json_array_stream(input_path):
            idx += 1
            norm = _normalize_record_dict(
                raw,
                default_domain=default_domain,
                default_source=default_source,
                default_category=default_category,
                fallback_idx=idx,
            )
            if norm:
                yield norm
    elif ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        with open(input_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            for raw in reader:
                idx += 1
                norm = _normalize_record_dict(
                    raw,
                    default_domain=default_domain,
                    default_source=default_source,
                    default_category=default_category,
                    fallback_idx=idx,
                )
                if norm:
                    yield norm
    else:
        for raw in _iter_txt_blocks_stream(input_path):
            idx += 1
            norm = _normalize_record_dict(
                raw,
                default_domain=default_domain,
                default_source=default_source,
                default_category=default_category,
                fallback_idx=idx,
            )
            if norm:
                yield norm


def import_rag_corpus(
    *,
    input_path: str,
    db_path: str = RAG_DB_PATH,
    min_chars: int = 120,
    chunk_size: int = 800,
    overlap: int = 100,
    batch_size: int = 500,
    default_domain: str = "facts_uz",
    default_source: str = "O'zbekcha Korpus",
    default_category: str = "Umumiy Bilimlar",
    seed_curated: bool = True,
) -> Dict[str, Any]:
    """
    100 MB+ o'zbekcha korpusni xotirani to'ldirmasdan SQLite FTS5 bazasiga batch bilan import qiladi.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Kirish fayli topilmadi: {input_path}")

    t0 = time.perf_counter()
    abs_db = os.path.abspath(db_path)
    init_offline_rag_db(db_path_override=abs_db, seed_curated=seed_curated)

    safe_chunk_max = max(600, min(900, int(chunk_size or 800))) if 500 <= int(chunk_size or 800) <= 1200 else max(400, int(chunk_size or 800))
    safe_chunk_min = max(400, min(600, safe_chunk_max - 180))
    safe_overlap = max(0, min(200, int(overlap or 100)))
    safe_batch = max(100, min(2000, int(batch_size or 500)))
    safe_min_chars = max(20, int(min_chars or 120))

    conn = sqlite3.connect(abs_db, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000;")
    try:
        if str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=FILE;")
    conn.execute("PRAGMA mmap_size=0;")
    conn.execute("PRAGMA cache_size=-16000;")

    stats: Dict[str, Any] = {
        "input_path": os.path.abspath(input_path),
        "db_path": abs_db,
        "articles_read": 0,
        "articles_accepted": 0,
        "articles_updated": 0,
        "skipped_noise": 0,
        "skipped_duplicate": 0,
        "chunks_inserted": 0,
        "chunks_replaced": 0,
        "batches_committed": 0,
        "noise_reasons": {},
    }

    try:
        cur = conn.cursor()
        seen_hashes: set[bytes] = set()
        existing_articles: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for row in cur.execute(
            "SELECT id, parent_key, domain, section, content_hash FROM rag_documents ORDER BY id ASC"
        ):
            r_id = int(row[0])
            p_key = str(row[1] or "").strip()
            r_dom = str(row[2] or "").strip()
            r_sec = str(row[3] or "").strip()
            h = str(row[4] or "").strip()
            if h:
                try:
                    seen_hashes.add(bytes.fromhex(h))
                except ValueError:
                    pass
            if p_key:
                art_k = (p_key, r_dom, r_sec)
                entry = existing_articles.get(art_k)
                if entry is None:
                    existing_articles[art_k] = {"ids": [r_id], "hashes": [h]}
                else:
                    entry["ids"].append(r_id)
                    entry["hashes"].append(h)

        next_id_row = cur.execute("SELECT COALESCE(MAX(id), 0) FROM rag_documents").fetchone()
        next_id = int(next_id_row[0] or 0) + 1
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")

        doc_batch: List[Tuple[Any, ...]] = []
        fts_batch: List[Tuple[Any, ...]] = []
        delete_ids_batch: List[int] = []

        def _flush_batch() -> None:
            if not doc_batch and not delete_ids_batch:
                return
            conn.execute("BEGIN IMMEDIATE;")
            if delete_ids_batch:
                # SQLite parametr chegarasidan oshmaslik uchun 400 tadan o'chiramiz
                for off in range(0, len(delete_ids_batch), 400):
                    slice_ids = delete_ids_batch[off : off + 400]
                    ph = ",".join("?" for _ in slice_ids)
                    cur.execute(f"DELETE FROM rag_fts WHERE rowid IN ({ph})", tuple(slice_ids))
                    cur.execute(f"DELETE FROM rag_documents WHERE id IN ({ph})", tuple(slice_ids))
                stats["chunks_replaced"] += len(delete_ids_batch)
                delete_ids_batch.clear()
            if doc_batch:
                cur.executemany(
                    """
                    INSERT INTO rag_documents
                    (id, doc_key, domain, category, source, version, title, keywords, content, code_sample, code_lang, verified, created_at, parent_key, section, stemmed_text, content_hash)
                    VALUES (?, ?, ?, ?, ?, 'corpus-1.0', ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                    """,
                    doc_batch,
                )
                cur.executemany(
                    """
                    INSERT INTO rag_fts(rowid, title, category, domain, source, keywords, content, code_sample, stemmed_text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    fts_batch,
                )
                stats["chunks_inserted"] += len(doc_batch)
                doc_batch.clear()
                fts_batch.clear()
            conn.commit()
            stats["batches_committed"] += 1

        for rec in iter_corpus_records(
            input_path,
            default_domain=default_domain,
            default_source=default_source,
            default_category=default_category,
        ):
            stats["articles_read"] += 1
            cleaned_body = clean_rag_text(rec["text"])
            noisy, reason = is_noisy_rag_text(cleaned_body, min_chars=safe_min_chars)
            if noisy:
                stats["skipped_noise"] += 1
                nr = stats["noise_reasons"]
                nr[reason] = nr.get(reason, 0) + 1
                continue

            title = rec["title"] or "Maqola"
            section = rec["section"]
            category = rec["category"]
            domain = rec["domain"]
            source = rec["source"]
            keywords = rec["keywords"]
            code_sample = rec.get("code_sample", "")
            code_lang = rec.get("code_lang", "text") or "text"
            is_fact_card = bool(rec.get("is_fact_card"))

            chunks = smart_chunk_rag_text(
                cleaned_body,
                title=title,
                section=section,
                short_threshold=1500,
                target_min=safe_chunk_min,
                target_max=safe_chunk_max,
                min_last_chunk=200,
                overlap_chars=safe_overlap,
            )
            if not chunks:
                stats["skipped_noise"] += 1
                continue

            article_fp_hex = compute_rag_fingerprint(cleaned_body)
            article_fp = bytes.fromhex(article_fp_hex)
            chunk_fp_hexes = [compute_rag_fingerprint(ch) for ch in chunks]
            slug = re.sub(r"[^a-z0-9]+", "-", normalize_uzbek_text(title).lower()).strip("-")[:28] or "art"
            art_short_hash = article_fp_hex[:12]
            # Deterministik parent_key: bir xil sarlavhali maqola qayta import qilinsa upsert ishlaydi
            parent_key = extract_parent_article_key(title=title)
            art_lookup_key = (parent_key, domain, section)
            existing_entry = existing_articles.get(art_lookup_key)

            if existing_entry is not None:
                old_hashes = existing_entry["hashes"]
                if old_hashes == chunk_fp_hexes:
                    stats["skipped_duplicate"] += 1
                    continue
                # Mavjud maqola yangilangan — eski bo'laklarni o'chirish navbatiga qo'shamiz (upsert)
                delete_ids_batch.extend(existing_entry["ids"])
                for old_h in old_hashes:
                    if old_h:
                        try:
                            seen_hashes.discard(bytes.fromhex(old_h))
                        except ValueError:
                            pass
                stats["articles_updated"] += 1
            else:
                # Near-dublikat boshi (dastlabki 220 normallashtirilgan belgi — faqat erkin maqolalar uchun)
                prefix_norm = re.sub(r"[^a-z0-9']+", " ", normalize_uzbek_text(cleaned_body[:260]).lower()).strip()[:220]
                prefix_fp = hashlib.blake2b(prefix_norm.encode("utf-8"), digest_size=16).digest()
                all_chunks_already_seen = all(bytes.fromhex(ch_h) in seen_hashes for ch_h in chunk_fp_hexes)
                if (
                    article_fp in seen_hashes
                    or all_chunks_already_seen
                    or (not is_fact_card and len(prefix_norm) >= 120 and prefix_fp in seen_hashes)
                ):
                    stats["skipped_duplicate"] += 1
                    continue
                if not is_fact_card and len(prefix_norm) >= 120:
                    seen_hashes.add(prefix_fp)

            seen_hashes.add(article_fp)

            article_had_chunk = False
            new_article_ids: List[int] = []
            new_article_hashes: List[str] = []
            for idx, (chunk_text, chunk_fp_hex) in enumerate(zip(chunks, chunk_fp_hexes)):
                chunk_fp = bytes.fromhex(chunk_fp_hex)
                if chunk_fp in seen_hashes and len(chunks) > 1 and existing_entry is None:
                    continue
                seen_hashes.add(chunk_fp)

                sub_title = f"{title} (Qism {idx + 1}/{len(chunks)})" if len(chunks) > 1 else title
                doc_key = f"CORPUS-{slug}-{art_short_hash}-{idx + 1}"
                chunk_code = code_sample if idx == 0 else ""
                stemmed_val = build_stemmed_text(f"{title} {section} {category} {keywords} {chunk_text} {chunk_code}")

                row_id = next_id
                next_id += 1
                new_article_ids.append(row_id)
                new_article_hashes.append(chunk_fp_hex)
                doc_batch.append(
                    (
                        row_id,
                        doc_key,
                        domain,
                        category,
                        source,
                        sub_title,
                        keywords,
                        chunk_text,
                        chunk_code,
                        code_lang,
                        now,
                        parent_key,
                        section,
                        stemmed_val,
                        chunk_fp_hex,
                    )
                )
                fts_batch.append(
                    (
                        row_id,
                        sub_title,
                        category,
                        domain,
                        source,
                        keywords,
                        chunk_text,
                        chunk_code,
                        stemmed_val,
                    )
                )
                article_had_chunk = True

                if len(doc_batch) >= safe_batch:
                    _flush_batch()

            if article_had_chunk:
                existing_articles[art_lookup_key] = {
                    "ids": new_article_ids,
                    "hashes": new_article_hashes,
                }
                stats["articles_accepted"] += 1
            else:
                stats["skipped_duplicate"] += 1

        _flush_batch()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        stats["db_size_bytes"] = os.path.getsize(abs_db) if os.path.exists(abs_db) else 0
        stats["db_size_mb"] = round(stats["db_size_bytes"] / (1024 * 1024), 2)
        stats["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return stats
    finally:
        conn.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="100 MB+ O'zbekcha korpusni SQLite FTS5 bazasiga oqimli import qilish vositasi."
    )
    parser.add_argument("--input", required=True, help="Kirish fayli (.jsonl/.ndjson/.json/.csv/.tsv/.txt) yoki papka yo'li")
    parser.add_argument("--db", default=RAG_DB_PATH, help="Chiqish SQLite FTS5 bazasi yo'li (standart: offline_rag.db)")
    parser.add_argument("--min-chars", type=int, default=120, help="Eng kam toza matn uzunligi (belgi)")
    parser.add_argument("--chunk-size", type=int, default=800, help="Bo'lak maksimal uzunligi (600-900 oralig'ida)")
    parser.add_argument("--overlap", type=int, default=100, help="Qo'shni bo'laklar orasidagi takroriy belgi soni")
    parser.add_argument("--batch-size", type=int, default=500, help="Bir commitdagi batch hajmi (500-1000)")
    parser.add_argument("--domain", default="facts_uz", help="Standart domen (masalan: facts_uz, uzbek_lang, tech_official)")
    parser.add_argument("--source", default="O'zbekcha Korpus", help="Standart manba nomi")
    parser.add_argument("--category", default="Umumiy Bilimlar", help="Standart kategoriya nomi")
    parser.add_argument("--skip-curated", action="store_true", help="Boshlang'ich tayanch maqolalarni qo'shmaslik")
    args = parser.parse_args(argv)

    res = import_rag_corpus(
        input_path=args.input,
        db_path=args.db,
        min_chars=args.min_chars,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        default_domain=args.domain,
        default_source=args.source,
        default_category=args.category,
        seed_curated=not args.skip_curated,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
