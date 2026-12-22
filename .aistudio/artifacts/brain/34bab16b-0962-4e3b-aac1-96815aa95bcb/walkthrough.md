# Security Summary

During this backend hardening pass, we audited request handling, file and archive ingestion, runtime configuration paths, SQL validation, external search filtering, and newly added offline image-to-text (OCR) and IDE workspace APIs. All verified high- and medium-risk weaknesses were resolved and backed by automated regression checks:

- **Runtime File Path Confinement (`POST /api/settings`):** Model and offline knowledge database paths are now restricted to the project directory and system temp workspace, blocking relative `..` path traversal, escaping symlinks, and attempts to mount internal app databases (`data.db`, `session_web_cache.db`) as knowledge sources.
- **Direct Backend Origin Guard & Security Headers:** The FastAPI backend now independently enforces same-origin / loopback `Origin` checks on mutating `/api/*` requests (blocking sandboxed `Origin: null` and untrusted third-party sites with HTTP 403), restricts CORS methods/headers explicitly, and sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store`.
- **SQL Validation Sandboxing:** Pre-write `.sql` syntax checking now attaches a SQLite authorizer and execution progress deadline to block `ATTACH DATABASE`, `DETACH`, `PRAGMA`, and long-running queries.
- **Upload, Project, and Archive Resource Limits:** Project saves now reject path-traversal filenames and enforce file-count (150) and size (6 MB) caps; knowledge ingestion enforces a 512 KB cap; ZIP imports enforce a cumulative uncompressed byte budget to stop archive decompression bombs early.
- **Safe Offline OCR & Prompt Boundary Hygiene:** Uploaded images are validated by raw file signatures (PNG/JPEG/WEBP/BMP/GIF only, rejecting SVG/HTML polyglots), capped at 6 MB and 16 megapixels before pixel decoding, stripped of metadata, and sanitized against prompt-injection tags. Extracted text is injected only into the dynamic user turn and stripped from saved history.
- **IDE Workspace Pattern Safety:** Workspace-wide search and replace endpoints enforce path normalization, file size budgets, wall-clock timeouts, and catastrophic nested-quantifier pattern blocking.

## PoC Verification

All findings below were verified against the live ASGI application and backend modules via `.venv/bin/python -m unittest -v backend/tests/test_security_ocr_ide_backend.py`:

| # | Area | Verification Scenario | Result |
|---|------|-----------------------|--------|
| 1 | Runtime path confinement | Sent `../../etc/passwd.db`, `/etc/fake_system.db`, an escaping symlink to `/etc/hosts`, and `backend/data.db` to `_validate_runtime_file_path` | **Blocked (HTTP 400)**; legitimate temporary/project `.db` paths accepted |
| 2 | Direct backend cross-origin & headers | Sent mutating `POST /api/workspace/symbols` directly to FastAPI with `Origin: null` and `Origin: https://attacker.example`, plus `GET /api/ocr/status` | **Blocked (HTTP 403)** on untrusted/null origins; local `http://localhost:3000` allowed; `nosniff`, `no-referrer`, and `no-store` headers verified |
| 3 | SQL syntax checker isolation | Passed `ATTACH DATABASE '.../data.db' AS pwn` and `PRAGMA database_list` to `_verify_other_formats_before_write` | **Blocked (`sql_disallowed_statement`)**; normal DDL/SELECT queries pass |
| 4 | Project traversal & archive bomb | Sent `{"../../evil.py": "..."}` to `POST /api/projects`, 520 KB document to `POST /api/knowledge/ingest`, and a 7 MB uncompressed ZIP bomb to `import_workspace_items_to_project` | **Blocked / Capped** (HTTP 400 on traversal, HTTP 413 on oversized ingest, ZIP loop halts at 4 MB budget) |
| 5 | Image upload validation & OCR | Sent disguised SVG payload (`evil.png`) to `POST /api/ocr/extract`, 12000x12000 PNG header to `extract_text_from_image_bytes`, and valid text PNGs via JSON, multipart, and `POST /api/chat/stream` | **Blocked (HTTP 400)** on SVG and oversized dimensions; valid PNG text extracted cleanly and injected only into the dynamic user turn |
| 6 | IDE search & file operations | Sent nested-quantifier regex `(a+)+$` to `POST /api/workspace/search` and `../../etc/pwn.py` to `POST /api/workspace/file-op` | **Blocked (HTTP 400)**; normal search, dry-run/apply replace, AST/TS/HTML/CSS symbol extraction, and unified diff succeeded |
