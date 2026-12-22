"""
IDE-darajadagi Ish Muhiti (Workspace) Backend Moduli.

Barcha operatsiyalar qat'iy sandbox chegaralarida (`normalize_sandbox_relpath`, `MAX_FILE_BYTES`,
ReDoS vaqt/naqsh himoyasi) ishlaydi va faqat joriy loyiha fayllari xaritasi ustida amal bajaradi:
1. `search_workspace_files` — butun loyiha bo'ylab matn yoki xavfsiz regex qidiruv (fayl, qator, ustun, preview).
2. `replace_in_workspace_files` — `dry_run` ko'rish yoki qo'llash bilan loyiha bo'ylab qidirib-almashtirish + unified diff.
3. `extract_workspace_symbols` — Python AST + JS/TS/HTML/CSS simvol indeksi (Go to Symbol / Outline).
4. `diff_workspace_files` — ikki fayl to'plami yoki snapshot bilan qatorma-qator unified diff.
5. `apply_workspace_file_op` — xavfsiz atomik fayl CRUD (`list`, `read`, `write`, `rename`, `delete`, `stat`).
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from sandbox import MAX_FILE_BYTES, normalize_sandbox_relpath

MAX_IDE_WORKSPACE_FILES = 150
MAX_IDE_WORKSPACE_TOTAL_BYTES = 6 * 1024 * 1024  # 6 MB
MAX_REGEX_PATTERN_LEN = 200
MAX_SEARCH_MATCHES = 300
MAX_REPLACE_MATCHES = 500
MAX_SEARCH_SECONDS = 1.5

# ReDoS keltirib chiqaradigan ichma-ich kvantifikatorlarni erta aniqlash
_NESTED_QUANTIFIER_RE = re.compile(
    r"\((?:[^()\\]|\\.)*[+*?]\s*(?:\{[^}]*\})?\)[+*?{]"
    r"|\([^)]*\|[^)]*\)[+*]{1,2}\s*[+*]"
)


def sanitize_workspace_files_map(files: Optional[Dict[str, str]]) -> Tuple[Dict[str, str], List[str]]:
    """
    Fayllar lug'atini xavfsiz normalizatsiya qiladi: path traversal, null-byte va limitdan oshgan
    yozuvlarni rad etadi, normalizatsiya qilingan lug'at va rad etilgan yo'llar ro'yxatini qaytaradi.
    """
    clean: Dict[str, str] = {}
    rejected: List[str] = []
    total_bytes = 0
    if not isinstance(files, dict):
        return clean, rejected
    for raw_k, raw_v in files.items():
        if not isinstance(raw_k, str) or not isinstance(raw_v, str):
            rejected.append(str(raw_k))
            continue
        norm_k = normalize_sandbox_relpath(raw_k)
        if not norm_k:
            rejected.append(raw_k)
            continue
        if len(clean) >= MAX_IDE_WORKSPACE_FILES and norm_k not in clean:
            rejected.append(raw_k)
            continue
        raw_bytes = len(raw_v.encode("utf-8", errors="replace"))
        if raw_bytes > MAX_FILE_BYTES:
            rejected.append(raw_k)
            continue
        prev_bytes = len(clean[norm_k].encode("utf-8", errors="replace")) if norm_k in clean else 0
        if (total_bytes - prev_bytes + raw_bytes) > MAX_IDE_WORKSPACE_TOTAL_BYTES:
            rejected.append(raw_k)
            continue
        total_bytes = total_bytes - prev_bytes + raw_bytes
        clean[norm_k] = raw_v
    return clean, rejected


def _compile_safe_search_pattern(
    query: str,
    *,
    is_regex: bool = False,
    case_sensitive: bool = False,
) -> Tuple[Optional[re.Pattern], Optional[str]]:
    q = str(query or "")
    if not q:
        return None, "Qidiruv so'rovi bo'sh bo'lishi mumkin emas."
    if len(q) > MAX_REGEX_PATTERN_LEN:
        return None, f"Qidiruv naqshi juda uzun (maks {MAX_REGEX_PATTERN_LEN} belgi)."
    flags = 0 if case_sensitive else re.IGNORECASE
    if not is_regex:
        return re.compile(re.escape(q), flags), None
    if _NESTED_QUANTIFIER_RE.search(q):
        return None, "Murakkab ichma-ich kvantifikatorli regex (ReDoS xavfi) bloklandi."
    try:
        return re.compile(q, flags), None
    except re.error as exc:
        return None, f"Regex sintaksis xatosi: {exc}"


def _matches_file_glob(path: str, file_glob: str) -> bool:
    glob_clean = (file_glob or "").strip()
    if not glob_clean:
        return True
    parts = [p.strip() for p in glob_clean.split(",") if p.strip()]
    if not parts:
        return True
    base = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(base, pat) for pat in parts)


def search_workspace_files(
    files: Dict[str, str],
    query: str,
    *,
    is_regex: bool = False,
    case_sensitive: bool = False,
    file_glob: str = "",
    max_matches: int = 200,
) -> Dict[str, Any]:
    """Butun loyiha fayllari bo'ylab xavfsiz qidiruv (VS Code Ctrl+Shift+F ekvivalenti)."""
    t0 = time.perf_counter()
    pattern, err = _compile_safe_search_pattern(query, is_regex=is_regex, case_sensitive=case_sensitive)
    if err or pattern is None:
        return {
            "ok": False,
            "matches": [],
            "total_matches": 0,
            "files_matched": 0,
            "files_scanned": 0,
            "truncated": False,
            "error": err or "Qidiruv naqshi yaroqsiz.",
        }

    clean_files, _ = sanitize_workspace_files_map(files)
    cap = max(1, min(int(max_matches or 200), MAX_SEARCH_MATCHES))
    matches: List[Dict[str, Any]] = []
    matched_files: set[str] = set()
    files_scanned = 0
    truncated = False

    for path in sorted(clean_files.keys()):
        if not _matches_file_glob(path, file_glob):
            continue
        files_scanned += 1
        content = clean_files[path]
        for line_no, line_text in enumerate(content.splitlines(), start=1):
            if (time.perf_counter() - t0) > MAX_SEARCH_SECONDS:
                truncated = True
                break
            for m in pattern.finditer(line_text):
                if m.start() == m.end():
                    # Bo'sh satrga cheksiz moslikdan himoya
                    continue
                matches.append({
                    "file": path,
                    "line": line_no,
                    "column": m.start() + 1,
                    "end_column": m.end() + 1,
                    "match": m.group(0)[:160],
                    "preview": line_text.strip()[:240],
                })
                matched_files.add(path)
                if len(matches) >= cap:
                    truncated = True
                    break
            if truncated:
                break
        if truncated:
            break

    return {
        "ok": True,
        "matches": matches,
        "total_matches": len(matches),
        "files_matched": len(matched_files),
        "files_scanned": files_scanned,
        "truncated": truncated,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": "",
    }


def replace_in_workspace_files(
    files: Dict[str, str],
    query: str,
    replacement: str,
    *,
    is_regex: bool = False,
    case_sensitive: bool = False,
    file_glob: str = "",
    dry_run: bool = True,
    max_replacements: int = MAX_REPLACE_MATCHES,
) -> Dict[str, Any]:
    """Loyiha bo'ylab xavfsiz qidirib-almashtirish (`dry_run=True` bo'lsa faqat diff ko'rsatadi)."""
    t0 = time.perf_counter()
    pattern, err = _compile_safe_search_pattern(query, is_regex=is_regex, case_sensitive=case_sensitive)
    if err or pattern is None:
        return {
            "ok": False,
            "dry_run": bool(dry_run),
            "files": files if isinstance(files, dict) else {},
            "changes": [],
            "total_replacements": 0,
            "files_changed": 0,
            "error": err or "Almashtirish naqshi yaroqsiz.",
        }

    repl_str = str(replacement if replacement is not None else "")
    clean_files, _ = sanitize_workspace_files_map(files)
    updated_files = dict(clean_files)
    cap = max(1, min(int(max_replacements or MAX_REPLACE_MATCHES), MAX_REPLACE_MATCHES))
    remaining = cap
    changes: List[Dict[str, Any]] = []
    total_replacements = 0

    for path in sorted(clean_files.keys()):
        if remaining <= 0 or (time.perf_counter() - t0) > MAX_SEARCH_SECONDS:
            break
        if not _matches_file_glob(path, file_glob):
            continue
        old_text = clean_files[path]
        try:
            if is_regex:
                new_text, count = pattern.subn(repl_str, old_text, count=remaining)
            else:
                new_text, count = pattern.subn(lambda _m: repl_str, old_text, count=remaining)
        except re.error as exc:
            return {
                "ok": False,
                "dry_run": bool(dry_run),
                "files": clean_files,
                "changes": [],
                "total_replacements": 0,
                "files_changed": 0,
                "error": f"Almashtirish shabloni xatosi: {exc}",
            }
        if count > 0 and new_text != old_text:
            if len(new_text.encode("utf-8", errors="replace")) > MAX_FILE_BYTES:
                return {
                    "ok": False,
                    "dry_run": bool(dry_run),
                    "files": clean_files,
                    "changes": [],
                    "total_replacements": 0,
                    "files_changed": 0,
                    "error": f"'{path}' fayli almashtirishdan so'ng {MAX_FILE_BYTES // 1024} KB limitidan oshdi.",
                }
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(),
                    new_text.splitlines(),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    n=2,
                    lineterm="",
                )
            )
            changes.append({
                "file": path,
                "replacements": count,
                "diff": "\n".join(diff_lines)[:6000],
            })
            total_replacements += count
            remaining -= count
            if not dry_run:
                updated_files[path] = new_text

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "files": updated_files,
        "changes": changes,
        "total_replacements": total_replacements,
        "files_changed": len(changes),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": "",
    }


def _extract_python_symbols(path: str, content: str) -> List[Dict[str, Any]]:
    symbols: List[Dict[str, Any]] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return symbols

    def _visit_body(nodes: List[ast.stmt], container: str = "") -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                symbols.append({
                    "name": node.name,
                    "kind": "class",
                    "file": path,
                    "line": int(getattr(node, "lineno", 1)),
                    "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    "container": container,
                    "signature": f"class {node.name}",
                })
                _visit_body(node.body, container=f"{container}.{node.name}" if container else node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = [a.arg for a in node.args.args][:8]
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                kind = "method" if container else "function"
                symbols.append({
                    "name": node.name,
                    "kind": kind,
                    "file": path,
                    "line": int(getattr(node, "lineno", 1)),
                    "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    "container": container,
                    "signature": f"{prefix} {node.name}({', '.join(arg_names)})",
                })

    _visit_body(tree.body)
    return symbols


_JS_FUNC_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]{0,80})\)")
_JS_CLASS_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_TS_TYPE_RE = re.compile(r"^\s*(?:export\s+)?(interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_JS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]{1,40})?=\s*(?:async\s+)?(?:\([^)]{0,80}\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)
_HTML_ID_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9\-]*)\b[^>]*\bid\s*=\s*[\"']([a-zA-Z0-9_\-:]+)[\"']")
_CSS_SEL_RE = re.compile(r"^\s*([#.][A-Za-z_][A-Za-z0-9_\-]*)\s*(?:[,{:])")


def extract_workspace_symbols(
    files: Dict[str, str],
    *,
    query: str = "",
    max_symbols: int = 400,
) -> Dict[str, Any]:
    """
    Python (AST), JS/TS/TSX/JSX, HTML va CSS fayllaridan tuzilmali simvollar ro'yxatini
    (Outline / Go to Symbol in Workspace) qaytaradi.
    """
    t0 = time.perf_counter()
    clean_files, _ = sanitize_workspace_files_map(files)
    q_low = (query or "").strip().lower()
    cap = max(1, min(int(max_symbols or 400), 1000))
    symbols: List[Dict[str, Any]] = []

    for path in sorted(clean_files.keys()):
        if len(symbols) >= cap:
            break
        low = path.lower()
        content = clean_files[path]
        file_syms: List[Dict[str, Any]] = []

        if low.endswith(".py"):
            file_syms = _extract_python_symbols(path, content)
        elif low.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")):
            for line_no, line in enumerate(content.splitlines(), start=1):
                m_cls = _JS_CLASS_RE.match(line)
                if m_cls:
                    file_syms.append({
                        "name": m_cls.group(1),
                        "kind": "class",
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": "",
                        "signature": line.strip()[:120],
                    })
                    continue
                m_fn = _JS_FUNC_RE.match(line)
                if m_fn:
                    file_syms.append({
                        "name": m_fn.group(1),
                        "kind": "function",
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": "",
                        "signature": f"function {m_fn.group(1)}({m_fn.group(2).strip()})",
                    })
                    continue
                m_ts = _TS_TYPE_RE.match(line)
                if m_ts:
                    file_syms.append({
                        "name": m_ts.group(2),
                        "kind": m_ts.group(1),
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": "",
                        "signature": f"{m_ts.group(1)} {m_ts.group(2)}",
                    })
                    continue
                m_arr = _JS_ARROW_RE.match(line)
                if m_arr:
                    file_syms.append({
                        "name": m_arr.group(1),
                        "kind": "function",
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": "",
                        "signature": line.strip()[:120],
                    })
        elif low.endswith((".html", ".htm")):
            for line_no, line in enumerate(content.splitlines(), start=1):
                for m_id in _HTML_ID_RE.finditer(line):
                    file_syms.append({
                        "name": f"#{m_id.group(2)}",
                        "kind": "element_id",
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": m_id.group(1).lower(),
                        "signature": f"<{m_id.group(1)} id=\"{m_id.group(2)}\">",
                    })
        elif low.endswith(".css"):
            seen_css: set[str] = set()
            for line_no, line in enumerate(content.splitlines(), start=1):
                m_css = _CSS_SEL_RE.match(line)
                if m_css and m_css.group(1) not in seen_css:
                    seen_css.add(m_css.group(1))
                    file_syms.append({
                        "name": m_css.group(1),
                        "kind": "selector",
                        "file": path,
                        "line": line_no,
                        "end_line": line_no,
                        "container": "",
                        "signature": m_css.group(1),
                    })

        for sym in file_syms:
            if q_low and q_low not in sym["name"].lower() and q_low not in sym["file"].lower():
                continue
            symbols.append(sym)
            if len(symbols) >= cap:
                break

    return {
        "ok": True,
        "symbols": symbols,
        "total_symbols": len(symbols),
        "files_indexed": len(clean_files),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def diff_workspace_files(
    before_files: Dict[str, str],
    after_files: Dict[str, str],
    *,
    context_lines: int = 3,
    max_diff_chars: int = 60_000,
) -> Dict[str, Any]:
    """Ikki loyiha holati o'rtasida to'liq unified diff va statistika qaytaradi."""
    before_clean, _ = sanitize_workspace_files_map(before_files)
    after_clean, _ = sanitize_workspace_files_map(after_files)
    all_paths = sorted(set(before_clean.keys()) | set(after_clean.keys()))
    ctx = max(0, min(int(context_lines), 10))

    added: List[str] = []
    deleted: List[str] = []
    modified: List[str] = []
    unchanged: List[str] = []
    diffs: List[Dict[str, Any]] = []
    total_additions = 0
    total_deletions = 0
    used_chars = 0

    for path in all_paths:
        in_before = path in before_clean
        in_after = path in after_clean
        old_text = before_clean.get(path, "")
        new_text = after_clean.get(path, "")

        if in_before and in_after and old_text == new_text:
            unchanged.append(path)
            continue

        status = "modified"
        if not in_before and in_after:
            status = "added"
            added.append(path)
        elif in_before and not in_after:
            status = "deleted"
            deleted.append(path)
        else:
            modified.append(path)

        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{path}" if in_before else "/dev/null",
                tofile=f"b/{path}" if in_after else "/dev/null",
                n=ctx,
                lineterm="",
            )
        )
        add_cnt = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        del_cnt = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        total_additions += add_cnt
        total_deletions += del_cnt

        patch_str = "\n".join(diff_lines)
        if used_chars + len(patch_str) > max_diff_chars:
            remaining = max(0, max_diff_chars - used_chars)
            patch_str = patch_str[:remaining] + ("\n... (qisqartirildi)" if remaining > 0 else "")
        used_chars += len(patch_str)

        diffs.append({
            "file": path,
            "status": status,
            "additions": add_cnt,
            "deletions": del_cnt,
            "diff": patch_str,
        })

    return {
        "ok": True,
        "added": added,
        "modified": modified,
        "deleted": deleted,
        "unchanged": unchanged,
        "total_additions": total_additions,
        "total_deletions": total_deletions,
        "diffs": diffs,
    }


def apply_workspace_file_op(
    files: Dict[str, str],
    op: str,
    path: str = "",
    *,
    content: Optional[str] = None,
    new_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    IDE fayl operatsiyalarini (`list`, `read`, `write`, `rename`, `delete`, `stat`)
    qat'iy sandbox chegara tekshiruvlari bilan bajaradi.
    """
    clean_files, _ = sanitize_workspace_files_map(files)
    op_clean = (op or "").strip().lower()

    if op_clean == "list":
        entries = [
            {
                "path": p,
                "bytes": len(clean_files[p].encode("utf-8", errors="replace")),
                "lines": len(clean_files[p].splitlines()),
            }
            for p in sorted(clean_files.keys())
        ]
        return {"ok": True, "op": "list", "entries": entries, "files": clean_files}

    norm_path = normalize_sandbox_relpath(path)
    if not norm_path:
        return {
            "ok": False,
            "op": op_clean,
            "error": "Xavfsiz bo'lmagan yoki bo'sh fayl yo'li rad etildi.",
            "files": clean_files,
        }

    if op_clean == "stat":
        exists = norm_path in clean_files
        body = clean_files.get(norm_path, "")
        return {
            "ok": True,
            "op": "stat",
            "path": norm_path,
            "exists": exists,
            "bytes": len(body.encode("utf-8", errors="replace")) if exists else 0,
            "lines": len(body.splitlines()) if exists else 0,
        }

    if op_clean == "read":
        if norm_path not in clean_files:
            return {"ok": False, "op": "read", "path": norm_path, "error": f"'{norm_path}' fayli topilmadi."}
        return {
            "ok": True,
            "op": "read",
            "path": norm_path,
            "content": clean_files[norm_path],
            "lines": len(clean_files[norm_path].splitlines()),
        }

    if op_clean == "write":
        body = "" if content is None else str(content)
        raw_bytes = len(body.encode("utf-8", errors="replace"))
        if raw_bytes > MAX_FILE_BYTES:
            return {
                "ok": False,
                "op": "write",
                "path": norm_path,
                "error": f"Fayl hajmi {MAX_FILE_BYTES // 1024} KB limitidan oshdi.",
                "files": clean_files,
            }
        if norm_path not in clean_files and len(clean_files) >= MAX_IDE_WORKSPACE_FILES:
            return {
                "ok": False,
                "op": "write",
                "path": norm_path,
                "error": f"Loyihadagi maksimal fayllar soni ({MAX_IDE_WORKSPACE_FILES}) limitiga yetildi.",
                "files": clean_files,
            }
        updated = dict(clean_files)
        updated[norm_path] = body
        total_bytes = sum(len(v.encode("utf-8", errors="replace")) for v in updated.values())
        if total_bytes > MAX_IDE_WORKSPACE_TOTAL_BYTES:
            return {
                "ok": False,
                "op": "write",
                "path": norm_path,
                "error": "Umumiy loyiha hajmi 6 MB limitidan oshdi.",
                "files": clean_files,
            }
        return {
            "ok": True,
            "op": "write",
            "path": norm_path,
            "bytes": raw_bytes,
            "lines": len(body.splitlines()),
            "files": updated,
        }

    if op_clean == "rename":
        norm_new = normalize_sandbox_relpath(new_path or "")
        if not norm_new:
            return {
                "ok": False,
                "op": "rename",
                "path": norm_path,
                "error": "Yangi fayl yo'li xavfsiz emas yoki bo'sh.",
                "files": clean_files,
            }
        if norm_path not in clean_files:
            return {
                "ok": False,
                "op": "rename",
                "path": norm_path,
                "error": f"'{norm_path}' fayli topilmadi.",
                "files": clean_files,
            }
        updated = dict(clean_files)
        updated[norm_new] = updated.pop(norm_path)
        return {
            "ok": True,
            "op": "rename",
            "old_path": norm_path,
            "new_path": norm_new,
            "files": updated,
        }

    if op_clean == "delete":
        if norm_path not in clean_files:
            return {
                "ok": False,
                "op": "delete",
                "path": norm_path,
                "error": f"'{norm_path}' fayli topilmadi.",
                "files": clean_files,
            }
        updated = dict(clean_files)
        updated.pop(norm_path, None)
        return {
            "ok": True,
            "op": "delete",
            "path": norm_path,
            "files": updated,
        }

    return {
        "ok": False,
        "op": op_clean,
        "error": f"Noma'lum fayl amali: '{op_clean}'. Ruxsat etilganlar: list, read, write, rename, delete, stat.",
        "files": clean_files,
    }
