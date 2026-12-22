"""
Qat'iy izolyatsiyalangan Workspace Sandbox dvigateli.
Model ham, Studio Terminali ham faqat joriy loyihaning `backend/workspaces/<project_key>/`
papkasi ichida ishlaydi — host backend fayllari, `data.db`, `.env`, `server.ts` va
host `package.json`/`node_modules` tizimidan to'liq izolyatsiya qilingan.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACES_ROOT = os.path.realpath(os.path.join(BACKEND_DIR, "workspaces"))

SAFE_WORKSPACE_ID_RE = re.compile(r"[^a-zA-Z0-9_\-]")
SAFE_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+$")
ALLOWED_WORKSPACE_EXTS = (
    ".html", ".htm", ".css", ".scss", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".json", ".py", ".md", ".txt", ".svg", ".xml", ".yaml", ".yml", ".toml",
    ".csv", ".sql", ".sh", ".graphql",
)
ALWAYS_FORBIDDEN_FILENAMES = {
    ".env", ".env.local", ".env.production", "data.db", "passwd", "shadow",
}
ROOT_FORBIDDEN_FILENAMES = {
    "server.ts", "app.py", "sql_engine.py", "code_verifier.py", "sandbox.py",
    "agent_tools.py", "react_agent.py",
}
MAX_FILE_BYTES = 256 * 1024  # 256 KB per workspace file
MAX_CMD_OUTPUT_CHARS = 4000
CMD_TIMEOUT_SECONDS = 8

_NODE_BUILTINS = {
    "assert", "buffer", "child_process", "cluster", "console", "crypto", "dgram", "dns",
    "events", "fs", "http", "http2", "https", "module", "net", "os", "path", "perf_hooks",
    "process", "querystring", "readline", "stream", "string_decoder", "timers", "tls",
    "tty", "url", "util", "v8", "vm", "worker_threads", "zlib",
}


def sanitize_workspace_key(raw_key: Optional[str]) -> str:
    cleaned = SAFE_WORKSPACE_ID_RE.sub("_", str(raw_key or "scratch").strip())
    cleaned = cleaned.strip("_")[:64]
    return cleaned or "scratch"


def normalize_sandbox_relpath(raw_path: str) -> Optional[str]:
    """
    Foydalanuvchi yoki model bergan fayl yo'lini tekshiradi va xavfsiz nisbiy yo'lga keltiradi.
    Har qanday path traversal (`..`, mutlaq yo'l, yashirin/tizim fayllari) qat'iy rad etiladi.
    """
    if not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        return None
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or "//" in cleaned or "\x00" in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) > 5:
        return None
    for part in parts:
        if not part or part in (".", "..") or part.startswith("."):
            return None
        if not SAFE_SEGMENT_RE.match(part):
            return None
    leaf_low = parts[-1].lower()
    if leaf_low in ALWAYS_FORBIDDEN_FILENAMES:
        return None
    if len(parts) == 1 and leaf_low in ROOT_FORBIDDEN_FILENAMES:
        return None
    if not any(leaf_low.endswith(ext) for ext in ALLOWED_WORKSPACE_EXTS):
        return None
    return "/".join(parts)


class WorkspaceSandbox:
    """
    Bitta foydalanuvchi loyihasi uchun izolyatsiyalangan fayl tizimi va terminal muhiti.
    """

    def __init__(
        self,
        workspace_key: str,
        initial_files: Optional[Dict[str, str]] = None,
        root_dir_override: Optional[str] = None,
        is_cancelled_fn: Optional[Callable[[], bool]] = None,
    ):
        self.workspace_key = sanitize_workspace_key(workspace_key)
        self._is_cancelled_fn: Optional[Callable[[], bool]] = is_cancelled_fn
        if root_dir_override:
            tmp_root = os.path.realpath(tempfile.gettempdir())
            candidate_root = os.path.realpath(root_dir_override)
            if (
                not os.path.isdir(candidate_root)
                or not candidate_root.startswith(tmp_root + os.sep)
                or not os.path.basename(candidate_root).startswith("studio_ephemeral_")
            ):
                raise ValueError("Noto'g'ri vaqtinchalik sandbox ildiz papkasi")
            self.root_dir = candidate_root
        else:
            os.makedirs(WORKSPACES_ROOT, exist_ok=True)
            self.root_dir = os.path.realpath(os.path.join(WORKSPACES_ROOT, self.workspace_key))
            # Root ham WORKSPACES_ROOT ichida ekanligini kafolatlaymiz
            if not (self.root_dir == WORKSPACES_ROOT or self.root_dir.startswith(WORKSPACES_ROOT + os.sep)):
                raise ValueError("Noto'g'ri sandbox ildiz papkasi")
            os.makedirs(self.root_dir, exist_ok=True)
        self.files: Dict[str, str] = {}
        if initial_files:
            self.sync_from_map(initial_files)

    def set_cancel_check(self, fn: Optional[Callable[[], bool]]) -> None:
        self._is_cancelled_fn = fn

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen) -> None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=1.5,
                )
                return
            except Exception:
                pass
        elif hasattr(os, "killpg"):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                return
            except Exception:
                pass
        try:
            proc.kill()
        except Exception:
            pass

    def _run_subprocess_cancellable(
        self,
        argv: List[str],
        *,
        timeout_sec: float = CMD_TIMEOUT_SECONDS,
    ) -> Tuple[int, str, str, bool, bool]:
        """
        Stop / preemption signali kelganda 50ms ichida butun process-group ni to'xtatadigan
        bloklanmaydigan subprocess ijrochisi (POSIX va Windows uchun).
        Qaytaradi: (returncode, stdout, stderr, timed_out, cancelled).
        """
        if self._is_cancelled_fn and self._is_cancelled_fn():
            return -1, "", "", False, True

        popen_kwargs: Dict[str, Any] = {
            "cwd": self.root_dir,
            "env": self._safe_subprocess_env(),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(argv, **popen_kwargs)
        deadline = time.monotonic() + float(timeout_sec)
        cancelled = False
        timed_out = False
        try:
            while proc.poll() is None:
                if self._is_cancelled_fn and self._is_cancelled_fn():
                    cancelled = True
                    self._kill_process_group(proc)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    self._kill_process_group(proc)
                    break
                time.sleep(0.05)
            try:
                out_s, err_s = proc.communicate(timeout=0.5)
            except Exception:
                self._kill_process_group(proc)
                try:
                    out_s, err_s = proc.communicate(timeout=0.2)
                except Exception:
                    out_s, err_s = "", ""
            rc = proc.returncode if proc.returncode is not None else -1
            return rc, out_s or "", err_s or "", timed_out, cancelled
        finally:
            if proc.poll() is None:
                self._kill_process_group(proc)
                try:
                    proc.wait(timeout=0.2)
                except Exception:
                    pass

    def resolve_safe_path(self, raw_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Qaytaradi: (norm_rel_path, abs_path, error_msg).
        Mutlaq yo'l `self.root_dir + os.sep` ichida bo'lishini `os.path.realpath` orqali kafolatlaydi.
        """
        norm = normalize_sandbox_relpath(raw_path)
        if not norm:
            return None, None, f"Sandbox xavfsizligi: '{raw_path}' yo'li ruxsat etilmagan yoki noto'g'ri formatda."
        candidate = os.path.realpath(os.path.join(self.root_dir, norm))
        base_prefix = self.root_dir + os.sep
        if not candidate.startswith(base_prefix):
            return None, None, f"Sandbox izolyatsiyasi: '{raw_path}' loyiha papkasidan tashqariga chiqishga urindi."
        # Symlink hujumidan qo'shimcha himoya
        if os.path.islink(os.path.join(self.root_dir, norm)):
            return None, None, f"Sandbox izolyatsiyasi: symlink fayllarga ruxsat berilmaydi ('{raw_path}')."
        return norm, candidate, None

    def sync_from_map(self, files_map: Dict[str, str]) -> Dict[str, str]:
        """
        Loyiha fayllari xaritasini sandbox papkasiga xavfsiz sinxronlaydi.
        Eski o'chirilgan fayllarni tozalaydi, faqat ruxsat etilgan nisbiy fayllarni yozadi.
        """
        valid_files: Dict[str, str] = {}
        for raw_name, content in (files_map or {}).items():
            if not isinstance(content, str):
                continue
            norm, abs_path, err = self.resolve_safe_path(raw_name)
            if err or not norm or not abs_path:
                continue
            encoded = content.encode("utf-8", errors="replace")
            if len(encoded) > MAX_FILE_BYTES:
                content = encoded[:MAX_FILE_BYTES].decode("utf-8", errors="ignore")
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(content)
            valid_files[norm] = content

        # Sandbox papkasida qolib ketgan, lekin joriy xaritada yo'q fayllarni tozalash
        for dirpath, _dirnames, filenames in os.walk(self.root_dir):
            for fname in filenames:
                abs_f = os.path.realpath(os.path.join(dirpath, fname))
                if not abs_f.startswith(self.root_dir + os.sep):
                    continue
                rel_f = os.path.relpath(abs_f, self.root_dir).replace("\\", "/")
                if rel_f not in valid_files:
                    try:
                        os.remove(abs_f)
                    except OSError:
                        pass

        self.files = valid_files
        return dict(self.files)

    def read_file(self, raw_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        norm, abs_path, err = self.resolve_safe_path(raw_path)
        if err or not norm or not abs_path:
            return None, None, err
        if norm in self.files:
            return norm, self.files[norm], None
        if os.path.isfile(abs_path):
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                body = f.read(MAX_FILE_BYTES)
            self.files[norm] = body
            return norm, body, None
        return norm, None, f"Fayl topilmadi: '{norm}'. Mavjud fayllar: {', '.join(sorted(self.files.keys())) or '(bo`sh)'}"

    def write_file(self, raw_path: str, content: str) -> Tuple[Optional[str], Optional[str]]:
        norm, abs_path, err = self.resolve_safe_path(raw_path)
        if err or not norm or not abs_path:
            return None, err
        if not isinstance(content, str):
            return None, "Fayl matni string bo'lishi kerak."
        encoded = content.encode("utf-8", errors="replace")
        if len(encoded) > MAX_FILE_BYTES:
            return None, f"Fayl hajmi cheklovdan oshdi ({MAX_FILE_BYTES // 1024} KB max)."
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        self.files[norm] = content
        return norm, None

    def delete_file(self, raw_path: str) -> Tuple[Optional[str], Optional[str]]:
        norm, abs_path, err = self.resolve_safe_path(raw_path)
        if err or not norm or not abs_path:
            return None, err
        existed = norm in self.files or os.path.isfile(abs_path)
        if not existed:
            return None, f"O'chirish uchun fayl topilmadi: '{norm}'."
        self.files.pop(norm, None)
        if os.path.isfile(abs_path):
            try:
                os.remove(abs_path)
            except OSError as exc:
                return None, f"Faylni o'chirishda xato: {exc}"
        return norm, None

    def rename_file(self, old_raw_path: str, new_raw_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Loyiha ichidagi fayl nomini/joyini xavfsiz ko'chiradi."""
        old_norm, old_abs, old_err = self.resolve_safe_path(old_raw_path)
        if old_err or not old_norm or not old_abs:
            return None, None, old_err
        new_norm, new_abs, new_err = self.resolve_safe_path(new_raw_path)
        if new_err or not new_norm or not new_abs:
            return None, None, new_err
        if old_norm == new_norm:
            return old_norm, new_norm, "Eski va yangi fayl nomi bir xil."
        if old_norm not in self.files and not os.path.isfile(old_abs):
            return None, None, f"Ko'chirish uchun fayl topilmadi: '{old_norm}'."
        if new_norm in self.files:
            return None, None, f"Maqsad fayl allaqachon mavjud: '{new_norm}'."
        body = self.files.get(old_norm)
        if body is None:
            with open(old_abs, "r", encoding="utf-8", errors="replace") as f:
                body = f.read(MAX_FILE_BYTES)
        os.makedirs(os.path.dirname(new_abs), exist_ok=True)
        with open(new_abs, "w", encoding="utf-8") as f:
            f.write(body)
        if os.path.isfile(old_abs):
            try:
                os.remove(old_abs)
            except OSError:
                pass
        self.files.pop(old_norm, None)
        self.files[new_norm] = body
        return old_norm, new_norm, None

    def inspect_environment(self) -> Dict[str, Any]:
        """Model va foydalanuvchi uchun joriy sandbox muhiti haqida aniq faktlar (self-awareness)."""
        node_bin = shutil.which("node")
        node_ver = "mavjud emas"
        if node_bin:
            try:
                p = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=1.5)
                if p.returncode == 0:
                    node_ver = (p.stdout or "").strip()
            except Exception:
                pass
        py_ver = f"Python {sys.version.split()[0]}"
        dep_info = self.inspect_dependencies()
        total_bytes = sum(len((v or "").encode("utf-8")) for v in self.files.values())
        return {
            "python_version": py_ver,
            "node_version": node_ver,
            "sandbox_isolated": True,
            "network_in_sandbox": False,
            "allowed_extensions": list(ALLOWED_WORKSPACE_EXTS),
            "runnable_formats": [".js", ".mjs", ".cjs", ".ts", ".tsx", ".py", ".sql", ".csv", ".json", ".yaml", ".yml", ".xml"],
            "test_runners": ["node --test", "python -m unittest"],
            "file_count": len(self.files),
            "total_bytes": total_bytes,
            "files": sorted(self.files.keys()),
            "missing_dependencies": dep_info.get("missing", []),
            "installed_node": dep_info.get("installed_node", {}),
        }

    def _safe_subprocess_env(self) -> Dict[str, str]:
        """Host maxfiy kalitlari va tizim o'zgaruvchilarisiz tozalangan sandbox env (POSIX + Windows)."""
        env_out: Dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.root_dir,
            "TMPDIR": self.root_dir,
            "TEMP": self.root_dir,
            "TMP": self.root_dir,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "NODE_ENV": "development",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.name == "nt":
            for win_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS"):
                val = os.environ.get(win_key)
                if val:
                    env_out[win_key] = val
            env_out["USERPROFILE"] = self.root_dir
        return env_out

    def inspect_dependencies(self) -> Dict[str, Any]:
        """
        Faqat joriy loyihaning O'Z fayllari (agar loyiha ichida package.json bo'lsa o'shani)
        tekshiradi — host IDE ning package.json/node_modules ini hech qachon o'qimaydi!
        """
        installed_node_pkgs: Dict[str, str] = {}
        local_pkg_raw = self.files.get("package.json")
        if isinstance(local_pkg_raw, str) and local_pkg_raw.strip():
            try:
                pkg_data = json.loads(local_pkg_raw)
                for section in ("dependencies", "devDependencies"):
                    for k, v in (pkg_data.get(section) or {}).items():
                        installed_node_pkgs[str(k)] = str(v)
            except Exception:
                pass

        used_node: List[str] = []
        used_py: List[str] = []
        missing: List[Dict[str, Any]] = []
        seen_missing = set()

        for fname, content in self.files.items():
            if not isinstance(content, str) or not content.strip():
                continue
            low = fname.lower()
            lines = content.splitlines()
            if low.endswith((".js", ".ts", ".mjs", ".cjs")):
                import_re = re.compile(
                    r"""(?:import\s+[\s\S]*?from\s+|import\s+|require\s*\(\s*)["']([^"']+)["']"""
                )
                for idx_ln, ln in enumerate(lines, start=1):
                    for m in import_re.finditer(ln):
                        spec = m.group(1).strip()
                        if not spec or spec.startswith((".", "/", "http://", "https://", "node:")):
                            continue
                        pkg_name = "/".join(spec.split("/")[:2]) if spec.startswith("@") else spec.split("/")[0]
                        if pkg_name in _NODE_BUILTINS:
                            continue
                        if pkg_name not in used_node:
                            used_node.append(pkg_name)
                        if pkg_name not in installed_node_pkgs:
                            key = (fname, pkg_name)
                            if key not in seen_missing:
                                seen_missing.add(key)
                                missing.append({
                                    "file": fname,
                                    "line": idx_ln,
                                    "package": pkg_name,
                                    "ecosystem": "npm",
                                })
            elif low.endswith(".py"):
                import ast
                try:
                    tree = ast.parse(content)
                    py_stdlib = getattr(sys, "stdlib_module_names", set())
                    for node in ast.walk(tree):
                        mod_name = None
                        lineno = getattr(node, "lineno", 1)
                        if isinstance(node, ast.Import) and node.names:
                            mod_name = node.names[0].name.split(".")[0]
                        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                            mod_name = node.module.split(".")[0]
                        if not mod_name or mod_name in py_stdlib:
                            continue
                        if f"{mod_name}.py" in self.files:
                            continue
                        if mod_name not in used_py:
                            used_py.append(mod_name)
                except SyntaxError:
                    pass

        return {
            "installed_node": installed_node_pkgs,
            "used_node": used_node,
            "used_python": used_py,
            "missing": missing,
        }

    @staticmethod
    def _split_chained_commands(raw_cmd: str) -> List[Tuple[str, str]]:
        """
        Qo'shtirnoq ichiga kirmagan `&&` yoki `;` operatorlari bo'yicha buyruqlarni ajratadi.
        Qaytaradi: [(op_before, sub_cmd), ...], op_before in ("", "&&", ";").
        """
        segments: List[Tuple[str, str]] = []
        buf: List[str] = []
        in_single = False
        in_double = False
        escaped = False
        last_op = ""
        i = 0
        n = len(raw_cmd)
        while i < n:
            ch = raw_cmd[i]
            if escaped:
                buf.append(ch)
                escaped = False
                i += 1
                continue
            if ch == "\\":
                buf.append(ch)
                escaped = True
                i += 1
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                buf.append(ch)
                i += 1
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                buf.append(ch)
                i += 1
                continue
            if not in_single and not in_double:
                if raw_cmd[i : i + 2] == "&&":
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append((last_op, seg))
                    buf = []
                    last_op = "&&"
                    i += 2
                    continue
                if ch == ";":
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append((last_op, seg))
                    buf = []
                    last_op = ";"
                    i += 1
                    continue
            buf.append(ch)
            i += 1
        tail = "".join(buf).strip()
        if tail:
            segments.append((last_op, tail))
        return segments

    def run_command(self, command_line: str, active_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Studio Terminali va ReAct Agent uchun yagona, izolyatsiyalangan buyruq ijrochisi.
        """
        t0 = time.perf_counter()
        raw_cmd = (command_line or "").strip()
        if not raw_cmd:
            return {"ok": False, "output": "", "error": "Buyruq bo'sh.", "diagnostics": [], "elapsed_ms": 0.0}

        chained = self._split_chained_commands(raw_cmd)
        if len(chained) > 1:
            combined_out: List[str] = []
            combined_err: List[str] = []
            combined_diags: List[Dict[str, Any]] = []
            overall_ok = True
            for op_before, sub_cmd in chained[:6]:
                if op_before == "&&" and not overall_ok:
                    break
                res_sub = self._run_single_command(sub_cmd, active_file=active_file)
                if res_sub.get("output"):
                    combined_out.append(str(res_sub["output"]))
                if res_sub.get("error"):
                    combined_err.append(str(res_sub["error"]))
                if res_sub.get("diagnostics"):
                    combined_diags.extend(res_sub["diagnostics"])
                if not res_sub.get("ok"):
                    overall_ok = False
            return {
                "ok": overall_ok,
                "output": "\n".join(combined_out)[:MAX_CMD_OUTPUT_CHARS],
                "error": "; ".join(combined_err)[:MAX_CMD_OUTPUT_CHARS],
                "diagnostics": combined_diags,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        return self._run_single_command(raw_cmd, active_file=active_file)

    def _run_single_command(self, raw_cmd: str, active_file: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            parts = shlex.split(raw_cmd)
        except ValueError as exc:
            return {"ok": False, "output": "", "error": f"Buyruq sintaksisi xato: {exc}", "diagnostics": [], "elapsed_ms": 0.0}

        if not parts:
            return {"ok": False, "output": "", "error": "Buyruq bo'sh.", "diagnostics": [], "elapsed_ms": 0.0}

        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("help", "?"):
            help_text = (
                "Sandbox Terminal buyruqlari (faqat joriy loyiha ichida):\n"
                "  check / verify        — Barcha loyiha fayllarini (HTML/CSS/JS/TS/Py/JSON/SQL/DOM) tekshirish\n"
                "  status                — Loyiha fayllari va diagnostika holati qisqa hisoboti\n"
                "  run [fayl]            — .js/.ts/.py/.sql/.csv/.json/.yaml/.xml faylni bajarish/tahlil qilish\n"
                "  test [fayl]           — Unit testlarni ishga tushirish (`node --test` / `python -m unittest`)\n"
                "  sql <fayl|SO'ROV>     — SQL faylni yoki bevosita SELECT/CREATE so'rovni SQLite da bajarish\n"
                "  node -e \"<kod>\"       — Bir qatorli JS kodni yoki `node <fayl>` ni V8 da bajarish\n"
                "  python -c \"<kod>\"     — Bir qatorli Python kodni yoki `python <fayl>` ni bajarish\n"
                "  ts <fayl>             — TypeScript faylni sandboxda tekshirish va bajarish\n"
                "  grep <qidiruv> [fayl] — Loyiha fayllaridan qator raqami bilan matn/regex qidirish\n"
                "  head / tail / wc      — Faylning boshi, oxiri yoki qatorlar/baytlar sonini ko'rish\n"
                "  find [shablon]        — Loyiha fayllarini nomi bo'yicha topish\n"
                "  env / info            — Sandbox runtime (Python/Node) va loyiha muhiti xaritasi\n"
                "  ls / files / tree     — Loyiha fayllari, papka daraxti va qatorlar soni\n"
                "  cat <fayl>            — Loyiha fayli tarkibini ko'rish\n"
                "  deps / packages       — Loyiha ichidagi import va paketlarni ko'rish\n"
                "  clear                 — Terminal oynasini tozalash"
            )
            return {
                "ok": True,
                "output": help_text,
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("env", "info"):
            env_data = self.inspect_environment()
            lines_env = [
                f"Muhit: {env_data['python_version']} | Node.js {env_data['node_version']} (Izolyatsiyalangan Sandbox)",
                f"Fayllar: {env_data['file_count']} ta ({env_data['total_bytes']} bayt)",
                f"Bajariladigan formatlar: {', '.join(env_data['runnable_formats'])}",
                f"Test runnerlar: {', '.join(env_data['test_runners'])}",
            ]
            if env_data["missing_dependencies"]:
                lines_env.append(f"Yetishmayotgan tashqi paketlar: {len(env_data['missing_dependencies'])} ta")
            return {
                "ok": True,
                "output": "\n".join(lines_env),
                "error": "",
                "env": env_data,
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd == "tree":
            if not self.files:
                return {"ok": True, "output": "(Loyihada fayllar yo'q)", "error": "", "diagnostics": [], "elapsed_ms": 0.0}
            prefix_filter = ""
            for a in args:
                if not a.startswith("-"):
                    prefix_filter = a.strip().strip("./").lower()
                    break
            tree_lines: List[str] = ["."]
            seen_dirs: set = set()
            for fn in sorted(self.files.keys()):
                if prefix_filter and not fn.lower().startswith(prefix_filter):
                    continue
                parts = fn.split("/")
                for depth in range(len(parts) - 1):
                    d_key = "/".join(parts[: depth + 1])
                    if d_key not in seen_dirs:
                        seen_dirs.add(d_key)
                        tree_lines.append(f"{'  ' * depth}├── {parts[depth]}/")
                body = self.files.get(fn) or ""
                ln_cnt = len(body.splitlines()) if body else 0
                tree_lines.append(f"{'  ' * (len(parts) - 1)}├── {parts[-1]} ({ln_cnt} qator)")
            if len(tree_lines) == 1:
                return {"ok": True, "output": f"'{prefix_filter}' ostida fayl topilmadi.", "error": "", "diagnostics": [], "elapsed_ms": 0.0}
            return {
                "ok": True,
                "output": "\n".join(tree_lines)[:MAX_CMD_OUTPUT_CHARS],
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("ls", "files", "find"):
            if not self.files:
                return {"ok": True, "output": "(Loyihada fayllar yo'q)", "error": "", "diagnostics": [], "elapsed_ms": 0.0}
            pattern_sub = ""
            if cmd == "find" and args:
                pattern_sub = args[-1].strip().lower().replace("*", "")
            elif args and not args[0].startswith("-"):
                pattern_sub = args[0].strip().lower().replace("*", "")
            lines_out = []
            for fn in sorted(self.files.keys()):
                if pattern_sub and pattern_sub not in fn.lower():
                    continue
                body = self.files.get(fn) or ""
                ln_cnt = len(body.splitlines()) if body else 0
                lines_out.append(f"  {fn:<28} {ln_cnt:>4} qator  ({len(body.encode('utf-8'))} bayt)")
            if not lines_out:
                return {"ok": True, "output": f"'{pattern_sub}' ga mos fayl topilmadi.", "error": "", "diagnostics": [], "elapsed_ms": 0.0}
            return {
                "ok": True,
                "output": "\n".join(lines_out),
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("pwd", "whoami"):
            out_txt = "/workspace (isolated-sandbox)" if cmd == "pwd" else "sandbox-user"
            return {"ok": True, "output": out_txt, "error": "", "diagnostics": [], "elapsed_ms": 0.1}

        if cmd == "echo":
            return {"ok": True, "output": " ".join(args), "error": "", "diagnostics": [], "elapsed_ms": 0.1}

        if cmd == "cat":
            if not args:
                return {"ok": False, "output": "", "error": "Fayl nomini ko'rsating: cat app.js", "diagnostics": [], "elapsed_ms": 0.0}
            out_blocks: List[str] = []
            for raw_target in args[:4]:
                if raw_target.startswith("-"):
                    continue
                norm, body, err = self.read_file(raw_target)
                if err or body is None:
                    return {"ok": False, "output": "", "error": err or f"Fayl topilmadi: {raw_target}", "diagnostics": [], "elapsed_ms": 0.0}
                out_blocks.append(body or "(bo'sh fayl)")
            return {
                "ok": True,
                "output": "\n".join(out_blocks)[:MAX_CMD_OUTPUT_CHARS],
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("head", "tail"):
            n_lines = 20
            target_fn = ""
            idx_a = 0
            while idx_a < len(args):
                a = args[idx_a]
                if a == "-n" and idx_a + 1 < len(args):
                    try:
                        n_lines = max(1, min(200, int(args[idx_a + 1])))
                    except ValueError:
                        pass
                    idx_a += 2
                    continue
                if a.startswith("-") and a[1:].isdigit():
                    n_lines = max(1, min(200, int(a[1:])))
                    idx_a += 1
                    continue
                if not a.startswith("-"):
                    target_fn = a
                idx_a += 1
            if not target_fn:
                return {"ok": False, "output": "", "error": f"Fayl nomini ko'rsating: {cmd} -n 20 app.js", "diagnostics": [], "elapsed_ms": 0.0}
            norm, body, err = self.read_file(target_fn)
            if err or body is None:
                return {"ok": False, "output": "", "error": err or "Fayl topilmadi", "diagnostics": [], "elapsed_ms": 0.0}
            all_lns = body.splitlines()
            if cmd == "head":
                sliced = [(i + 1, ln) for i, ln in enumerate(all_lns[:n_lines])]
            else:
                start_i = max(0, len(all_lns) - n_lines)
                sliced = [(start_i + i + 1, ln) for i, ln in enumerate(all_lns[start_i:])]
            formatted_lns = [f"{ln_no:>4} | {ln}" for ln_no, ln in sliced]
            return {
                "ok": True,
                "output": ("\n".join(formatted_lns) or "(bo'sh fayl)")[:MAX_CMD_OUTPUT_CHARS],
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd == "wc":
            targets = [a for a in args if not a.startswith("-")]
            if not targets:
                targets = sorted(self.files.keys())
            rows_wc: List[str] = []
            for t_fn in targets[:20]:
                norm, body, err = self.read_file(t_fn)
                if err or body is None:
                    return {"ok": False, "output": "", "error": err or f"Fayl topilmadi: {t_fn}", "diagnostics": [], "elapsed_ms": 0.0}
                l_cnt = len(body.splitlines())
                w_cnt = len(body.split())
                b_cnt = len(body.encode("utf-8"))
                rows_wc.append(f"  {l_cnt:>5} qator  {w_cnt:>6} so'z  {b_cnt:>7} bayt  {norm}")
            return {
                "ok": True,
                "output": "\n".join(rows_wc) or "(bo'sh)",
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("grep", "rg", "search"):
            ignore_case = True
            non_flags = [a for a in args if not a.startswith("-")]
            if "-s" in args or "--case-sensitive" in args:
                ignore_case = False
            if not non_flags:
                return {"ok": False, "output": "", "error": "Qidiruv so'zini ko'rsating: grep <qidiruv> [fayl]", "diagnostics": [], "elapsed_ms": 0.0}
            pattern_str = non_flags[0]
            file_filter = non_flags[1] if len(non_flags) > 1 else ""
            flags_re = re.IGNORECASE if ignore_case else 0
            try:
                rx = re.compile(pattern_str, flags_re)
            except re.error:
                rx = re.compile(re.escape(pattern_str), flags_re)

            matches_out: List[str] = []
            for fn in sorted(self.files.keys()):
                if file_filter and file_filter.lower() not in fn.lower():
                    continue
                body = self.files.get(fn) or ""
                for idx_ln, ln_txt in enumerate(body.splitlines(), 1):
                    if rx.search(ln_txt):
                        matches_out.append(f"{fn}:{idx_ln}: {ln_txt.strip()[:140]}")
                        if len(matches_out) >= 60:
                            break
                if len(matches_out) >= 60:
                    break
            return {
                "ok": True,
                "output": "\n".join(matches_out) if matches_out else f"'{pattern_str}' bo'yicha mos qator topilmadi.",
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("check", "verify", "lint", "status"):
            from code_verifier import diagnose_project_files
            diags = diagnose_project_files(self.files, sandbox_mode=True)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            prefix_status = ""
            if cmd == "status":
                prefix_status = f"Loyiha fayllari ({len(self.files)} ta): {', '.join(sorted(self.files.keys())) or '(bo`sh)'}\n"
            if not diags:
                return {
                    "ok": True,
                    "output": prefix_status + f"Tekshiruv muvaffaqiyatli: {len(self.files)} ta faylda xato topilmadi.",
                    "error": "",
                    "diagnostics": [],
                    "elapsed_ms": elapsed_ms,
                }
            err_n = sum(1 for d in diags if d.get("severity") == "error")
            warn_n = len(diags) - err_n
            formatted = [f"[{d['source']}] {d['file']}:{d['line']} — {d['message']}" for d in diags]
            summary = prefix_status + f"Topildi: {err_n} ta xato, {warn_n} ta ogohlantirish"
            return {
                "ok": err_n == 0,
                "output": summary + "\n" + "\n".join(formatted),
                "error": formatted[0] if err_n > 0 else "",
                "diagnostics": diags,
                "elapsed_ms": elapsed_ms,
            }

        if cmd in ("deps", "packages") or (cmd == "npm" and args and args[0].lower() in ("list", "ls")):
            dep_info = self.inspect_dependencies()
            installed = dep_info.get("installed_node", {})
            missing = dep_info.get("missing", [])
            out_lines = [f"Loyiha package.json paketlari ({len(installed)} ta):"]
            if installed:
                for k in sorted(installed.keys()):
                    out_lines.append(f"  {k:<28} {installed[k]}")
            else:
                out_lines.append("  (Loyihada package.json yo'q — sof brauzer/vanilla muhit)")
            if dep_info.get("used_node"):
                out_lines.append("\nLoyihada import qilingan npm paketlar: " + ", ".join(dep_info["used_node"]))
            if dep_info.get("used_python"):
                out_lines.append("Loyihada import qilingan Python modullar: " + ", ".join(dep_info["used_python"]))
            if missing:
                out_lines.append("\nLoyihada topilmagan tashqi paketlar:")
                for m in missing:
                    out_lines.append(f"  ! {m['package']} ({m['ecosystem']}) — {m['file']}:{m['line']}")
            else:
                out_lines.append("\nYetishmayotgan paket topilmadi.")
            return {
                "ok": len(missing) == 0,
                "output": "\n".join(out_lines),
                "error": f"{len(missing)} ta tashqi paket loyihada mavjud emas" if missing else "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("pip", "pip3") and args and args[0].lower() in ("list", "freeze"):
            dep_info = self.inspect_dependencies()
            used_py = dep_info.get("used_python", [])
            req_txt = self.files.get("requirements.txt") or self.files.get("pyproject.toml") or ""
            lines_pip = [
                f"Izolyatsiyalangan Python muhiti ({sys.version.split()[0]} — host .venv paketlaridan ajratilgan).",
            ]
            if req_txt.strip():
                lines_pip.append("Loyiha talablari (requirements):")
                lines_pip.extend(f"  {ln.strip()}" for ln in req_txt.splitlines()[:30] if ln.strip() and not ln.strip().startswith("#"))
            else:
                lines_pip.append("Loyihada alohida requirements.txt yo'q (faqat Python standart kutubxonasi faol).")
            if used_py:
                lines_pip.append("Loyihada import qilingan tashqi modullar: " + ", ".join(used_py))
            return {
                "ok": True,
                "output": "\n".join(lines_pip)[:MAX_CMD_OUTPUT_CHARS],
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd == "node" and args and args[0] in ("-v", "--version"):
            node_bin = shutil.which("node")
            if not node_bin:
                return {"ok": False, "output": "", "error": "Node.js topilmadi.", "diagnostics": [], "elapsed_ms": 0.0}
            proc = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=2)
            return {
                "ok": proc.returncode == 0,
                "output": f"Node.js {(proc.stdout or '').strip()}",
                "error": (proc.stderr or "").strip() if proc.returncode != 0 else "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd in ("python", "python3", "py") and args and args[0] in ("-V", "--version"):
            proc = subprocess.run([sys.executable, "-V"], capture_output=True, text=True, timeout=2)
            ver = (proc.stdout or proc.stderr or "").strip()
            return {
                "ok": proc.returncode == 0,
                "output": ver,
                "error": "",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # Inline kod bajarish: `node -e "..."` yoki `python -c "..."`
        if cmd == "node" and len(args) >= 2 and args[0] in ("-e", "--eval", "-p", "--print"):
            from code_verifier import run_code_snippet
            inline_js = args[1]
            if args[0] in ("-p", "--print") and "console.log" not in inline_js:
                inline_js = f"console.log({inline_js});"
            run_res = run_code_snippet("javascript", inline_js, cwd=self.root_dir, env=self._safe_subprocess_env())
            return {
                "ok": bool(run_res.get("ok")),
                "output": (run_res.get("output") or "")[:MAX_CMD_OUTPUT_CHARS],
                "error": (run_res.get("error") or "")[:MAX_CMD_OUTPUT_CHARS],
                "language": "javascript",
                "diagnostics": [],
                "elapsed_ms": run_res.get("elapsed_ms", round((time.perf_counter() - t0) * 1000, 1)),
            }

        if cmd in ("python", "python3", "py") and len(args) >= 2 and args[0] == "-c":
            from code_verifier import run_code_snippet
            inline_py = args[1]
            run_res = run_code_snippet("python", inline_py, cwd=self.root_dir, env=self._safe_subprocess_env())
            return {
                "ok": bool(run_res.get("ok")),
                "output": (run_res.get("output") or "")[:MAX_CMD_OUTPUT_CHARS],
                "error": (run_res.get("error") or "")[:MAX_CMD_OUTPUT_CHARS],
                "language": "python",
                "diagnostics": [],
                "elapsed_ms": run_res.get("elapsed_ms", round((time.perf_counter() - t0) * 1000, 1)),
            }

        # Inline SQL so'rovi: `sql "SELECT ..."` (fayl nomi emas, bevosita SQL ifoda berilganda)
        if cmd in ("sql", "sqlite") and args:
            joined_sql = " ".join(args).strip()
            if re.match(r"^(?:SELECT|WITH|PRAGMA|CREATE|INSERT|UPDATE|DELETE|EXPLAIN|VALUES)\b", joined_sql, re.IGNORECASE):
                from code_verifier import run_sql_snippet
                sql_res = run_sql_snippet(joined_sql, timeout_sec=2.5)
                return {
                    "ok": bool(sql_res.get("ok")),
                    "output": (sql_res.get("output") or "")[:MAX_CMD_OUTPUT_CHARS],
                    "error": (sql_res.get("error") or "")[:MAX_CMD_OUTPUT_CHARS],
                    "language": "sql",
                    "diagnostics": [],
                    "elapsed_ms": sql_res.get("elapsed_ms", round((time.perf_counter() - t0) * 1000, 1)),
                }

        if cmd in ("npm", "pip", "pip3", "yarn", "pnpm"):
            sub = args[0].lower() if args else ""
            if sub in ("install", "i", "add", "update", "uninstall", "remove"):
                pkg_hint = args[1] if len(args) > 1 else "<paket>"
                return {
                    "ok": False,
                    "output": (
                        f"Izolyatsiyalangan Sandboxda tashqi paket o'rnatish (`{cmd} {sub} {pkg_hint}`) o'chirilgan.\n"
                        "Web preview uchun brauzer ES modul CDN'dan foydalaning:\n"
                        f"  import mod from 'https://esm.sh/{pkg_hint}';\n"
                        "Yoki loyihada sof JS / TypeScript / Python standart kutubxonalaridan foydalaning (`deps` orqali ko'ring)."
                    ),
                    "error": f"Sandbox rejimida `{cmd} {sub}` qo'llab-quvvatlanmaydi.",
                    "diagnostics": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                }

        if cmd in ("npm", "pip", "pip3", "yarn", "pnpm", "apt", "sudo", "rm", "mv", "cp", "chmod", "curl", "wget"):
            return {
                "ok": False,
                "output": "",
                "error": (
                    f"Sandbox izolyatsiyasi: '{cmd}' tizim/host muhitini o'zgartirishi mumkinligi sababli ruxsat etilmagan. "
                    "Mavjud buyruqlar: check, status, run, test, grep, head, tail, wc, deps, pip list, ls, cat, help."
                ),
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if cmd == "test" or (cmd == "node" and args and args[0] == "--test") or (
            cmd in ("python", "python3", "py") and len(args) >= 2 and args[0] == "-m" and args[1] == "unittest"
        ):
            return self._exec_unit_tests(cmd, args, active_file, t0)

        if cmd in ("run", "node", "ts", "tsx", "python", "python3", "py", "sql", "sqlite", "validate"):
            # Harmless node/python CLI flaglarini o'tkazib yuborib, haqiqiy fayl nomini ajratamiz
            non_flag_args = [a for a in args if a and not a.startswith("-")]
            target_raw = non_flag_args[0] if non_flag_args else (active_file or "")
            if target_raw.startswith("./"):
                target_raw = target_raw[2:]

            def _find_primary_js_file() -> Optional[str]:
                js_exts = (".js", ".mjs", ".cjs")
                if active_file and active_file in self.files and active_file.lower().endswith(js_exts):
                    return active_file
                preferred_entries = (
                    "index.js", "app.js", "main.js", "script.js", "server.js",
                    "src/index.js", "src/app.js", "src/main.js", "src/script.js",
                )
                for cand in preferred_entries:
                    if cand in self.files:
                        return cand
                all_js = [k for k in sorted(self.files.keys()) if k.lower().endswith(js_exts)]
                non_test_js = [k for k in all_js if not k.lower().endswith((".test.js", ".spec.js", ".test.mjs"))]
                if non_test_js:
                    return non_test_js[0]
                return all_js[0] if all_js else None

            if not target_raw:
                if cmd == "node":
                    target_raw = _find_primary_js_file() or ""
                if not target_raw:
                    runnable = [
                        k for k in sorted(self.files.keys())
                        if k.lower().endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".py", ".sql", ".csv", ".json", ".yaml", ".yml", ".xml"))
                    ]
                    if runnable:
                        target_raw = runnable[0]
            if not target_raw:
                return {
                    "ok": False,
                    "output": "",
                    "error": "Ishga tushiriladigan fayl topilmadi (.js, .ts, .tsx, .py, .sql, .csv, .json, .yaml yoki .xml fayl yarating).",
                    "diagnostics": [],
                    "elapsed_ms": 0.0,
                }
            norm, abs_path, err = self.resolve_safe_path(target_raw)
            auto_fallback_note = ""
            if err or not norm or not abs_path or norm not in self.files:
                wants_js_fallback = (
                    cmd == "node"
                    or (cmd == "run" and target_raw.lower().endswith((".js", ".mjs", ".cjs")))
                )
                fallback_js = _find_primary_js_file() if wants_js_fallback else None
                if fallback_js:
                    fb_norm, fb_abs, fb_err = self.resolve_safe_path(fallback_js)
                    if not fb_err and fb_norm and fb_abs and fb_norm in self.files:
                        auto_fallback_note = f"[Avto-tanlandi: '{target_raw}' topilmadi, asosiy '{fb_norm}' ishga tushirildi]\n"
                        norm, abs_path, err = fb_norm, fb_abs, None

            if err or not norm or not abs_path or norm not in self.files:
                avail_files = ", ".join(sorted(self.files.keys())[:8])
                hint_avail = f" Mavjud fayllar: {avail_files}" if avail_files else ""
                return {
                    "ok": False,
                    "output": "",
                    "error": (err or f"Fayl loyihada topilmadi: {target_raw}") + hint_avail,
                    "diagnostics": [],
                    "elapsed_ms": 0.0,
                }
            low = norm.lower()
            code_body = self.files.get(norm, "")
            if cmd in ("sql", "sqlite") or low.endswith(".sql"):
                from code_verifier import run_sql_snippet
                sql_res = run_sql_snippet(code_body, timeout_sec=2.5)
                return {
                    "ok": bool(sql_res.get("ok")),
                    "output": (sql_res.get("output") or "")[:MAX_CMD_OUTPUT_CHARS],
                    "error": (sql_res.get("error") or "")[:MAX_CMD_OUTPUT_CHARS],
                    "file": norm,
                    "language": "sql",
                    "diagnostics": [],
                    "elapsed_ms": sql_res.get("elapsed_ms", round((time.perf_counter() - t0) * 1000, 1)),
                }
            if low.endswith((".csv", ".json", ".xml", ".yaml", ".yml")):
                return self._inspect_data_file(norm, code_body, t0)
            if cmd in ("python", "python3", "py") or low.endswith(".py"):
                return self._exec_python_sandbox(norm, abs_path, t0)
            if cmd in ("ts", "tsx") or low.endswith((".ts", ".tsx")):
                from code_verifier import run_code_snippet
                run_res = run_code_snippet("typescript", code_body, cwd=self.root_dir, env=self._safe_subprocess_env())
                return {
                    "ok": bool(run_res.get("ok")),
                    "output": (run_res.get("output") or ("(TypeScript xatosiz bajarildi)" if run_res.get("ok") else ""))[:MAX_CMD_OUTPUT_CHARS],
                    "error": (run_res.get("error") or "")[:MAX_CMD_OUTPUT_CHARS],
                    "file": norm,
                    "language": "typescript",
                    "diagnostics": [],
                    "elapsed_ms": run_res.get("elapsed_ms", round((time.perf_counter() - t0) * 1000, 1)),
                }
            node_res = self._exec_node_sandbox(norm, abs_path, code_body, t0)
            if auto_fallback_note:
                node_res["output"] = (auto_fallback_note + (node_res.get("output") or "")).strip()[:MAX_CMD_OUTPUT_CHARS]
                node_res["resolved_from"] = target_raw
            return node_res

        return {
            "ok": False,
            "output": "",
            "error": f"Noma'lum yoki ruxsat etilmagan sandbox buyrug'i: '{cmd}'. Mavjud buyruqlar uchun 'help' yozing.",
            "diagnostics": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _inspect_data_file(self, norm: str, body: str, t0: float) -> Dict[str, Any]:
        """JSON, CSV, XML va YAML fayllarni validatsiya qilib ixcham tahlil/jadval chiqaradi."""
        low = norm.lower()
        try:
            if low.endswith(".json"):
                parsed = json.loads(body)
                if isinstance(parsed, list):
                    summary = f"JSON massiv: {len(parsed)} ta element."
                    if parsed and isinstance(parsed[0], dict):
                        summary += f" Kalitlar: {', '.join(list(parsed[0].keys())[:10])}"
                elif isinstance(parsed, dict):
                    summary = f"JSON obyekt: {len(parsed)} ta kalit ({', '.join(list(parsed.keys())[:12])})."
                else:
                    summary = f"JSON qiymat ({type(parsed).__name__}): {str(parsed)[:120]}"
                return {"ok": True, "output": summary, "error": "", "file": norm, "language": "json", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
            if low.endswith(".csv"):
                import csv as _csv
                import io as _io
                rows = list(_csv.reader(_io.StringIO(body)))
                if not rows:
                    return {"ok": True, "output": "CSV fayl bo'sh.", "error": "", "file": norm, "language": "csv", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
                cols = rows[0]
                preview_rows = rows[1:11]
                out_lines = [f"CSV: {len(cols)} ustun, {max(0, len(rows) - 1)} qator ma'lumot."]
                out_lines.append("| " + " | ".join(c[:24] for c in cols) + " |")
                out_lines.append("| " + " | ".join("---" for _ in cols) + " |")
                for pr in preview_rows:
                    padded = (pr + [""] * len(cols))[:len(cols)]
                    out_lines.append("| " + " | ".join(c[:32] for c in padded) + " |")
                return {"ok": True, "output": "\n".join(out_lines)[:MAX_CMD_OUTPUT_CHARS], "error": "", "file": norm, "language": "csv", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
            if low.endswith(".xml"):
                if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", body, re.IGNORECASE):
                    return {"ok": False, "output": "", "error": f"{norm}: XML DOCTYPE/ENTITY deklaratsiyalari xavfsizlik sababli rad etildi.", "file": norm, "language": "xml", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
                import xml.etree.ElementTree as _ET
                root = _ET.fromstring(body)
                return {"ok": True, "output": f"XML yaroqli: ildiz teg <{root.tag}>, {len(list(root))} ta bola element.", "error": "", "file": norm, "language": "xml", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
            if low.endswith((".yaml", ".yml")):
                lines = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                keys = [ln.split(":", 1)[0].strip() for ln in lines if ":" in ln and not ln.startswith(" ")]
                return {"ok": True, "output": f"YAML fayl: {len(lines)} faol qator. Asosiy kalitlar: {', '.join(keys[:12]) or '(aniqlanmadi)'}.", "error": "", "file": norm, "language": "yaml", "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as exc:
            return {"ok": False, "output": "", "error": f"{norm} format xatosi: {exc}", "file": norm, "language": low.rsplit(".", 1)[-1], "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return {"ok": True, "output": f"{norm} o'qildi ({len(body.splitlines())} qator).", "error": "", "file": norm, "diagnostics": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def _exec_unit_tests(self, cmd: str, args: List[str], active_file: Optional[str], t0: float) -> Dict[str, Any]:
        """Loyiha ichidagi JS (`node:test`) yoki Python (`unittest`) testlarini qat'iy izolyatsiyalangan sandboxda ishga tushiradi."""
        from sandbox_guard import build_confined_node_cmd, build_confined_python_cmd

        target_arg = ""
        if cmd == "test" and args:
            target_arg = args[0]
        elif cmd == "node" and len(args) >= 2:
            target_arg = args[1]
        elif cmd in ("python", "python3", "py") and len(args) >= 3:
            target_arg = args[2]

        # Test faylini aniqlash
        py_tests = [k for k in sorted(self.files.keys()) if k.lower().endswith(".py") and ("test" in os.path.basename(k).lower())]
        js_tests = [k for k in sorted(self.files.keys()) if k.lower().endswith((".test.js", ".spec.js", ".test.mjs"))]

        run_py = cmd in ("python", "python3", "py")
        argv_list: List[List[str]] = []
        if target_arg:
            norm, abs_path, err = self.resolve_safe_path(target_arg)
            if err or not norm or not abs_path or norm not in self.files:
                return {"ok": False, "output": "", "error": err or f"Test fayli topilmadi: {target_arg}", "diagnostics": [], "elapsed_ms": 0.0}
            if norm.lower().endswith(".py"):
                run_py = True
                argv_list.append(build_confined_python_cmd(self.root_dir, abs_path, mode="unittest"))
            else:
                node_bin = shutil.which("node")
                if not node_bin:
                    return {"ok": False, "output": "", "error": "Node.js topilmadi.", "diagnostics": [], "elapsed_ms": 0.0}
                argv_list.append(build_confined_node_cmd(node_bin, self.root_dir, abs_path))
        elif run_py or (py_tests and not js_tests):
            if not py_tests:
                return {"ok": False, "output": "", "error": "Loyihada Python test fayli (test_*.py) topilmadi.", "diagnostics": [], "elapsed_ms": 0.0}
            run_py = True
            argv_list.append(build_confined_python_cmd(self.root_dir, "__discover__", mode="unittest"))
        elif js_tests:
            node_bin = shutil.which("node")
            if not node_bin:
                return {"ok": False, "output": "", "error": "Node.js topilmadi.", "diagnostics": [], "elapsed_ms": 0.0}
            for t_rel in js_tests[:10]:
                argv_list.append(build_confined_node_cmd(node_bin, self.root_dir, os.path.join(self.root_dir, t_rel)))
        else:
            return {"ok": False, "output": "", "error": "Loyihada test fayli topilmadi (*.test.js yoki test_*.py yarating).", "diagnostics": [], "elapsed_ms": 0.0}

        overall_rc = 0
        out_chunks: List[str] = []
        err_chunks: List[str] = []
        for argv in argv_list:
            rc, out_raw, err_raw, timed_out, cancelled = self._run_subprocess_cancellable(
                argv,
                timeout_sec=CMD_TIMEOUT_SECONDS,
            )
            if cancelled:
                return {
                    "ok": False,
                    "output": "",
                    "error": "Test ijrosi foydalanuvchi tomonidan to'xtatildi.",
                    "cancelled": True,
                    "language": "python" if run_py else "javascript",
                    "diagnostics": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            if timed_out:
                return {
                    "ok": False,
                    "output": "",
                    "error": f"Testlar vaqt chegarasidan ({CMD_TIMEOUT_SECONDS}s) oshdi.",
                    "diagnostics": [],
                    "elapsed_ms": CMD_TIMEOUT_SECONDS * 1000,
                }
            if out_raw.strip():
                out_chunks.append(out_raw.strip())
            if err_raw.strip():
                err_chunks.append(err_raw.strip())
            if rc != 0:
                overall_rc = rc

        stdout = "\n".join(out_chunks)[:MAX_CMD_OUTPUT_CHARS]
        stderr = "\n".join(err_chunks)[:MAX_CMD_OUTPUT_CHARS]
        combined = "\n".join(x for x in (stdout, stderr) if x).replace(self.root_dir + os.sep, "").replace(self.root_dir, "")
        return {
            "ok": overall_rc == 0,
            "output": combined or ("Barcha testlar muvaffaqiyatli o'tdi." if overall_rc == 0 else ""),
            "error": combined if overall_rc != 0 else "",
            "language": "python" if run_py else "javascript",
            "diagnostics": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _exec_node_sandbox(self, norm: str, abs_path: str, code_body: str, t0: float) -> Dict[str, Any]:
        from sandbox_guard import build_confined_node_cmd

        node_bin = shutil.which("node")
        if not node_bin:
            return {"ok": False, "output": "", "error": "Node.js topilmadi.", "diagnostics": [], "elapsed_ms": 0.0}
        # Izohlar va satr literallarini tozalab tekshirish (masalan `// window size` xato brauzer kodi deb olinmasin!)
        code_no_comments_or_strings = re.sub(
            r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|/\*[\s\S]*?\*/|//[^\n]*)',
            " ",
            code_body or "",
        )
        looks_like_browser_dom = bool(
            re.search(r"\b(?:document|window|localStorage|sessionStorage|HTMLElement)\b", code_no_comments_or_strings)
        )
        cmd_argv = (
            [node_bin, "--check", abs_path]
            if looks_like_browser_dom
            else build_confined_node_cmd(node_bin, self.root_dir, abs_path)
        )
        rc, out_raw, err_raw, timed_out, cancelled = self._run_subprocess_cancellable(
            cmd_argv,
            timeout_sec=CMD_TIMEOUT_SECONDS,
        )
        if cancelled:
            return {
                "ok": False,
                "output": "",
                "error": "Node ijrosi foydalanuvchi tomonidan to'xtatildi.",
                "cancelled": True,
                "file": norm,
                "language": "javascript",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        if timed_out:
            return {
                "ok": False,
                "output": "",
                "error": f"Vaqt chegarasi ({CMD_TIMEOUT_SECONDS}s) oshib ketdi (cheksiz sikl bo'lishi mumkin).",
                "file": norm,
                "language": "javascript",
                "diagnostics": [],
                "elapsed_ms": CMD_TIMEOUT_SECONDS * 1000,
            }
        stdout = out_raw.strip()[:MAX_CMD_OUTPUT_CHARS]
        stderr = err_raw.strip()[:MAX_CMD_OUTPUT_CHARS]
        # Host mutlaq yo'lini yashirib, faqat nisbiy loyiha yo'lini ko'rsatamiz
        stdout = stdout.replace(self.root_dir + os.sep, "").replace(self.root_dir, "")
        stderr = stderr.replace(self.root_dir + os.sep, "").replace(self.root_dir, "")
        if rc == 0:
            msg = stdout or (
                f"{norm}: Brauzer DOM fayli — Node V8 sintaksis tekshiruvidan xatosiz o'tdi."
                if looks_like_browser_dom
                else "(Kod xatosiz bajarildi, chiqish bo'sh)"
            )
            return {
                "ok": True,
                "output": msg,
                "error": "",
                "file": norm,
                "language": "javascript",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        return {
            "ok": False,
            "output": stdout,
            "error": stderr or "Node V8 ijro xatosi",
            "file": norm,
            "language": "javascript",
            "diagnostics": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _exec_python_sandbox(self, norm: str, abs_path: str, t0: float) -> Dict[str, Any]:
        from sandbox_guard import build_confined_python_cmd

        # Isolated mode (-I) + C-level sys.addaudithook confinement
        rc, out_raw, err_raw, timed_out, cancelled = self._run_subprocess_cancellable(
            build_confined_python_cmd(self.root_dir, abs_path, mode="script"),
            timeout_sec=CMD_TIMEOUT_SECONDS,
        )
        if cancelled:
            return {
                "ok": False,
                "output": "",
                "error": "Python ijrosi foydalanuvchi tomonidan to'xtatildi.",
                "cancelled": True,
                "file": norm,
                "language": "python",
                "diagnostics": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        if timed_out:
            return {
                "ok": False,
                "output": "",
                "error": f"Python ijrosi vaqt chegarasidan ({CMD_TIMEOUT_SECONDS}s) oshdi.",
                "file": norm,
                "language": "python",
                "diagnostics": [],
                "elapsed_ms": CMD_TIMEOUT_SECONDS * 1000,
            }
        stdout = out_raw.strip()[:MAX_CMD_OUTPUT_CHARS]
        stderr = err_raw.strip()[:MAX_CMD_OUTPUT_CHARS]
        stdout = stdout.replace(self.root_dir + os.sep, "").replace(self.root_dir, "")
        stderr = stderr.replace(self.root_dir + os.sep, "").replace(self.root_dir, "")
        return {
            "ok": rc == 0,
            "output": stdout or ("(Python kodi xatosiz bajarildi)" if rc == 0 else ""),
            "error": stderr if rc != 0 else "",
            "file": norm,
            "language": "python",
            "diagnostics": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


# ==============================================================================
# YENGIL KOD SINTAKSISI VA KIBERXAVFSIZLIK AUDITI (Core Freeze)
# Oddiy matnli suhbatlarga 0 ta'sir (<0.02 ms chiqish); faqat Python/JS kod yoki
# kod auditi so'rovlarida ishlaydi (`ast.parse`, `node --check` va xavfsizlik linti).
# ==============================================================================
_AUDIT_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n([\s\S]*?)```")
_AUDIT_USER_INTENT_RE = re.compile(
    r"\b(?:kod\s+audit\w*|xavfsizlik\s+audit\w*|security\s+audit|zaiflik\w*|xavfsiz\w*\s+tekshir\w*)\b",
    re.IGNORECASE,
)
_AUDIT_TEACHING_BAD_BEFORE_RE = re.compile(
    r"(?:zaif\s+misol|xato\s+misol|noto'?g'?ri|vulnerable|insecure|bad\s+example|yomon\s+misol)\s*[:\-–—]?\s*$",
    re.IGNORECASE,
)
_AUDIT_SQL_EXEC_FSTR_RE = re.compile(
    r"\b(?:execute|executemany|query)\s*\(\s*f[\"'][^\"']*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^\"']*\{",
    re.IGNORECASE,
)
_AUDIT_SQL_CONCAT_OR_FMT_RE = re.compile(
    r"\b(?:execute|executemany|query)\s*\([^\n;]*(?:"
    r"[\"'][^\"']*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^\"']*[\"']\s*(?:\+|%|\.format\s*\()"
    r"|`[^`]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^`]*\$\{"
    r")",
    re.IGNORECASE,
)
_AUDIT_EVAL_EXEC_RE = re.compile(
    r"(?<!\.)(?<!literal_)\b(?:eval|exec)\s*\(|\bnew\s+Function\s*\(",
)
_AUDIT_KNOWN_SECRET_PREFIX_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{25,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)
_AUDIT_SECRET_ASSIGN_RE = re.compile(
    r"\b(?:api[_-]?key|secret[_-]?key|db[_-]?password|password|passwd|private[_-]?key|access[_-]?token)\s*[:=]\s*[\"']([^\"']{6,})[\"']",
    re.IGNORECASE,
)
_AUDIT_PLACEHOLDER_SECRET_RE = re.compile(
    r"^(?:your[_-]|my[_-]|change[_-]?me|example|sample|placeholder|test|dummy|fake|xxx+|\*{3,}|<[^>]+>|\$\{)",
    re.IGNORECASE,
)
_AUDIT_INNER_HTML_RE = re.compile(
    r"(?:\.(?:innerHTML|outerHTML)\s*\+?=|\bdocument\.write\s*\()\s*(?![\"']\s*[\"']\s*[;\n])",
    re.IGNORECASE,
)


def _strip_comments_for_security_lint(code: str, lang: str) -> str:
    if lang in ("py", "python"):
        return re.sub(r"(?m)^\s*#.*$", "", code or "")
    cleaned = re.sub(r"/\*[\s\S]*?\*/", " ", code or "")
    return re.sub(r"(?m)^\s*//.*$", "", cleaned)


def _check_js_syntax_lightweight(code: str) -> Optional[str]:
    node_bin = shutil.which("node")
    if not node_bin:
        return None
    if re.search(r"<[A-Za-z][A-Za-z0-9]*[\s>]", code or "") and "return" in (code or ""):
        # JSX/TSX komponentlarini oddiy node --check bilan xato deb belgilamaymiz
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="murod_js_chk_") as tmpdir:
            js_path = os.path.join(tmpdir, "check.js")
            with open(js_path, "w", encoding="utf-8") as f:
                f.write(code)
            proc = subprocess.run(
                [node_bin, "--check", js_path],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0:
                err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
                detail = next((ln for ln in err_lines if "SyntaxError" in ln), err_lines[-1] if err_lines else "SyntaxError")
                detail = detail.replace(js_path, "script.js")[:140]
                return f"JavaScript sintaksis xatosi: {detail}"
    except Exception:
        return None
    return None


def audit_code_blocks_lightweight(
    reply_text: str,
    user_prompt: str = "",
) -> Dict[str, Any]:
    """
    Model yozgan Python/JS kod bloklarida (yoki foydalanuvchi kod auditi so'raganda) tezkor
    sintaksis (`ast.parse` / `node --check`) va xavfsizlik lint (SQLi, `eval`/`exec`,
    ochiq API kalit/parol, xavfli `innerHTML`) tekshiruvini bajaradi.
    Oddiy matnli suhbatlarda darhol bo'sh qaytadi (0 qo'shimcha yuk).
    """
    raw_reply = reply_text or ""
    raw_prompt = user_prompt or ""
    has_reply_fence = "```" in raw_reply
    is_audit_req = bool(_AUDIT_USER_INTENT_RE.search(raw_prompt))
    has_prompt_fence = "```" in raw_prompt

    if not has_reply_fence and not (is_audit_req and has_prompt_fence):
        return {
            "checked": False,
            "syntax_errors": [],
            "security_warnings": [],
            "note_markdown": "",
        }

    # <think> bloklarini chiqarib tashlab faqat yakuniy javob kodlarini tekshiramiz
    visible_reply = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw_reply, flags=re.IGNORECASE)
    blocks_to_scan: List[Tuple[str, str, bool]] = []  # (lang, code, from_user)

    has_safe_counterpart = bool(
        re.search(r"(?:xavfsiz\s+yechim|to'?g'?ri\s+variant|secure\s+version|tuzatilgan)", visible_reply, re.IGNORECASE)
    )
    for m in _AUDIT_FENCED_BLOCK_RE.finditer(visible_reply):
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2) or ""
        if not code.strip():
            continue
        before_ctx = visible_reply[max(0, m.start() - 90): m.start()].strip()
        if has_safe_counterpart and _AUDIT_TEACHING_BAD_BEFORE_RE.search(before_ctx):
            # Model ataylab "Zaif misol" + "Xavfsiz yechim" darsligi yozgan bo'lsa yolg'on ogohlantirish chiqarmaymiz
            continue
        blocks_to_scan.append((lang, code, False))

    if is_audit_req and has_prompt_fence:
        for m in _AUDIT_FENCED_BLOCK_RE.finditer(raw_prompt):
            lang = (m.group(1) or "").strip().lower()
            code = m.group(2) or ""
            if code.strip():
                blocks_to_scan.append((lang, code, True))

    syntax_errors: List[str] = []
    security_warnings: List[str] = []
    seen_sec_keys: set[str] = set()
    checked_any = False

    def _add_sec(key: str, msg: str) -> None:
        if key not in seen_sec_keys:
            seen_sec_keys.add(key)
            security_warnings.append(msg)

    for lang, code, from_user in blocks_to_scan:
        is_py = lang in ("py", "python")
        is_js = lang in ("js", "javascript", "mjs", "cjs")
        is_ts_or_html = lang in ("ts", "tsx", "jsx", "html", "htm")
        if not (is_py or is_js or is_ts_or_html):
            continue
        checked_any = True

        # 1. Sintaksis tekshiruvi (faqat model yozgan Python/JS bloklari uchun)
        if not from_user:
            if is_py:
                try:
                    ast.parse(code)
                except SyntaxError as exc:
                    ln = f"{exc.lineno}-qator: " if exc.lineno else ""
                    err_msg = f"Python sintaksis xatosi ({ln}{exc.msg})"
                    if err_msg not in syntax_errors:
                        syntax_errors.append(err_msg)
            elif is_js:
                js_err = _check_js_syntax_lightweight(code)
                if js_err and js_err not in syntax_errors:
                    syntax_errors.append(js_err)

        # 2. Yengil kiberxavfsizlik linti
        lint_src = _strip_comments_for_security_lint(code, "py" if is_py else "js")

        if _AUDIT_SQL_EXEC_FSTR_RE.search(lint_src) or _AUDIT_SQL_CONCAT_OR_FMT_RE.search(lint_src):
            _add_sec(
                "sqli",
                "SQL Injection xavfi: SQL so'rovida satr formatlash/ulashish o'rniga parametrlangan so'rov (`?` / `:param`) ishlating.",
            )

        if _AUDIT_EVAL_EXEC_RE.search(lint_src):
            _add_sec(
                "eval_exec",
                "Dinamik kod bajarish xavfi (`eval`/`exec`/`new Function`): foydalanuvchi kiritmasini bevosita bajarmang (`json.loads` yoki `ast.literal_eval` ishlating).",
            )

        has_secret = bool(_AUDIT_KNOWN_SECRET_PREFIX_RE.search(lint_src))
        if not has_secret:
            for sm in _AUDIT_SECRET_ASSIGN_RE.finditer(lint_src):
                val = (sm.group(1) or "").strip()
                if val and not _AUDIT_PLACEHOLDER_SECRET_RE.search(val):
                    has_secret = True
                    break
        if has_secret:
            _add_sec(
                "hardcoded_secret",
                "Ochiq API kalit yoki parol aniqlandi: maxfiy kalitlarni kodga yozmay, muhit o'zgaruvchilari (`os.environ` / `process.env`) orqali oling.",
            )

        if (is_js or is_ts_or_html) and _AUDIT_INNER_HTML_RE.search(lint_src):
            _add_sec(
                "inner_html",
                "XSS xavfi (`innerHTML`/`document.write`): foydalanuvchi matnini chiqarishda `textContent` yoki DOM yaratish (`createElement`) dan foydalaning.",
            )

    note_markdown = ""
    if syntax_errors or security_warnings:
        # Agar model javobida allaqachon xavfsizlik eslatmasi bor bo'lsa dublikat qo'shmaymiz
        if "xavfsizlik eslatmasi" not in visible_reply.lower():
            bullet_lines = [f"- **Sintaksis:** {e}" for e in syntax_errors[:2]]
            bullet_lines.extend(f"- {w}" for w in security_warnings[:4])
            note_markdown = "\n\n---\n**Xavfsizlik eslatmasi:**\n" + "\n".join(bullet_lines)

    return {
        "checked": checked_any,
        "syntax_errors": syntax_errors,
        "security_warnings": security_warnings,
        "note_markdown": note_markdown,
    }
