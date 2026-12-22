"""
Defense-in-Depth Sandbox Confinement Helpers (Python Audit Hook + Node --permission Guard).
Shared by `backend/sandbox.py` and `backend/code_verifier.py` to ensure untrusted workspace
and snippet code cannot read/write host files, spawn OS commands, or open network sockets.
"""
import functools
import os
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple


PYTHON_AUDIT_BOOTSTRAP = r'''
import os
import runpy
import sys
import unittest

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 7))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
except Exception:
    pass


def _main() -> None:
    if len(sys.argv) < 4:
        sys.stderr.write("Sandbox bootstrap error: missing arguments\n")
        sys.exit(2)

    sandbox_root = os.path.realpath(sys.argv[1])
    mode = sys.argv[2]
    target = sys.argv[3]
    extra_args = sys.argv[4:]

    # Build read-only stdlib/venv prefixes strictly excluding the application source/DB tree.
    raw_ro_prefixes = [
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        os.path.dirname(os.__file__),
        os.path.join(sys.prefix, "DLLs"),
        os.path.join(sys.base_prefix, "DLLs"),
        "/usr/lib/python3",
        "/usr/lib/python3.10",
        "/usr/lib/python3.11",
        "/usr/lib/python3.12",
        "/usr/lib/python3.13",
        "/usr/local/lib/python3",
        "/usr/local/lib/python3.10",
        "/usr/local/lib/python3.11",
        "/usr/local/lib/python3.12",
        "/usr/local/lib/python3.13",
    ]
    ro_prefixes = []
    for p in raw_ro_prefixes:
        if not p:
            continue
        try:
            rp = os.path.realpath(p)
        except Exception:
            continue
        if rp in ("/", "/etc", "/tmp", "/var", "/home", "/root", "/app", "/app/applet"):
            continue
        if os.name == "nt" and len(rp) <= 3 and rp.endswith(":\\"):
            continue
        if rp not in ro_prefixes:
            ro_prefixes.append(rp)
    ro_prefixes_tuple = tuple(ro_prefixes)

    safe_devices = {"/dev/null", "/dev/urandom", "/dev/zero", "nul"}

    def _is_under(path_str: str, root: str) -> bool:
        p_norm = os.path.normcase(path_str)
        r_norm = os.path.normcase(root)
        return p_norm == r_norm or p_norm.startswith(r_norm + os.sep)

    def _resolve_path(raw_path) -> str:
        if raw_path is None or raw_path == "":
            return os.path.realpath(os.getcwd())
        if isinstance(raw_path, bytes):
            raw_path = os.fsdecode(raw_path)
        else:
            raw_path = os.fspath(raw_path)
        if not os.path.isabs(raw_path):
            raw_path = os.path.join(os.getcwd(), raw_path)
        return os.path.realpath(raw_path)

    def _is_read_allowed(resolved: str) -> bool:
        if resolved in safe_devices or resolved.lower() in safe_devices:
            return True
        if _is_under(resolved, sandbox_root):
            return True
        # Never allow reading app backend DBs or .env even if someone symlinks into venv
        low = resolved.replace("\\", "/").lower()
        if "/backend/" in low or low.endswith(".env") or low.endswith(".db") or low.endswith(".sqlite"):
            return False
        for pref in ro_prefixes_tuple:
            if _is_under(resolved, pref):
                return True
        return False

    def _is_write_allowed(resolved: str) -> bool:
        return _is_under(resolved, sandbox_root)

    blocked_events = {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.kill",
        "os.symlink",
        "os.link",
        "pty.spawn",
        "ctypes.dlopen",
        "ctypes.dlsym",
        "ctypes.call_function",
        "fcntl.ioctl",
        "webbrowser.open",
        "syslog.openlog",
        "syslog.syslog",
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.getnameinfo",
        "socket.gethostbyname",
        "socket.sendto",
        "socket.sendmsg",
        "urllib.Request",
        "http.client.connect",
        "ftplib.connect",
        "smtplib.connect",
        "imaplib.open",
        "poplib.connect",
        "telnetlib.Telnet",
        "sqlite3.connect",
    }

    write_path_events = {
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.mkdir",
        "os.rename",
        "os.replace",
        "os.chmod",
        "os.chown",
        "os.truncate",
        "os.chdir",
        "shutil.rmtree",
        "shutil.copyfile",
        "shutil.chown",
    }

    read_dir_events = {
        "os.listdir",
        "os.scandir",
    }

    write_flags_mask = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_TRUNC", 512)
        | getattr(os, "O_APPEND", 1024)
    )

    def _audit_hook(event: str, args) -> None:
        if event in blocked_events:
            # Allow in-memory sqlite3 (:memory:) only
            if event == "sqlite3.connect" and args and str(args[0]) == ":memory:":
                return
            raise PermissionError(f"Sandbox xavfsizlik cheklovi: '{event}' ruxsat etilmaydi")

        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else ""
            flags_arg = args[2] if len(args) > 2 else 0
            if isinstance(path_arg, int):
                return
            try:
                raw_str = os.fsdecode(path_arg) if isinstance(path_arg, bytes) else os.fspath(path_arg)
            except Exception:
                raw_str = str(path_arg or "")
            if "\x00" in raw_str or raw_str.startswith("\\\\"):
                raise PermissionError("Sandbox xavfsizlik cheklovi: mutlaq yoki tashqi fayl yo'li taqiqlangan")
            if os.name != "nt" and (
                raw_str.startswith("\\")
                or (len(raw_str) >= 2 and raw_str[1] == ":" and raw_str[0].isalpha())
            ):
                raise PermissionError("Sandbox xavfsizlik cheklovi: mutlaq yoki tashqi fayl yo'li taqiqlangan")
            resolved = _resolve_path(path_arg)
            if ".." in raw_str.replace("\\", "/").split("/") and not _is_under(resolved, sandbox_root):
                raise PermissionError("Sandbox xavfsizlik cheklovi: sandboxdan tashqari fayl yo'li taqiqlangan")
            mode_str = str(mode_arg or "")
            is_write = any(c in mode_str for c in ("w", "a", "x", "+")) or bool(
                isinstance(flags_arg, int) and (flags_arg & write_flags_mask)
            )
            if is_write:
                if not _is_write_allowed(resolved):
                    raise PermissionError("Sandbox xavfsizlik cheklovi: faylga yozish taqiqlangan")
            else:
                if not _is_read_allowed(resolved):
                    raise PermissionError("Sandbox xavfsizlik cheklovi: sandboxdan tashqari faylni o'qish taqiqlangan")
            return

        if event in write_path_events:
            for item in args:
                if isinstance(item, (str, bytes, os.PathLike)):
                    resolved = _resolve_path(item)
                    if not _is_write_allowed(resolved):
                        raise PermissionError(f"Sandbox xavfsizlik cheklovi: '{event}' faqat loyiha papkasida ruxsat etiladi")
            return

        if event in read_dir_events:
            path_arg = args[0] if args else None
            resolved = _resolve_path(path_arg)
            if not _is_read_allowed(resolved):
                raise PermissionError(f"Sandbox xavfsizlik cheklovi: papkani ko'rish taqiqlangan")
            return

    os.chdir(sandbox_root)
    if sandbox_root not in sys.path:
        sys.path.insert(0, sandbox_root)

    sys.addaudithook(_audit_hook)

    if mode == "unittest":
        if target == "__discover__":
            argv = ["unittest", "discover", "-s", sandbox_root, "-p", "test*.py", "-v"]
        else:
            argv = ["unittest", target, "-v"] + list(extra_args)
        sys.argv = argv
        unittest.main(module=None, argv=argv, exit=True)
    else:
        target_real = os.path.realpath(target)
        if not _is_under(target_real, sandbox_root):
            raise PermissionError("Sandbox xavfsizlik cheklovi: skript yo'li sandboxdan tashqarida")
        sys.argv = [target_real] + list(extra_args)
        runpy.run_path(target_real, run_name="__main__")


if __name__ == "__main__":
    _main()
'''


NODE_ESM_HOOK_MJS = r'''
const BLOCKED_BASE_MODULES = new Set([
  "http",
  "https",
  "http2",
  "net",
  "tls",
  "dgram",
  "dns",
  "child_process",
  "cluster",
  "worker_threads",
  "inspector",
  "vm",
]);

function isBlockedModule(spec) {
  if (spec === null || spec === undefined) return false;
  let s = String(spec).trim().split(/[?#]/)[0].trim().toLowerCase();
  if (!s) return false;
  if (s.startsWith("node:")) s = s.slice(5);
  const base = s.split("/")[0];
  return BLOCKED_BASE_MODULES.has(base);
}

export async function resolve(specifier, context, nextResolve) {
  if (isBlockedModule(specifier)) {
    throw new Error("Sandbox xavfsizlik cheklovi: '" + String(specifier) + "' moduli ESM orqali taqiqlangan");
  }
  const resolved = await nextResolve(specifier, context);
  if (resolved && resolved.url && isBlockedModule(resolved.url)) {
    throw new Error("Sandbox xavfsizlik cheklovi: '" + String(resolved.url) + "' moduli ESM orqali taqiqlangan");
  }
  return resolved;
}

export async function load(url, context, nextLoad) {
  if (isBlockedModule(url)) {
    throw new Error("Sandbox xavfsizlik cheklovi: '" + String(url) + "' moduli ESM orqali taqiqlangan");
  }
  return nextLoad(url, context);
}
'''


NODE_NET_GUARD_CJS = r'''
"use strict";
const Module = require("module");
const path = require("path");
const { pathToFileURL } = require("url");

const BLOCKED_BASE_MODULES = new Set([
  "http",
  "https",
  "http2",
  "net",
  "tls",
  "dgram",
  "dns",
  "child_process",
  "cluster",
  "worker_threads",
  "inspector",
  "vm",
]);

const BLOCKED_INTERNAL_BINDINGS = new Set([
  "http_parser",
  "tcp_wrap",
  "udp_wrap",
  "tls_wrap",
  "cares_wrap",
  "process_wrap",
  "spawn_sync",
  "pipe_wrap",
  "js_stream",
  "worker",
  "inspector",
]);

function isBlockedModule(spec) {
  if (spec === null || spec === undefined) return false;
  let s = String(spec).trim().split(/[?#]/)[0].trim().toLowerCase();
  if (!s) return false;
  if (s.startsWith("node:")) s = s.slice(5);
  const base = s.split("/")[0];
  return BLOCKED_BASE_MODULES.has(base);
}

const origLoad = Module._load;
if (typeof origLoad !== "function") {
  throw new Error("Sandbox xavfsizlik cheklovi: Module._load topilmadi");
}

Object.defineProperty(Module, "_load", {
  value: function (request, parent, isMain) {
    const req = String(request || "").trim();
    if (isBlockedModule(req)) {
      throw new Error("Sandbox xavfsizlik cheklovi: '" + req + "' moduli taqiqlangan");
    }
    return origLoad.apply(this, arguments);
  },
  writable: false,
  configurable: false,
});

if (typeof process.getBuiltinModule === "function") {
  const origGetBuiltin = process.getBuiltinModule.bind(process);
  Object.defineProperty(process, "getBuiltinModule", {
    value: function (id) {
      const req = String(id || "").trim();
      if (isBlockedModule(req)) {
        throw new Error("Sandbox xavfsizlik cheklovi: '" + req + "' moduli taqiqlangan");
      }
      return origGetBuiltin(id);
    },
    writable: false,
    configurable: false,
  });
}

if (typeof process.binding === "function") {
  const origBinding = process.binding.bind(process);
  Object.defineProperty(process, "binding", {
    value: function (name) {
      const key = String(name || "").trim().toLowerCase();
      if (BLOCKED_INTERNAL_BINDINGS.has(key)) {
        throw new Error("Sandbox xavfsizlik cheklovi: process.binding('" + String(name) + "') taqiqlangan");
      }
      return origBinding(name);
    },
    writable: false,
    configurable: false,
  });
}

if (typeof process._linkedBinding === "function") {
  const origLinkedBinding = process._linkedBinding.bind(process);
  Object.defineProperty(process, "_linkedBinding", {
    value: function (name) {
      const key = String(name || "").trim().toLowerCase();
      if (BLOCKED_INTERNAL_BINDINGS.has(key)) {
        throw new Error("Sandbox xavfsizlik cheklovi: process._linkedBinding('" + String(name) + "') taqiqlangan");
      }
      return origLinkedBinding(name);
    },
    writable: false,
    configurable: false,
  });
}

if (typeof process.dlopen === "function") {
  Object.defineProperty(process, "dlopen", {
    value: function () {
      throw new Error("Sandbox xavfsizlik cheklovi: native addon (process.dlopen) taqiqlangan");
    },
    writable: false,
    configurable: false,
  });
}

Object.defineProperty(globalThis, "fetch", {
  value: function () {
    return Promise.reject(new Error("Sandbox xavfsizlik cheklovi: tarmoq so'rovlari (fetch) taqiqlangan"));
  },
  writable: false,
  configurable: false,
});

Object.defineProperty(globalThis, "WebSocket", {
  value: function () {
    throw new Error("Sandbox xavfsizlik cheklovi: WebSocket taqiqlangan");
  },
  writable: false,
  configurable: false,
});

// ESM static `import` va dynamic `import()` uchun majburiy (fail-closed) himoya hooki
let esmHookRegistered = false;
if (typeof Module.registerHooks === "function") {
  Module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (isBlockedModule(specifier)) {
        throw new Error("Sandbox xavfsizlik cheklovi: '" + String(specifier) + "' moduli ESM orqali taqiqlangan");
      }
      const resolved = nextResolve(specifier, context);
      if (resolved && resolved.url && isBlockedModule(resolved.url)) {
        throw new Error("Sandbox xavfsizlik cheklovi: '" + String(resolved.url) + "' moduli ESM orqali taqiqlangan");
      }
      return resolved;
    },
    load(url, context, nextLoad) {
      if (isBlockedModule(url)) {
        throw new Error("Sandbox xavfsizlik cheklovi: '" + String(url) + "' moduli ESM orqali taqiqlangan");
      }
      return nextLoad(url, context);
    },
  });
  esmHookRegistered = true;
} else if (typeof Module.register === "function") {
  const esmHookPath = path.join(__dirname, "node_esm_hook.mjs");
  Module.register(pathToFileURL(esmHookPath).href);
  esmHookRegistered = true;
}

if (!esmHookRegistered) {
  throw new Error("Sandbox xavfsizlik cheklovi: Node ESM himoya hooklarini o'rnatib bo'lmadi");
}

// Foydalanuvchi skriptlari qo'shimcha ESM hook yoki ichki loader worker ochishini to'samiz
if (typeof Module.register === "function") {
  Object.defineProperty(Module, "register", {
    value: function () {
      throw new Error("Sandbox xavfsizlik cheklovi: Module.register taqiqlangan");
    },
    writable: false,
    configurable: false,
  });
}
if (typeof Module.registerHooks === "function") {
  Object.defineProperty(Module, "registerHooks", {
    value: function () {
      throw new Error("Sandbox xavfsizlik cheklovi: Module.registerHooks taqiqlangan");
    },
    writable: false,
    configurable: false,
  });
}
'''


_GUARD_CACHE_DIR: Optional[str] = None
_PY_BOOTSTRAP_PATH: Optional[str] = None
_NODE_GUARD_PATH: Optional[str] = None
_NODE_ESM_HOOK_PATH: Optional[str] = None


def _ensure_guard_files() -> Tuple[str, str]:
    """
    Creates immutable read-only guard bootstrap files in a dedicated private temp directory
    outside any project workspace so untrusted code can never tamper with them.
    """
    global _GUARD_CACHE_DIR, _PY_BOOTSTRAP_PATH, _NODE_GUARD_PATH, _NODE_ESM_HOOK_PATH
    if (
        _GUARD_CACHE_DIR
        and _PY_BOOTSTRAP_PATH
        and _NODE_GUARD_PATH
        and _NODE_ESM_HOOK_PATH
        and os.path.isfile(_PY_BOOTSTRAP_PATH)
        and os.path.isfile(_NODE_GUARD_PATH)
        and os.path.isfile(_NODE_ESM_HOOK_PATH)
    ):
        return _PY_BOOTSTRAP_PATH, _NODE_GUARD_PATH

    if hasattr(os, "getuid"):
        user_tag = str(os.getuid())
    else:
        raw_user = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
        user_tag = "".join(c if (c.isalnum() or c in "_-") else "_" for c in raw_user)[:32] or "user"
    guard_dir = os.path.join(tempfile.gettempdir(), f"studio_sandbox_guards_{user_tag}")
    os.makedirs(guard_dir, mode=0o700, exist_ok=True)
    py_path = os.path.join(guard_dir, "py_audit_runner.py")
    node_path = os.path.join(guard_dir, "node_net_guard.cjs")
    esm_hook_path = os.path.join(guard_dir, "node_esm_hook.mjs")

    for fpath, content in (
        (py_path, PYTHON_AUDIT_BOOTSTRAP),
        (node_path, NODE_NET_GUARD_CJS),
        (esm_hook_path, NODE_ESM_HOOK_MJS),
    ):
        try:
            if os.path.exists(fpath):
                os.chmod(fpath, 0o600)
        except OSError:
            pass
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
        try:
            os.chmod(fpath, 0o444)
        except OSError:
            pass

    _GUARD_CACHE_DIR = guard_dir
    _PY_BOOTSTRAP_PATH = py_path
    _NODE_GUARD_PATH = node_path
    _NODE_ESM_HOOK_PATH = esm_hook_path
    return py_path, node_path


def _build_sanitized_node_probe_env() -> dict[str, str]:
    env_clean = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("NODE_")
    }
    if "PATH" in os.environ:
        env_clean["PATH"] = os.environ["PATH"]
    return env_clean


@functools.lru_cache(maxsize=2)
def get_node_permission_flag(node_bin: str = "node") -> Optional[str]:
    """
    Detects whether the installed Node.js binary supports `--permission` (Node 22.13+/23+)
    or `--experimental-permission` (Node 20-22.12).
    """
    resolved = shutil.which(node_bin) or node_bin
    probe_env = _build_sanitized_node_probe_env()
    for flag in ("--permission", "--experimental-permission"):
        try:
            proc = subprocess.run(
                [resolved, flag, "-e", ""],
                capture_output=True,
                text=True,
                timeout=2.0,
                env=probe_env,
            )
            if proc.returncode == 0:
                return flag
        except Exception:
            continue
    return None


@functools.lru_cache(maxsize=2)
def get_node_esm_hook_mode(node_bin: str = "node") -> str:
    """
    Aniqlaydi: Node.js binary qaysi ESM himoya hook API ni qo'llab-quvvatlaydi:
    - 'registerHooks' (Node 22.15+, sinxron, ichki worker talab qilmaydi — eng xavfsiz asosiy yo'l)
    - 'register' (Node 20.6-22.14, ichki loader worker ishlatadi)
    - 'none' (ESM hook yo'q — node_net_guard.cjs fail-closed tarzda rad etadi)
    """
    resolved = shutil.which(node_bin) or node_bin
    probe_env = _build_sanitized_node_probe_env()
    probe_js = (
        "const m = require('module');"
        "process.stdout.write("
        "typeof m.registerHooks === 'function' ? 'registerHooks' : "
        "(typeof m.register === 'function' ? 'register' : 'none')"
        ");"
    )
    try:
        proc = subprocess.run(
            [resolved, "-e", probe_js],
            capture_output=True,
            text=True,
            timeout=2.0,
            env=probe_env,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out in ("registerHooks", "register", "none"):
            return out
    except Exception:
        pass
    return "none"


def build_confined_python_cmd(
    sandbox_root: str,
    target_path: str,
    *,
    mode: str = "script",
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """
    Returns an argv list executing Python with `-I` + mandatory `sys.addaudithook` confinement.
    """
    py_bootstrap, _ = _ensure_guard_files()
    abs_root = os.path.realpath(sandbox_root)
    cmd = [sys.executable, "-I", py_bootstrap, abs_root, mode, target_path]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_confined_node_cmd(
    node_bin: str,
    sandbox_root: str,
    target_path: str,
    *,
    allow_write: bool = True,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """
    Returns an argv list executing Node.js with native `--permission` FS/child_process/worker
    confinement PLUS the CJS+ESM network/process preload guard.
    """
    _, node_guard = _ensure_guard_files()
    abs_root = os.path.realpath(sandbox_root)
    guard_real = os.path.realpath(node_guard)
    esm_hook_real = os.path.realpath(_NODE_ESM_HOOK_PATH or os.path.join(os.path.dirname(guard_real), "node_esm_hook.mjs"))
    perm_flag = get_node_permission_flag(node_bin)
    esm_mode = get_node_esm_hook_mode(node_bin)

    cmd = [node_bin]
    if perm_flag:
        cmd.extend([
            perm_flag,
            f"--allow-fs-read={abs_root}",
            f"--allow-fs-read={guard_real}",
            f"--allow-fs-read={esm_hook_real}",
        ])
        if allow_write:
            cmd.append(f"--allow-fs-write={abs_root}")
        # Node 22.15+ (registerHooks) da --allow-worker HECH QACHON berilmaydi.
        # Faqat eski Node (20.6-22.14) fallback yo'lida ichki Module.register() loader workeri
        # ishga tushishi uchun --allow-worker kerak; foydalanuvchi kodi uchun worker_threads,
        # worker binding va Module.register preload guard ichida qat'iy bloklangan.
        if esm_mode == "register":
            cmd.append("--allow-worker")
    cmd.extend(["--require", guard_real, target_path])
    if extra_args:
        cmd.extend(extra_args)
    return cmd
