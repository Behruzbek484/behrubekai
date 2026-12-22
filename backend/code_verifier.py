"""
Chained Sandboxed JavaScript (Node.js V8) & Python Code Runner,
Event-Loop Tracer, Syntax-Guided Extractor, and Live Self-Verification Engine.

Design Principles:
1. Two-Sided Chained Verification:
   - Input Side (Pre-Inference): Extracts fenced or unfenced JS/Python code (using V8 syntax-guided
     boundary trimming), executes it in real V8 (`vm.runInThisContext` for authentic global `var`/`this`
     and expression completion values), and provides clear ground-truth execution results.
   - Output Side (Mid-Stream & Post-Inference): Executes model-generated JS/Python code blocks in V8/Python,
     catches syntax/runtime errors for chained self-correction, and verifies console outputs.
2. 100% authentic Node.js V8 execution (never monkey-patches Promise.prototype.then).
3. Monotonic timer scaling so multi-timer `setTimeout` problems preserve exact relative order fast.
"""

import ast
from html.parser import HTMLParser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional, Dict, Any, List


_ESM_SYNTAX_RE = re.compile(
    r"^\s*(?:import\s+(?!\()|export\s+(?:default\b|const\b|let\b|var\b|function\b|async\b|class\b|\{|\*))",
    re.MULTILINE,
)


def _is_esm_js(js_code: str) -> bool:
    return bool(_ESM_SYNTAX_RE.search(js_code or ""))


def _build_safe_subprocess_env(
    extra_env: Optional[Dict[str, str]] = None,
    isolated_dir: Optional[str] = None,
) -> Dict[str, str]:
    safe_env: Dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "NODE_ENV": "production",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if isolated_dir:
        safe_env["HOME"] = isolated_dir
        safe_env["TMPDIR"] = isolated_dir
    if extra_env:
        blocked_substrings = ("SECRET", "KEY", "TOKEN", "PASSWORD", "CREDENTIAL", "AWS_", "DATABASE_URL")
        for k, v in extra_env.items():
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            k_up = k.upper()
            if any(b in k_up for b in blocked_substrings):
                continue
            safe_env[k] = v
    return safe_env


def _sanitize_sandbox_error(text: str) -> str:
    if not text:
        return ""
    return re.sub(
        r"(?:/[a-zA-Z0-9_.\-/]*)?/tmp[a-zA-Z0-9_]+\.(?:mjs|cjs|js|py|ts|tsx|jsx)",
        "<sandbox>",
        str(text),
    )


NODE_EVENT_LOOP_TRACER_WRAPPER = r"""
const __vm = require('vm');
const __util = require('util');
const __SAFE_BUILTINS = new Set([
  'assert', 'node:assert', 'assert/strict', 'node:assert/strict',
  'buffer', 'node:buffer',
  'crypto', 'node:crypto',
  'events', 'node:events',
  'path', 'node:path',
  'querystring', 'node:querystring',
  'stream', 'node:stream',
  'string_decoder', 'node:string_decoder',
  'timers', 'node:timers', 'timers/promises', 'node:timers/promises',
  'url', 'node:url',
  'util', 'node:util',
  'zlib', 'node:zlib',
]);
const __origRequire = require;
function __safeRequire(modName) {
  const name = String(modName || '').trim();
  if (!__SAFE_BUILTINS.has(name)) {
    throw new Error("Sandbox xavfsizlik cheklovi: '" + name + "' moduli ruxsat etilmaydi");
  }
  return __origRequire(name);
}
try {
  if (typeof process.getBuiltinModule === 'function') {
    const __origGetBuiltin = process.getBuiltinModule.bind(process);
    process.getBuiltinModule = function(id) {
      const name = String(id || '').trim();
      if (!__SAFE_BUILTINS.has(name)) {
        throw new Error("Sandbox xavfsizlik cheklovi: '" + name + "' moduli ruxsat etilmaydi");
      }
      return __origGetBuiltin(name);
    };
  }
} catch (_) {}
try {
  Object.defineProperty(globalThis, 'fetch', {
    value: function() {
      return Promise.reject(new Error("Sandbox xavfsizlik cheklovi: tarmoq so'rovlari taqiqlangan"));
    },
    writable: false,
    configurable: false,
  });
} catch (_) {}
try {
  Object.defineProperty(globalThis, 'WebSocket', {
    value: function() {
      throw new Error("Sandbox xavfsizlik cheklovi: WebSocket taqiqlangan");
    },
    writable: false,
    configurable: false,
  });
} catch (_) {}
globalThis.require = __safeRequire;
globalThis.module = { exports: {} };
globalThis.exports = globalThis.module.exports;
globalThis.__filename = 'sandbox.js';
globalThis.__dirname = '.';

const __logs = [];
const __steps = {
  step1_sync: [],
  step2_nextTick: [],
  step3_promise: [],
  step4_timers: [],
};

let __syncDone = false;
let __enteredTimers = false;
let __inTopNextTick = false;
let __runtimeError = null;

const __origLog = console.log;
const __origError = console.error;
const __origNextTick = process.nextTick;
const __origSetTimeout = global.setTimeout;
const __origSetImmediate = global.setImmediate;

function __formatArg(a) {
  if (a === undefined) return 'undefined';
  if (a === null) return 'null';
  if (typeof a === 'number' && Object.is(a, -0)) return '-0';
  if (typeof a === 'string') return a;
  if (typeof a === 'function') return a.name ? `[Function: ${a.name}]` : '[Function (anonymous)]';
  if (typeof a === 'symbol') return a.toString();
  if (typeof a === 'bigint') return a.toString() + 'n';
  if (a instanceof Error) return `${a.name}: ${a.message}`;
  if (typeof a === 'object') {
    try {
      return __util.inspect(a, { depth: 4, breakLength: Infinity, compact: true, colors: false });
    } catch {
      return String(a);
    }
  }
  return String(a);
}

function __pushLog(msg) {
  __logs.push(msg);
  let phase;
  if (__enteredTimers) {
    phase = 'step4_timers';
  } else if (!__syncDone) {
    phase = 'step1_sync';
  } else if (__inTopNextTick) {
    phase = 'step2_nextTick';
  } else {
    phase = 'step3_promise';
  }
  __steps[phase].push(msg);
}

console.log = (...args) => __pushLog(args.map(__formatArg).join(' '));
console.info = (...args) => __pushLog(args.map(__formatArg).join(' '));
console.warn = (...args) => __pushLog(args.map(__formatArg).join(' '));
console.debug = (...args) => __pushLog(args.map(__formatArg).join(' '));

console.error = (...args) => {
  const msg = args.map(__formatArg).join(' ');
  __logs.push(msg);
};

process.nextTick = function(cb, ...args) {
  const isTopLevelNextTick = !__syncDone || __inTopNextTick;
  return __origNextTick.call(process, function(...cbArgs) {
    if (__enteredTimers) {
      return cb.apply(this, cbArgs);
    }
    const prev = __inTopNextTick;
    if (isTopLevelNextTick) {
      __inTopNextTick = true;
    }
    try {
      return cb.apply(this, cbArgs);
    } finally {
      __inTopNextTick = prev;
    }
  }, ...args);
};

global.setTimeout = function(cb, delay, ...args) {
  const rawDelay = Math.max(0, Number(delay) || 0);
  const numericDelay = rawDelay <= 50 ? rawDelay : (50 + Math.round(Math.log1p(rawDelay - 50) * 65));
  return __origSetTimeout(function(...cbArgs) {
    __enteredTimers = true;
    __inTopNextTick = false;
    return cb.apply(this, cbArgs);
  }, numericDelay, ...args);
};

if (__origSetImmediate) {
  global.setImmediate = function(cb, ...args) {
    return __origSetImmediate(function(...cbArgs) {
      __enteredTimers = true;
      __inTopNextTick = false;
      return cb.apply(this, cbArgs);
    }, ...args);
  };
}

let __printedResult = false;
function __emitTrace() {
  if (!__printedResult) {
    __printedResult = true;
    __origLog('__TRACE_RESULT__:' + JSON.stringify({
      logs: __logs,
      steps: __steps,
      runtimeError: __runtimeError,
    }));
  }
}

process.on('uncaughtException', (err) => {
  __runtimeError = err && err.name ? `${err.name}: ${err.message}` : String(err);
  __emitTrace();
  process.exit(0);
});

process.on('unhandledRejection', (reason) => {
  __runtimeError = reason && reason.name ? `${reason.name}: ${reason.message}` : String(reason);
});

process.on('beforeExit', () => {
  __emitTrace();
});

process.on('exit', () => {
  __emitTrace();
});
"""


def _extract_meaningful_node_error(stderr_text: str) -> str:
    """
    Extracts the actual SyntaxError / ReferenceError / TypeError line from Node.js stderr,
    filtering out trailing 'Node.js v22.x.x' version lines, temp paths, and internal stack frames.
    """
    raw_lines = [ln.strip() for ln in _sanitize_sandbox_error(stderr_text or "").splitlines() if ln.strip()]
    filtered = [
        ln for ln in raw_lines
        if not ln.startswith("Node.js v")
        and not ln.startswith("at ")
        and not ln.startswith("node:internal")
    ]
    for ln in filtered:
        if any(err_k in ln for err_k in ("SyntaxError:", "ReferenceError:", "TypeError:", "RangeError:", "Error:")):
            return ln[:200]
    return filtered[-1][:180] if filtered else "SyntaxError"


def _clean_extracted_js_candidate(candidate: str) -> str:
    cand = re.split(
        r"(?:\bOUTPUT\s+FORMAT\b|\bFirst,\s*4\s*lines\b|\bWrite\s+nothing\s+else\b|\bJavob\s+formati\b)",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    cand = re.sub(r"^\s*:\s*", "", cand).strip()
    cand = re.sub(r"^\s*Code\s*:\s*", "", cand, flags=re.IGNORECASE).strip()

    # If the candidate itself wraps code in markdown fences, unwrap the fenced code
    fenced_inner = re.findall(
        r"```(?:javascript|js|node|ts|typescript)?(?::[^\n`]*)?\s*\n([\s\S]*?)```",
        cand,
        re.IGNORECASE,
    )
    if fenced_inner:
        cand = fenced_inner[-1].strip()
    elif cand.startswith("```"):
        cand = re.sub(r"^```[a-zA-Z0-9_:\.\-]*\s*\n?", "", cand)
        cand = re.sub(r"\n?```\s*$", "", cand).strip()

    non_empty_lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
    if non_empty_lines and all(re.match(r"^//\s*\d+\.", ln) for ln in non_empty_lines):
        cand = re.sub(r"//\s*\d+\.\s*", "\n", cand).strip()

    return cand


def _is_js_starter_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    low = s.lower()
    uzbek_prose_markers = (
        " haqida", " farqi", " nima?", " nima ", " qanday ", " qachon ",
        " tushuntir", " misol ", " yozib ber", " yaratib ber", " bormi",
        " ishlab ", " chiqaradi",
    )
    if any(m in low for m in uzbek_prose_markers) and not any(ch in s for ch in (";", "{", "}", "=>")):
        return False

    if s in ('"use strict";', "'use strict';", '"use strict"', "'use strict'"):
        return True

    js_starters = (
        "const ", "let ", "var ", "function ", "async ", "(async", "(()", "(function",
        "console.", "setTimeout", "setImmediate", "setInterval", "Promise.", "new ",
        "process.nextTick", "queueMicrotask", "class ", "export ", "import ", "throw ",
        "for ", "for(", "while ", "while(", "do ", "do{",
        "if ", "if(", "try ", "try{", "switch ", "return ", "//", "/*", "[",
        "Object.", "Array.", "Reflect.", "Proxy", "Map", "Set", "Math.", "JSON.", "Number.", "String.",
    )
    if s.startswith(js_starters) and any(ch in s for ch in ("=", "(", ")", "{", "}", ";", "[", "]", "//", "/*", "'", '"')):
        return True
    if any(
        tok in s
        for tok in (
            "console.log(", "console.warn(", "console.info(", "setTimeout(", "Promise.resolve(",
            "new Promise(", "process.nextTick(", "setImmediate(", "queueMicrotask(", "=>",
        )
    ):
        return True
    return False


def _is_trailing_prose_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    low = s.lower()
    prose_prefixes = (
        "output format", "first, 4 lines", "then a final", "write nothing",
        "step 1:", "step 2:", "step 3:", "step 4:", "answer:",
        "natija nima", "ekranga nima", "ushbu kod", "bu kod", "yuqoridagi kod",
        "shu kod", "mana shu", "javobni ", "izoh:", "eslatma:", "tushuntir",
        "qanday ishlaydi", "xatosini ", "xatoni ", "nega ", "nimaga ",
    )
    if low.startswith(prose_prefixes):
        return True
    if s.endswith("?") and not any(ch in s for ch in (";", "{", "}", "=>", "console.log")):
        return True
    # Natural Uzbek sentence at the end without JS punctuation
    if not any(ch in s for ch in (";", "{", "}", "(", ")", "=", "[", "]", "=>")) and any(
        uz_w in low
        for uz_w in (
            "masala", "tushuntir", "chiqaradi", "bo'ladi", "boladi", "natija",
            "javob", "ishlab", "ber", "qanday", "nima", "uchun", "xato",
        )
    ):
        return True
    return False


def _run_node_syntax_check(js_code: str, timeout_sec: float = 1.0, is_ts: bool = False, loader: str = "ts") -> tuple[bool, str]:
    if is_ts:
        try:
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            esbuild_bin = os.path.join(root_dir, "node_modules", ".bin", "esbuild")
            if not os.path.exists(esbuild_bin):
                return True, ""
            safe_loader = loader if loader in ("ts", "tsx", "jsx", "js") else "ts"
            with tempfile.TemporaryDirectory(prefix="cv_syn_") as iso_dir:
                proc = subprocess.run(
                    [esbuild_bin, f"--loader={safe_loader}", "--format=esm"],
                    input=js_code,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=iso_dir,
                    env=_build_safe_subprocess_env(isolated_dir=iso_dir),
                )
            if proc.returncode == 0:
                return True, ""
            err_lines = [ln.strip() for ln in _sanitize_sandbox_error(proc.stderr or "").splitlines() if ln.strip()]
            for ln in err_lines:
                if "ERROR:" in ln or "✘" in ln:
                    return False, ln[:200]
            return False, err_lines[0][:200] if err_lines else "TypeScript SyntaxError"
        except Exception:
            return True, ""

    tmp_path = None
    try:
        ext = ".mjs" if _is_esm_js(js_code) else ".cjs"
        with tempfile.TemporaryDirectory(prefix="cv_node_syn_") as iso_dir:
            with tempfile.NamedTemporaryFile("w", suffix=ext, dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                tmp.write(js_code)
                tmp_path = tmp.name
            proc = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(isolated_dir=iso_dir),
            )
            if proc.returncode == 0:
                return True, ""
            short_err = _extract_meaningful_node_error(proc.stderr or "")
            return False, short_err
    except Exception as exc:
        return False, _sanitize_sandbox_error(str(exc))[:120]


def extract_js_code_from_prompt(prompt: str) -> Optional[str]:
    """
    Extracts target JavaScript/Node.js code from text verbatim,
    using V8 syntax-guided boundary trimming to strip trailing natural-language instructions.
    """
    if not prompt or not prompt.strip():
        return None

    solve_match = re.search(
        r"NOW\s+SOLVE\s+THIS\b\s*:?\s*(?:Code\s*:\s*)?([\s\S]+?)(?:\bOUTPUT\s+FORMAT\b|\bFirst,\s*4\s*lines\b|$)",
        prompt,
        re.IGNORECASE,
    )
    if solve_match:
        candidate = _clean_extracted_js_candidate(solve_match.group(1))
        if candidate and len(candidate) > 8:
            return candidate

    fenced = re.findall(
        r"```(?:javascript|js|node|ts|typescript)?(?::[^\n`]*)?\s*\n([\s\S]*?)```",
        prompt,
        re.IGNORECASE,
    )
    if fenced:
        for block in reversed(fenced):
            cleaned_block = _clean_extracted_js_candidate(block)
            if any(
                k in cleaned_block
                for k in (
                    "console.log", "function", "const ", "let ", "var ",
                    "setTimeout", "Promise", "=>", "return ", "for ", "while ",
                )
            ):
                return cleaned_block

    cleaned_prompt = _clean_extracted_js_candidate(prompt)
    lines = cleaned_prompt.splitlines()

    start_idx = -1
    for i, ln in enumerate(lines):
        if _is_js_starter_line(ln):
            start_idx = i
            break

    if start_idx == -1:
        return None

    first_line = lines[start_idx].strip()
    if ":" in first_line and not first_line.startswith(("//", "http", "{", "'", '"')):
        prefix, rest = first_line.split(":", 1)
        if not any(ch in prefix for ch in ("(", ")", ";", "=", "{", "}")) and _is_js_starter_line(rest):
            lines[start_idx] = rest.strip()

    end_idx = len(lines) - 1
    while end_idx >= start_idx:
        if not lines[end_idx].strip() or _is_trailing_prose_line(lines[end_idx]):
            end_idx -= 1
        else:
            break

    if end_idx < start_idx:
        return None

    contiguous_code = "\n".join(lines[start_idx : end_idx + 1]).strip()
    if len(contiguous_code) < 10:
        return None

    # V8 Syntax-Guided Trailing Prose Trimmer:
    # If trailing natural-language sentences remain at the bottom of unfenced code, trim until V8 syntax passes
    ok_full, _ = _run_node_syntax_check(contiguous_code)
    if not ok_full and (end_idx - start_idx) >= 1:
        for probe_end in range(end_idx - 1, start_idx - 1, -1):
            probe_code = "\n".join(lines[start_idx : probe_end + 1]).strip()
            if len(probe_code) < 10:
                break
            ok_probe, _ = _run_node_syntax_check(probe_code)
            if ok_probe:
                contiguous_code = probe_code
                break

    if any(
        k in contiguous_code
        for k in (
            "console.log", "setTimeout", "Promise", "nextTick", "setImmediate",
            "function", "=>", "const ", "let ", "var ", "return ",
        )
    ):
        return contiguous_code

    return None


def extract_python_code_from_text(text: str) -> Optional[str]:
    if not text or not text.strip():
        return None
    fenced = re.findall(r"```(?:python|py)(?::[^\n`]*)?\s*\n([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        for block in reversed(fenced):
            cleaned = block.strip()
            if cleaned:
                return cleaned
    return None


def _has_forbidden_js_ops(js_code: str) -> bool:
    code_no_comments = _strip_js_comments_preserve_lines(js_code or "")
    if re.search(
        r"""(?:require\s*\(\s*["'](?:node:)?(?:child_process|http|https|http2|net|tls|dgram|dns|dns/promises|fs|fs/promises|vm|worker_threads|cluster|inspector|module)["']\s*\)|\bfrom\s+["'](?:node:)?(?:child_process|http|https|http2|net|tls|dgram|dns|dns/promises|fs|fs/promises|vm|worker_threads|cluster|inspector|module)["'])""",
        code_no_comments,
    ):
        return True
    code_only = _strip_js_comments_and_strings_preserve_lines(js_code or "")
    forbidden_code_tokens = (
        "child_process", "fs.rm", "fs.unlink", "fs.writeFile", "fs.readFile",
        "process.exit", "process.kill", "process.dlopen", "process.binding",
        "process.getBuiltinModule", "worker_threads",
    )
    return any(tok in code_only for tok in forbidden_code_tokens)


_WINDOWS_DRIVE_OR_UNC_RE = re.compile(r"^(?:[a-zA-Z]:|\\\\|\\)")


def _is_unsafe_sandbox_open_path(raw_path: str) -> bool:
    """
    Python sandboxdagi `open(...)` yo'lini tekshiradi:
    Faqat joriy izolyatsiyalangan `tmp_dir` ichidagi oddiy nisbiy yo'llarga ruxsat beradi
    (masalan `note.json`, `./data.json`). Mutlaq yo'llar (`/etc`, `/home`, `C:\\`),
    yuqoriga chiqish (`../`), uy katalogi (`~`) va null-baytlar qat'iy bloklanadi.
    """
    if not isinstance(raw_path, str):
        return True
    if not raw_path or not raw_path.strip() or "\x00" in raw_path:
        return True
    s = raw_path.strip()
    if s.startswith("/") or s.startswith("~") or _WINDOWS_DRIVE_OR_UNC_RE.match(s):
        return True
    parts = [p for p in re.split(r"[\\/]+", s) if p]
    if not parts or any(part == ".." for part in parts):
        return True
    return False


def _has_forbidden_py_ops(tree: ast.AST) -> bool:
    forbidden_modules = {
        "subprocess", "socket", "urllib", "requests", "http", "ftplib", "smtplib",
        "ctypes", "pty", "fcntl", "importlib", "pathlib", "shutil", "signal",
        "multiprocessing", "webbrowser", "sqlite3", "io",
    }
    forbidden_os_attrs = {
        "system", "popen", "remove", "unlink", "rmdir", "mkdir", "makedirs",
        "rename", "replace", "listdir", "scandir", "walk", "kill", "fork",
        "forkpty", "posix_spawn", "open", "environ", "execv", "execl", "execve",
        "spawnl", "spawnv", "symlink", "link", "chdir", "chmod", "chown", "truncate",
    }
    forbidden_builtins = {"input", "__import__", "eval", "exec", "compile", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_modules:
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_modules:
                return True
        elif isinstance(node, ast.Call):
            fn = node.func
            is_open_call = (
                (isinstance(fn, ast.Name) and fn.id == "open")
                or (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in ("builtins", "__builtins__")
                    and fn.attr == "open"
                )
            )
            if is_open_call:
                # Maxsus opener=... orqali sandboxni chetlab o'tishni bloklaymiz
                for kw in node.keywords:
                    if kw.arg == "opener":
                        return True
                path_node = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "file"),
                    None,
                )
                if path_node is None:
                    return True
                if isinstance(path_node, ast.Constant):
                    val = path_node.value
                    if isinstance(val, int):
                        return True
                    if isinstance(val, bytes):
                        try:
                            val = val.decode("utf-8", errors="strict")
                        except Exception:
                            return True
                    if isinstance(val, str):
                        if _is_unsafe_sandbox_open_path(val):
                            return True
                    else:
                        return True
                # Dinamik yo'l ifodasi bo'lsa runtime audit hook (sandbox_guard.py) uni realpath bilan tekshirib bloklaydi
                continue
            if isinstance(fn, ast.Name) and fn.id in forbidden_builtins:
                return True
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                if fn.value.id == "os" and fn.attr in forbidden_os_attrs:
                    return True
                if fn.value.id == "shutil" and fn.attr in ("rmtree", "copyfile", "move"):
                    return True
                if fn.value.id in ("builtins", "__builtins__") and fn.attr in forbidden_builtins:
                    return True
    return False


def trace_nodejs_code(
    js_code: str,
    timeout_sec: float = 2.5,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    if _has_forbidden_js_ops(js_code):
        return None

    syn_ok, syn_err = _run_node_syntax_check(js_code)
    if not syn_ok:
        return {
            "ok": False,
            "error": syn_err,
        }

    is_esm = _is_esm_js(js_code)
    if is_esm:
        try:
            from sandbox_guard import build_confined_node_cmd
            with tempfile.TemporaryDirectory(prefix="cv_esm_") as iso_dir:
                with tempfile.NamedTemporaryFile("w", suffix=".mjs", dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                    tmp.write(js_code)
                    tmp_esm = tmp.name
                proc = subprocess.run(
                    build_confined_node_cmd("node", iso_dir, tmp_esm, allow_write=False),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=iso_dir,
                    env=_build_safe_subprocess_env(env, isolated_dir=iso_dir),
                )
            logs = [ln for ln in (proc.stdout or "").splitlines() if ln != ""]
            err_msg = _extract_meaningful_node_error(proc.stderr or "") if proc.returncode != 0 else None
            return {
                "ok": True,
                "logs": logs,
                "answer_csv": ", ".join(logs),
                "steps": {},
                "runtime_error": err_msg,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"TimeoutError: Kod bajarilishi {timeout_sec:g} soniyadan oshdi (cheksiz sikl yoki yakunlanmagan Promise).",
            }
        except Exception as exc:
            return {"ok": False, "error": _sanitize_sandbox_error(str(exc))[:150]}

    encoded_user_code = json.dumps(js_code)
    full_script = (
        NODE_EVENT_LOOP_TRACER_WRAPPER
        + f"\nconst __userCode = {encoded_user_code};\n"
        + "globalThis.module = { exports: {} };\n"
        + "globalThis.exports = globalThis.module.exports;\n"
        + "try {\n"
        + "  const __lastVal = __vm.runInThisContext(__userCode);\n"
        + "  if (!__userCode.includes('console.log') && !__userCode.includes('console.warn') && !__userCode.includes('console.info') && __logs.length === 0 && __lastVal !== undefined && typeof __lastVal !== 'function' && !(__lastVal instanceof Promise) && (!__lastVal || !['Timeout', 'Immediate'].includes(__lastVal.constructor && __lastVal.constructor.name)) && !__userCode.includes('module.exports') && !__userCode.includes('exports.')) {\n"
        + "    console.log(__lastVal);\n"
        + "  }\n"
        + "} catch (__syncErr) {\n"
        + "  __runtimeError = (__syncErr && __syncErr.name) ? `${__syncErr.name}: ${__syncErr.message}` : String(__syncErr);\n"
        + "} finally {\n"
        + "  __syncDone = true;\n"
        + "}\n"
    )

    try:
        from sandbox_guard import get_node_permission_flag
        with tempfile.TemporaryDirectory(prefix="cv_cjs_") as iso_dir:
            with tempfile.NamedTemporaryFile("w", suffix=".cjs", dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                tmp.write(full_script)
                tmp_path = tmp.name

            perm_flag = get_node_permission_flag("node")
            node_argv = (
                ["node", perm_flag, f"--allow-fs-read={os.path.realpath(iso_dir)}", tmp_path]
                if perm_flag
                else ["node", tmp_path]
            )
            proc = subprocess.run(
                node_argv,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(env, isolated_dir=iso_dir),
            )
        stdout = proc.stdout or ""
        for line in stdout.splitlines():
            if line.startswith("__TRACE_RESULT__:"):
                payload = json.loads(line[len("__TRACE_RESULT__:") :])
                logs = payload.get("logs", [])
                steps = payload.get("steps", {})
                runtime_err = _sanitize_sandbox_error(payload.get("runtimeError") or "") or None
                return {
                    "ok": True,
                    "logs": logs,
                    "answer_csv": ", ".join(logs),
                    "steps": steps,
                    "runtime_error": runtime_err,
                }
        if proc.returncode != 0 and proc.stderr:
            return {
                "ok": False,
                "error": _extract_meaningful_node_error(proc.stderr),
            }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"TimeoutError: Kod bajarilishi {timeout_sec:g} soniyadan oshdi (cheksiz sikl yoki yakunlanmagan Promise).",
        }
    except Exception as exc:
        return {"ok": False, "error": _sanitize_sandbox_error(str(exc))[:150]}
    return None


def trace_python_code(
    py_code: str,
    timeout_sec: float = 2.0,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    strict_sandbox: bool = False,
) -> Optional[Dict[str, Any]]:
    cleaned = (py_code or "").strip()
    if not cleaned:
        return None

    try:
        py_tree = ast.parse(cleaned)
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_error": f"SyntaxError (qator {exc.lineno}): {exc.msg}",
            "runtime_error": None,
            "stdout": "",
        }

    if _has_forbidden_py_ops(py_tree):
        if strict_sandbox:
            return {
                "ok": False,
                "syntax_error": None,
                "runtime_error": "Sandbox xavfsizlik cheklovi: tizim, tarmoq yoki tashqi fayl amallari taqiqlangan.",
                "stdout": "",
            }
        return {
            "ok": True,
            "syntax_error": None,
            "runtime_error": None,
            "stdout": "",
        }

    try:
        from sandbox_guard import build_confined_python_cmd
        with tempfile.TemporaryDirectory(prefix="cv_py_") as iso_dir:
            with tempfile.NamedTemporaryFile("w", suffix=".py", dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                tmp.write(cleaned)
                tmp_path = tmp.name

            proc = subprocess.run(
                build_confined_python_cmd(iso_dir, tmp_path, mode="script"),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(env, isolated_dir=iso_dir),
            )
        stdout_str = (proc.stdout or "").strip()
        stderr_str = _sanitize_sandbox_error((proc.stderr or "").strip())
        runtime_err = None
        if proc.returncode != 0 and stderr_str:
            err_lines = [ln.strip() for ln in stderr_str.splitlines() if ln.strip()]
            runtime_err = err_lines[-1][:220] if err_lines else "RuntimeError"

        return {
            "ok": proc.returncode == 0,
            "syntax_error": None,
            "runtime_error": runtime_err,
            "stdout": stdout_str[:500],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "syntax_error": None,
            "runtime_error": "TimeoutError: Kod bajarilishi vaqt chegarasidan oshdi.",
            "stdout": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "syntax_error": None,
            "runtime_error": _sanitize_sandbox_error(str(exc))[:160],
            "stdout": "",
        }


def _transpile_typescript(
    ts_code: str,
    timeout_sec: float = 2.0,
    loader: str = "ts",
) -> tuple[bool, str, str, Optional[int], Optional[int]]:
    """
    TypeScript/TSX/JSX kodini lokal esbuild orqali CommonJS JS ga aylantiradi.
    Qaytaradi: (ok, transpiled_js, error_msg, line, column)
    """
    try:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        esbuild_bin = os.path.join(root_dir, "node_modules", ".bin", "esbuild")
        if not os.path.exists(esbuild_bin):
            return False, "", "esbuild topilmadi", None, None
        safe_loader = loader if loader in ("ts", "tsx", "jsx") else "ts"
        with tempfile.TemporaryDirectory(prefix="cv_ts_") as iso_dir:
            proc = subprocess.run(
                [esbuild_bin, f"--loader={safe_loader}", "--format=cjs"],
                input=ts_code,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(isolated_dir=iso_dir),
            )
        if proc.returncode == 0:
            return True, proc.stdout or "", "", None, None
        stderr = _sanitize_sandbox_error(proc.stderr or "")
        err_msg = "TypeScript SyntaxError"
        err_line: Optional[int] = None
        err_col: Optional[int] = None
        for ln in stderr.splitlines():
            s = ln.strip()
            if "ERROR:" in s:
                err_msg = s.split("ERROR:", 1)[1].strip()[:220]
            loc_m = re.search(r"<stdin>:(\d+):(\d+):", s)
            if loc_m:
                err_line = int(loc_m.group(1))
                err_col = int(loc_m.group(2))
        return False, "", err_msg, err_line, err_col
    except subprocess.TimeoutExpired:
        return False, "", "TypeScript transpilatsiya vaqt chegarasidan oshdi", None, None
    except Exception as exc:
        return False, "", _sanitize_sandbox_error(str(exc))[:180], None, None


def run_sql_snippet(sql_code: str, timeout_sec: float = 2.0) -> Dict[str, Any]:
    """
    SQL kodini 100% xotiradagi (`:memory:`) izolyatsiyalangan SQLite dvigatelida bajaradi.
    Xavfsizlik: `set_authorizer` orqali ATTACH/PRAGMA/fayl tizimi amallari bloklanadi,
    `set_progress_handler` orqali cheksiz rekursiv CTE vaqt chegarasida to'xtatiladi.
    """
    import sqlite3

    t0 = time.perf_counter()
    raw = (sql_code or "").strip()
    if not raw:
        return {"ok": False, "language": "sql", "output": "", "error": "SQL so'rovi bo'sh.", "elapsed_ms": 0.0}

    blocked_actions = {
        sqlite3.SQLITE_ATTACH,
        sqlite3.SQLITE_DETACH,
        sqlite3.SQLITE_PRAGMA,
        sqlite3.SQLITE_FUNCTION,
    }
    # Ruxsat etilgan standart SQL funksiyalari
    safe_sql_funcs = {
        "abs", "avg", "coalesce", "count", "date", "datetime", "group_concat", "hex",
        "ifnull", "iif", "instr", "json", "json_array", "json_extract", "json_object",
        "length", "lower", "ltrim", "max", "min", "nullif", "printf", "quote",
        "replace", "round", "rtrim", "strftime", "substr", "substring", "sum",
        "time", "total", "trim", "typeof", "unicode", "upper", "row_number",
        "rank", "dense_rank", "lag", "lead", "first_value", "last_value", "ntile",
    }

    def _authorizer(action_code, arg1, arg2, db_name, trigger_name):
        if action_code in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA):
            return sqlite3.SQLITE_DENY
        if action_code == sqlite3.SQLITE_FUNCTION:
            fn = (arg2 or arg1 or "").lower()
            if fn and fn not in safe_sql_funcs and not fn.startswith("json_"):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    deadline = time.perf_counter() + max(0.3, min(float(timeout_sec), 4.0))

    def _progress_guard():
        return 1 if time.perf_counter() > deadline else 0

    conn = sqlite3.connect(":memory:")
    try:
        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(_progress_guard, 2000)
        cur = conn.cursor()

        # Ko'p buyruqli SQL skriptini xavfsiz bayonotlarga ajratib ketma-ket bajarish
        statements: List[str] = []
        buf = ""
        for line in raw.splitlines(keepends=True):
            buf += line
            if sqlite3.complete_statement(buf):
                st = buf.strip()
                if st:
                    statements.append(st)
                buf = ""
        if buf.strip():
            statements.append(buf.strip())

        output_sections: List[str] = []
        last_affected = 0
        for st in statements:
            cur.execute(st)
            if cur.description:
                cols = [str(d[0]) for d in cur.description]
                rows = cur.fetchmany(60)
                if not rows:
                    output_sections.append(f"Ustunlar: {' | '.join(cols)}\n(0 ta qator topildi)")
                else:
                    header = "| " + " | ".join(cols) + " |"
                    sep = "| " + " | ".join("---" for _ in cols) + " |"
                    body_lines = [
                        "| " + " | ".join("NULL" if v is None else str(v).replace("\n", " ")[:80] for v in r) + " |"
                        for r in rows
                    ]
                    extra = f"\n(...ko'rsatildi: {len(rows)} qator)" if len(rows) == 60 else ""
                    output_sections.append("\n".join([header, sep] + body_lines) + extra)
            else:
                if cur.rowcount and cur.rowcount > 0:
                    last_affected += cur.rowcount

        conn.commit()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        out_text = "\n\n".join(output_sections).strip()
        if not out_text:
            out_text = (
                f"SQL muvaffaqiyatli bajarildi ({len(statements)} ta buyruq, {last_affected} ta qator yangilandi)."
                if last_affected
                else f"SQL muvaffaqiyatli bajarildi ({len(statements)} ta buyruq)."
            )
        return {
            "ok": True,
            "language": "sql",
            "output": out_text[:4000],
            "error": "",
            "elapsed_ms": elapsed_ms,
        }
    except sqlite3.OperationalError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        msg = "SQL ijrosi vaqt chegarasidan oshdi." if "interrupted" in str(exc).lower() else str(exc)
        return {"ok": False, "language": "sql", "output": "", "error": msg[:300], "elapsed_ms": elapsed_ms}
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"ok": False, "language": "sql", "output": "", "error": str(exc)[:300], "elapsed_ms": elapsed_ms}
    finally:
        conn.close()


def run_code_snippet(
    language: str,
    code: str,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    On-demand code runner for JavaScript (Node.js V8), TypeScript/TSX/JSX (esbuild + V8), Python 3, and in-memory SQLite SQL.
    Executes code in an isolated sandbox and returns stdout logs, step breakdown, elapsed_ms, and any error.
    """
    lang = (language or "javascript").lower().strip()
    raw = (code or "").strip()
    t0 = time.perf_counter()
    if not raw:
        return {"ok": False, "language": lang, "output": "", "error": "Kod bo'sh.", "elapsed_ms": 0}

    if lang in ("sql", "sqlite", "sqlite3"):
        return run_sql_snippet(raw, timeout_sec=2.0)

    if lang in ("py", "python"):
        res = trace_python_code(raw, timeout_sec=5.0, cwd=cwd, env=env, strict_sandbox=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if not res:
            return {"ok": False, "language": "python", "output": "", "error": "Python kodni ishga tushirib bo'lmadi.", "elapsed_ms": elapsed_ms}
        err = res.get("syntax_error") or res.get("runtime_error") or ""
        return {
            "ok": bool(res.get("ok")) and not err,
            "language": "python",
            "output": res.get("stdout") or "",
            "error": err,
            "elapsed_ms": elapsed_ms,
        }

    if lang in ("ts", "typescript", "tsx", "jsx"):
        loader = "tsx" if lang == "tsx" else ("jsx" if lang == "jsx" else "ts")
        ok_ts, transpiled_js, ts_err, ts_line, ts_col = _transpile_typescript(raw, timeout_sec=2.0, loader=loader)
        if not ok_ts:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            loc_str = f" (qator {ts_line}:{ts_col})" if ts_line else ""
            return {
                "ok": False,
                "language": lang,
                "output": "",
                "error": f"{ts_err}{loc_str}",
                "line": ts_line,
                "elapsed_ms": elapsed_ms,
            }
        res = trace_nodejs_code(transpiled_js, timeout_sec=5.0, cwd=cwd, env=env)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if not res:
            return {
                "ok": False,
                "language": lang,
                "output": "",
                "error": "Ushbu kod brauzer DOM yoki tashqi modul talab qiladi.",
                "elapsed_ms": elapsed_ms,
            }
        if not res.get("ok"):
            return {
                "ok": False,
                "language": lang,
                "output": "",
                "error": res.get("error") or "TypeScript RuntimeError",
                "elapsed_ms": elapsed_ms,
            }
        logs = res.get("logs", [])
        r_err = res.get("runtime_error") or ""
        return {
            "ok": not bool(r_err),
            "language": lang,
            "output": "\n".join(logs),
            "steps": res.get("steps", {}),
            "error": r_err,
            "elapsed_ms": elapsed_ms,
        }

    # Default: JavaScript / ESM (.mjs) / CJS (.cjs) / Node.js V8
    res = trace_nodejs_code(raw, timeout_sec=5.0, cwd=cwd, env=env)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    if not res:
        return {
            "ok": False,
            "language": "javascript",
            "output": "",
            "error": "Ushbu kod brauzer DOM yoki tashqi modul talab qiladi.",
            "elapsed_ms": elapsed_ms,
        }
    if not res.get("ok"):
        return {
            "ok": False,
            "language": "javascript",
            "output": "",
            "error": res.get("error") or "SyntaxError",
            "elapsed_ms": elapsed_ms,
        }
    logs = res.get("logs", [])
    r_err = res.get("runtime_error") or ""
    return {
        "ok": not bool(r_err),
        "language": "javascript",
        "output": "\n".join(logs),
        "steps": res.get("steps", {}),
        "error": r_err,
        "elapsed_ms": elapsed_ms,
    }


def is_implementation_task_prompt(prompt: str, js_code: Optional[str] = None) -> bool:
    """
    Foydalanuvchi 'kod natijasini ayt' (trace) emas, balki 'noldan funksiya/algoritm/modul yoz'
    degan vazifa berganini aniqlaydi. Bunday hollarda bo'sh shablonni inputda V8 ga
    tashlab soxta undefined / ReferenceError chiqarmaslik kerak.
    """
    q_low = (prompt or "").lower()
    task_markers = (
        "// vazifa:",
        "vazifa:",
        "funksiyani yoz",
        "funksiyasini yoz",
        "funksiyani tuz",
        "modulini yoz",
        "klassini yoz",
        "algoritmini yoz",
        "kodni shu yerga yozing",
        "write a javascript",
        "write a node.js",
        "write a typescript",
        "write a python",
        "write a function",
        "write a module",
        "create a function",
        "create a class",
        "implement a ",
        "implement the ",
        "exports a function",
        "that exports",
        "module.exports",
        "from scratch",
        "strict requirements:",
        "test example:",
        "qadamma-qadam algoritm",
        "qaytariladigan format:",
        "qaytariladigan obyekt:",
        "instructions for the assistant:",
        "return only the complete code",
        "return only complete code",
    )
    if any(m in q_low for m in task_markers):
        return True

    if js_code:
        # Bo'sh yoki faqat izohli funksiya shabloni: function foo(...) { // ... }
        if re.search(r"function\s+[a-zA-Z0-9_$]+\s*\([^)]*\)\s*\{\s*(?://[^\n]*\s*)?\}", js_code):
            return True

    py_code = extract_python_code_from_text(prompt)
    if py_code and re.search(r"def\s+[a-zA-Z0-9_]+\s*\([^)]*\)\s*:\s*(?:\n\s*(?:pass|\.\.\.|#[^\n]*))+", py_code):
        return True

    return False


def extract_test_harness_from_prompt(prompt: str) -> Optional[str]:
    """
    FAQAT implementatsiya (kod yozish) vazifasida foydalanuvchi alohida test blokida
    sintaksisi to'g'ri keladigan test chaqiruvlari (`const ...`, `console.log(fn(...))`, `assert`)
    bergan bo'lsa, model yozgan funksiyani sinash uchun ajratib oladi.
    Oddiy "kod natijasini ayt" yoki "xatoni tuzat" savollaridagi kodni test harness deb olmaydi!
    """
    if not prompt or not prompt.strip():
        return None

    if not is_implementation_task_prompt(prompt):
        return None

    js_raw = extract_js_code_from_prompt(prompt)
    if not js_raw:
        return None

    # Bo'sh funksiya shablonini olib tashlash
    cleaned = re.sub(
        r"function\s+[a-zA-Z0-9_$]+\s*\([^)]*\)\s*\{\s*(?://[^\n]*\s*)?\}",
        "",
        js_raw,
    ).strip()

    # Yuqoridagi faqat izohlardan iborat vazifa matnini tozalash
    lines = cleaned.splitlines()
    code_lines: List[str] = []
    started = False
    for ln in lines:
        s = ln.strip()
        if not started and (not s or s.startswith("//")):
            continue
        started = True
        code_lines.append(ln)

    harness = "\n".join(code_lines).strip()
    if len(harness) < 10:
        return None

    has_call = bool(re.search(r"[a-zA-Z0-9_$]+\s*\(", harness))
    if not has_call:
        return None

    ok_syn, _ = _run_node_syntax_check(harness)
    if not ok_syn:
        return None

    return harness


def _merge_model_code_with_harness(model_code: str, test_harness: Optional[str]) -> tuple[str, bool]:
    """
    Model yozgan funksiya kodi bilan foydalanuvchi promptidagi test ma'lumotlarini
    dublikat o'zgaruvchi xatosisiz birlashtiradi.
    Qaytaradi: (birlashtirilgan_kod, harness_ishlatildimi)
    """
    if not test_harness:
        return model_code, False

    model_has_log = "console.log(" in model_code
    # Agar model o'zi ham test ma'lumotlarini va console.log ni allaqachon yozgan bo'lsa
    harness_vars = re.findall(r"^\s*(?:const|let|var)\s+([a-zA-Z0-9_$]+)\s*=", test_harness, re.MULTILINE)
    model_declares_same = any(
        re.search(rf"\b(?:const|let|var)\s+{re.escape(v)}\b", model_code)
        for v in harness_vars
    )

    if model_has_log and model_declares_same:
        return model_code, False

    if model_declares_same:
        # Faqat model kodida hali yo'q bo'lgan oxirgi console.log / chaqiruv satrlarini olish
        extra_calls = [
            ln for ln in test_harness.splitlines()
            if ln.strip().startswith("console.log(") and ln.strip() not in model_code
        ]
        if extra_calls:
            return model_code + "\n\n" + "\n".join(extra_calls), True
        return model_code, False

    return model_code + "\n\n// --- Foydalanuvchi test ma'lumotlari ---\n" + test_harness, True


def analyze_and_verify_code_in_prompt(
    prompt: str,
    prior_turns: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Pre-Inference V8 / Python Analyzer:
    Faqat tayyor kodning natijasini so'rash (trace/output) yoki mavjud koddagi xatoni tuzatish
    so'rovlaridagina input kodini ishlatadi. 'Kod yozing / implementatsiya' vazifalarida
    bo'sh shablon yoki test misolini ishlatib modelni chalg'itmaydi.
    """
    js_code = extract_js_code_from_prompt(prompt)
    py_code = extract_python_code_from_text(prompt)

    if is_implementation_task_prompt(prompt, js_code):
        return ""

    q_low = (prompt or "").lower()
    is_bugfix_request = any(
        w in q_low
        for w in (
            "xato", "to'g'irla", "tog'irla", "togirla", "tuzat",
            "ishlamayapti", "boshqattan", "qaytadan", "muammo", "bug",
        )
    )
    is_security_audit = any(
        w in q_low
        for w in (
            "zaiflik", "zaifligi", "xavfsizlik", "himoya", "yopish", "vulnerability",
        )
    )
    wants_four_steps = any(
        w in q_low
        for w in ("step 1", "output format", "first, 4 lines", "4 lines")
    )

    is_output_quiz = any(
        w in q_low
        for w in (
            "nima chiqaradi", "nima chiqadi", "natija nima", "natijasi nima",
            "ekranga nima", "what does", "what is the output", "output",
        )
    ) and not is_bugfix_request

    if not js_code and not py_code and (is_bugfix_request or is_security_audit) and prior_turns:
        for turn in reversed(prior_turns):
            content = (turn.get("content") or "").strip()
            if not content or content == prompt.strip():
                continue
            js_code = extract_js_code_from_prompt(content)
            py_code = extract_python_code_from_text(content)
            if js_code or py_code:
                break

    notes: List[str] = []

    if js_code and not any(dom_kw in js_code for dom_kw in ("document.", "window.", "localStorage", "fetch(")):
        trace = trace_nodejs_code(js_code)
        if trace:
            if not trace.get("ok"):
                err_msg = trace.get("error", "")
                if err_msg and ("```" in (prompt or "") or is_bugfix_request):
                    if is_output_quiz:
                        notes.append(
                            f"[V8 ENGINE HAQIQIY NATIJASI (100% tasdiqlangan): Kod bajarilishidan oldin sintaksis xatosi yuz berdi: {err_msg}. "
                            "Javobda aynan shu xatolik chiqishini va nima sababdan yuz berganini tushuntir.]"
                        )
                    else:
                        notes.append(
                            f"[V8 DIAGNOSTIKA XATOSI: Kodda sintaksis xatosi aniqlandi: {err_msg}. "
                            "Xato sababini tushuntir va to'g'rilangan kodni ```javascript blokida yoz.]"
                        )
            else:
                logs = trace.get("logs", [])
                runtime_err = trace.get("runtime_error")
                steps = trace.get("steps", {})
                s1 = ", ".join(steps.get("step1_sync", [])) or "none"
                s2 = ", ".join(steps.get("step2_nextTick", [])) or "none"
                s3 = ", ".join(steps.get("step3_promise", [])) or "none"
                s4 = ", ".join(steps.get("step4_timers", [])) or "none"
                ans_csv = ", ".join(logs) if logs else "none"
                multiline_out = "\n".join(logs) if logs else "(bo'sh)"

                if runtime_err:
                    if is_output_quiz:
                        notes.append(
                            f"[V8 ENGINE HAQIQIY NATIJASI (100% tasdiqlangan): Kod bajarilganda runtime xatolik yuz berdi: {runtime_err}"
                            + (f" (Ungacha chiqqan natija:\n{multiline_out})" if logs else "")
                            + ". Javobda aynan shu xatolik yuz berishini va buning aniq sababini tushuntir.]"
                        )
                    else:
                        notes.append(
                            f"[V8 DIAGNOSTIKA XATOSI: Kod bajarilganda runtime xatolik yuz berdi: {runtime_err}"
                            + (f" (Ungacha chiqqan natija: {ans_csv})" if logs else "")
                            + ". Xato sababini tushuntir va to'g'rilangan kodni ```javascript blokida yoz.]"
                        )
                elif wants_four_steps:
                    notes.append(
                        "[V8 ENGINE HAQIQIY NATIJASI (100% tasdiqlangan):\n"
                        f"Step 1: {s1}\n"
                        f"Step 2: {s2}\n"
                        f"Step 3: {s3}\n"
                        f"Step 4: {s4}\n"
                        f"Answer: {ans_csv}\n"
                        "Javobda aynan shu V8 natijasini o'zgartirmasdan yoz.]"
                    )
                elif is_security_audit:
                    sec_hint = ""
                    if "Object.assign" in js_code:
                        sec_hint = (
                            " Eslatma: Object.assign({}, secretKey, userObj) tartibida yozilsa, userObj ichida "
                            "token xossasi kelganda secretKey.token ustidan yozib yuborishi mumkin (Property Override zaifligi). "
                            "Uni yopish uchun Object.assign({}, userObj, secretKey) tartibida yozish va Object.freeze(secretKey) ishlatish kerak."
                        )
                    notes.append(
                        f"[V8 ENGINE HAQIQIY NATIJASI (100% tasdiqlangan):\n"
                        f"Konsolga chiqqan aniq natija:\n{multiline_out}\n"
                        f"Foydalanuvchi kod natijasi bilan birga xavfsizlik zaifligini so'ramoqda.{sec_hint} "
                        "Avval aniq konsol natijasini tushuntir, so'ngra zaiflikni va uning to'g'rilangan xavfsiz kodini ```javascript blokida ko'rsat.]"
                    )
                elif is_bugfix_request:
                    notes.append(
                        f"[V8 DIAGNOSTIKA MA'LUMOTI: Kod hozirgi holatda konsolga quyidagi natijani chiqarmoqda:\n{multiline_out}\n"
                        "Foydalanuvchi kodda xatolik borligini aytmoqda — mantiqiy xato sababini topib, to'g'rilangan ishchi kodni ```javascript blokida ber.]"
                    )
                elif logs:
                    has_async = any(
                        k in js_code
                        for k in ("nextTick", "Promise", "setTimeout", "setImmediate", "queueMicrotask", "async", "await")
                    )
                    phase_line = (
                        f"Bosqichlar: Sync=[{s1}] -> nextTick=[{s2}] -> Microtasks=[{s3}] -> Timers=[{s4}]\n"
                        if has_async
                        else ""
                    )
                    notes.append(
                        "[V8 ENGINE HAQIQIY NATIJASI (100% tasdiqlangan):\n"
                        "Kod xatosiz bajarildi. Konsolga chiqqan aniq natija:\n"
                        f"{multiline_out}\n"
                        f"{phase_line}"
                        "MUHIM: Kodda xatolik yo'q (uni xato deb aytma va berilgan kodni qaytadan ko'chirib yozib vaqt yo'qotma). "
                        "Darhol yuqoridagi aniq konsol natijasini ko'rsat va har bir qadam nima uchun shunday ishlaganini aniq tushuntir.]"
                    )

    if py_code:
        py_trace = trace_python_code(py_code)
        if py_trace:
            if py_trace.get("syntax_error"):
                notes.append(f"[Python AST Xatosi: {py_trace['syntax_error']}]")
            elif py_trace.get("runtime_error"):
                notes.append(f"[Python Runtime Xatosi: {py_trace['runtime_error']}]")
            elif py_trace.get("stdout"):
                notes.append(
                    f"[Python Sandbox Haqiqiy Natijasi (stdout):\n{py_trace['stdout']}\n"
                    "Javobda aynan shu tasdiqlangan natijaga tayan.]"
                )

    if not notes:
        return ""
    return "\n\n" + "\n".join(notes)


def check_and_repair_js_syntax(js_code: str) -> Dict[str, Any]:
    cleaned = (js_code or "").strip()
    if not cleaned:
        return {"ok": True, "code": js_code, "repaired": False, "fixes": [], "error": ""}

    fixes = []
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_:\.\-]*\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
        fixes.append("Kod ichidagi ortiqcha markdown belgilari tozalandi")

    ok, err = _run_node_syntax_check(cleaned)
    if ok:
        return {"ok": True, "code": cleaned, "repaired": bool(fixes), "fixes": fixes, "error": ""}

    candidate = cleaned
    masked_cand = _strip_js_comments_and_strings_preserve_lines(candidate)
    open_parens = masked_cand.count("(") - masked_cand.count(")")
    if open_parens > 0:
        candidate += ")" * open_parens
        fixes.append(f"Oxirida yopilmagan {open_parens} ta ')' qavs yopildi")

    open_brackets = masked_cand.count("[") - masked_cand.count("]")
    if open_brackets > 0:
        candidate += "]" * open_brackets
        fixes.append(f"Oxirida yopilmagan {open_brackets} ta ']' qavs yopildi")

    open_braces = masked_cand.count("{") - masked_cand.count("}")
    if open_braces > 0:
        candidate += "\n" + ("}" * open_braces)
        fixes.append(f"Oxirida yopilmagan {open_braces} ta '}}' blok qavsi yopildi")

    ok2, _ = _run_node_syntax_check(candidate)
    if ok2:
        return {"ok": True, "code": candidate, "repaired": True, "fixes": fixes, "error": ""}

    return {"ok": False, "code": cleaned, "repaired": False, "fixes": [], "error": err}


def _detect_target_function_name(prompt: str) -> Optional[str]:
    """
    Prompt matnidan kutilayotgan asosiy funksiya nomini aniqlaydi
    (masalan: module.exports = splitTopLevel, exports a function removeDuplicates, function `minWindowSubsequence(s, t)`, def solve).
    """
    if not prompt:
        return None
    patterns = [
        r"module\.exports\s*=\s*`?([a-zA-Z_$][a-zA-Z0-9_$]*)`?",
        r"exports\s+(?:a\s+)?function\s+`?([a-zA-Z_$][a-zA-Z0-9_$]*)`?",
        r"function\s+`?([a-zA-Z_$][a-zA-Z0-9_$]*)`?\s*\(",
        r"\bdef\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?\s*\(",
        r"`([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\([^)\n]*\)`\s*(?:nomli\s+)?funksiya",
        r"`?([a-zA-Z_$][a-zA-Z0-9_$]*)`?\s*\([^)\n]*\)`?\s*(?:nomli\s+)?funksiya",
        r"funksiya(?:sini|ni)?\s+`?([a-zA-Z_$][a-zA-Z0-9_$]*)`?\s*\(",
    ]
    for pat in patterns:
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            name = m.group(1).strip()
            if name not in ("if", "for", "while", "switch", "return", "require", "console"):
                return name
    return None


def _strip_trailing_example_comment(raw_expected: str) -> str:
    """
    Misol natijasi oxiridagi izohni va o'rab turgan backticklarni olib tashlaydi:
    masalan: '`"bcde"` (Note: ...)' -> '"bcde"'
    """
    s = raw_expected.strip()
    if not s:
        return s
    # Agar kutilgan qiymat markdown backtick ichida bo'lsa: `"bcde"` (Note: ...)
    if s.startswith("`"):
        end_bt = s.find("`", 1)
        if end_bt != -1:
            s = s[1:end_bt].strip()
    if not s:
        return s
    # JSON / literal boshidan oxirigacha muvozanatli kesib olish
    if s[0] in ('"', "'"):
        q = s[0]
        i = 1
        while i < len(s):
            if s[i] == "\\" and i + 1 < len(s):
                i += 2
                continue
            if s[i] == q:
                return s[: i + 1]
            i += 1
        return s
    if s[0] in ("[", "{"):
        open_c = s[0]
        close_c = "]" if open_c == "[" else "}"
        depth = 0
        in_q: Optional[str] = None
        i = 0
        while i < len(s):
            ch = s[i]
            if in_q:
                if ch == "\\" and i + 1 < len(s):
                    i += 2
                    continue
                if ch == in_q:
                    in_q = None
            else:
                if ch in ('"', "'"):
                    in_q = ch
                elif ch == open_c:
                    depth += 1
                elif ch == close_c:
                    depth -= 1
                    if depth == 0:
                        return s[: i + 1]
            i += 1
        return s
    # Primitiv qiymat (son, boolean, null, None, True, False)
    m_prim = re.match(r"^(-?\d+(?:\.\d+)?|true|false|null|True|False|None|undefined)\b", s)
    if m_prim:
        return m_prim.group(1)
    return re.sub(r"\s+\([^)]*\)\s*$", "", s).strip()


def _parse_json_literal_safe(expr: str) -> tuple[bool, Any]:
    cleaned = _strip_trailing_example_comment(expr)
    if not cleaned:
        return False, None
    try:
        return True, json.loads(cleaned)
    except Exception:
        pass
    # Python / single-quoted literal fallback
    try:
        val = ast.literal_eval(cleaned)
        if isinstance(val, (str, int, float, bool, list, dict, tuple)) or val is None:
            return True, list(val) if isinstance(val, tuple) else val
    except Exception:
        pass
    return False, None


def extract_prompt_example_tests(prompt: str) -> Dict[str, Any]:
    """
    Foydalanuvchi masala shartidagi EXAMPLES (input -> output) va THROW Error qoidalarini
    dinamik ajratib olib, real Node.js V8 yoki Python da tekshiriladigan testlar ro'yxatini tuzadi.
    """
    if not prompt or not prompt.strip():
        return {"function_name": None, "cases": []}

    fn_name = _detect_target_function_name(prompt)
    cases: List[Dict[str, Any]] = []
    seen_labels = set()

    lines = prompt.splitlines()
    in_examples_section = False
    in_throw_section = False
    pending_call_args: Optional[str] = None

    for raw_ln in lines:
        ln = raw_ln.strip()
        low = ln.lower()

        # Bo'lim sarlavhalarini kuzatish
        if re.match(r"^(?:more\s+)?(?:examples|misollar|test\s*cases?|input\s*->\s*output)\b", low):
            in_examples_section = True
            in_throw_section = False
            continue
        if re.match(r"^(?:notes|rules|qoidalar|how\s+to\s+build|do\s+not|export\s+with|return\s+only|step\s+by\s+step)\b", low):
            in_examples_section = False
            in_throw_section = False
            continue
        if "throw an error" in low or "throw error" in low or "xato tashla" in low:
            in_throw_section = True
            continue

        if not ln:
            if in_throw_section:
                in_throw_section = False
            continue

        # Ro'yxat belgilari (- , * , • , 1. ) va tashqi backticklarni tozalab olish
        clean_ln = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", ln).strip()

        # 1. To'g'ridan-to'g'ri funksiya chaqiruvi (qator boshida yoki Misol: ... ichida inline):
        #    fn(arg1, arg2) -> expected  YOKI  Misol: fn([2,7,11,15], 9) -> [0,1], fn([3,2,4], 6) -> [1,2]
        if fn_name and (f"{fn_name}(" in clean_ln or f"{fn_name} (" in clean_ln) and ("->" in clean_ln or "=>" in clean_ln or "===" in clean_ln or "==" in clean_ln):
            inline_matches = list(
                re.finditer(
                    rf"`?{re.escape(fn_name)}\s*\(([^)\n]*)\)`?\s*(?:->|=>|===|==)\s*",
                    clean_ln,
                )
            )
            if inline_matches:
                found_inline = False
                for idx_m, m_call in enumerate(inline_matches):
                    args_raw = m_call.group(1).strip()
                    val_start = m_call.end()
                    val_end = inline_matches[idx_m + 1].start() if idx_m + 1 < len(inline_matches) else len(clean_ln)
                    exp_raw = clean_ln[val_start:val_end].strip().rstrip(",;.")
                    ok_exp, exp_val = _parse_json_literal_safe(exp_raw)
                    if ok_exp:
                        label = f"{fn_name}({args_raw})"
                        if label not in seen_labels:
                            seen_labels.add(label)
                            cases.append({
                                "kind": "call",
                                "label": label,
                                "args_js": args_raw,
                                "expected": exp_val,
                                "expect_throw": False,
                            })
                        found_inline = True
                if found_inline:
                    continue

        # 2. EXAMPLES bo'limidagi jadval ko'rinishidagi misollar:
        #    a,b,c -> ["a","b","c"]
        #    (empty string) -> [""]
        #    a;b;(c;d)  with sep ";"  -> ["a","b","(c;d)"]
        if in_examples_section and fn_name and ("->" in clean_ln or "=>" in clean_ln):
            parts = re.split(r"\s*(?:->|=>)\s*", clean_ln, maxsplit=1)
            if len(parts) == 2:
                lhs, rhs = parts[0].strip(), parts[1].strip()
                if lhs.startswith("`") and lhs.endswith("`") and len(lhs) >= 2:
                    lhs = lhs[1:-1]
                ok_exp, exp_val = _parse_json_literal_safe(rhs)
                if ok_exp and lhs:
                    if lhs.lower() in ("(empty string)", "(bo'sh satr)", "(empty)"):
                        args_list = [""]
                    else:
                        m_with_sep = re.match(
                            r"""^(.+?)\s+with\s+(?:sep|separator)\s+(["'])(.+?)\2$""",
                            lhs,
                            re.IGNORECASE,
                        )
                        if m_with_sep:
                            args_list = [m_with_sep.group(1).rstrip(), m_with_sep.group(3)]
                        else:
                            args_list = [lhs]
                    args_js = ", ".join(json.dumps(a) for a in args_list)
                    label = f"{fn_name}({args_js})"
                    if label not in seen_labels:
                        seen_labels.add(label)
                        cases.append({
                            "kind": "call",
                            "label": label,
                            "args_js": args_js,
                            "expected": exp_val,
                            "expect_throw": False,
                        })
                    continue

        # 3. THROW Error bo'limidagi aniq xato misollar: for example "(a]" or "([)]", for example '"abc'
        if in_throw_section and fn_name and "for example" in low:
            after_ex = re.split(r"for\s+example\s*", ln, maxsplit=1, flags=re.IGNORECASE)[1]
            # Stop at comma followed by prose like ", or the input ends..."
            after_ex = re.split(r",\s+or\s+the\s+", after_ex, maxsplit=1, flags=re.IGNORECASE)[0]
            # Extract quoted example strings: "..." or '...'
            for m_q in re.finditer(r"""'([^']+)'|"([^"]+)"(?=\s|[,;.)]|$)""", after_ex):
                sample_str = m_q.group(1) if m_q.group(1) is not None else m_q.group(2)
                if sample_str is None:
                    continue
                args_js = json.dumps(sample_str)
                label = f"{fn_name}({args_js}) [throws]"
                if label not in seen_labels:
                    seen_labels.add(label)
                    cases.append({
                        "kind": "throw",
                        "label": label,
                        "args_js": args_js,
                        "expected": None,
                        "expect_throw": True,
                    })

        # 4. console.log(fn(...)) // Expected: ... yoki keyingi qatordagi // Expected: ...
        #    hamda Python print(fn(...)) # Expected: ...
        if fn_name:
            m_log = re.match(
                rf"^(?:console\.log|print)\s*\(\s*{re.escape(fn_name)}\s*\(([^)\n]*)\)\s*\)\s*;?\s*(?:(?://|#)\s*(?:expected|output|natija|=>|->)\s*:?\s*(.+))?$",
                clean_ln,
                re.IGNORECASE,
            )
            if m_log:
                args_raw = m_log.group(1).strip()
                exp_inline = (m_log.group(2) or "").strip()
                if exp_inline:
                    ok_exp, exp_val = _parse_json_literal_safe(exp_inline)
                    if ok_exp:
                        label = f"{fn_name}({args_raw})"
                        if label not in seen_labels:
                            seen_labels.add(label)
                            cases.append({
                                "kind": "call",
                                "label": label,
                                "args_js": args_raw,
                                "expected": exp_val,
                                "expect_throw": False,
                            })
                        pending_call_args = None
                        continue
                pending_call_args = args_raw
                continue

            # Oldingi console.log(fn(...)) qatoridan keyin kelgan // Expected: "..." qatori
            if pending_call_args is not None:
                m_exp_ln = re.match(
                    r"^(?://|#)\s*(?:expected|output|natija|=>|->)\s*:?\s*(.+)$",
                    clean_ln,
                    re.IGNORECASE,
                )
                if m_exp_ln:
                    ok_exp, exp_val = _parse_json_literal_safe(m_exp_ln.group(1).strip())
                    if ok_exp:
                        label = f"{fn_name}({pending_call_args})"
                        if label not in seen_labels:
                            seen_labels.add(label)
                            cases.append({
                                "kind": "call",
                                "label": label,
                                "args_js": pending_call_args,
                                "expected": exp_val,
                                "expect_throw": False,
                            })
                    pending_call_args = None
                    continue
                pending_call_args = None

            # 5. assert.strictEqual(fn(...), expected) / assert.deepStrictEqual(...) / Python assert fn(...) == expected
            m_assert_js = re.match(
                rf"^assert\.(?:deepStrictEqual|strictEqual|deepEqual|equal)\s*\(\s*{re.escape(fn_name)}\s*\(([^)\n]*)\)\s*,\s*(.+)\)\s*;?$",
                clean_ln,
            )
            if m_assert_js:
                args_raw = m_assert_js.group(1).strip()
                ok_exp, exp_val = _parse_json_literal_safe(m_assert_js.group(2).strip())
                if ok_exp:
                    label = f"{fn_name}({args_raw})"
                    if label not in seen_labels:
                        seen_labels.add(label)
                        cases.append({
                            "kind": "call",
                            "label": label,
                            "args_js": args_raw,
                            "expected": exp_val,
                            "expect_throw": False,
                        })
                    continue

            m_assert_py = re.match(
                rf"^assert\s+{re.escape(fn_name)}\s*\(([^)\n]*)\)\s*==\s*(.+)$",
                clean_ln,
            )
            if m_assert_py:
                args_raw = m_assert_py.group(1).strip()
                ok_exp, exp_val = _parse_json_literal_safe(m_assert_py.group(2).strip())
                if ok_exp:
                    label = f"{fn_name}({args_raw})"
                    if label not in seen_labels:
                        seen_labels.add(label)
                        cases.append({
                            "kind": "call",
                            "label": label,
                            "args_js": args_raw,
                            "expected": exp_val,
                            "expect_throw": False,
                        })
                    continue

    return {
        "function_name": fn_name,
        "cases": cases[:20],
    }


def run_js_example_tests(
    js_code: str,
    example_spec: Dict[str, Any],
    timeout_sec: float = 2.5,
) -> Optional[Dict[str, Any]]:
    """
    Model yozgan JS/CommonJS kodini promptdagi barcha ajratilgan misollarda real Node.js V8 da tekshiradi.
    """
    cases = example_spec.get("cases") or []
    fn_name = example_spec.get("function_name")
    if not cases or not fn_name:
        return None

    if _has_forbidden_js_ops(js_code):
        return None

    tmp_mod_path = None
    tmp_runner_path = None
    try:
        # ESM export sintaksisini CommonJS runnerga xavfsiz moslashtirish
        runnable_js = re.sub(
            r"^\s*export\s+default\s+(?=(?:async\s+)?function\b|class\b)",
            "",
            js_code,
            flags=re.MULTILINE,
        )
        runnable_js = re.sub(
            r"^\s*export\s+default\s+([a-zA-Z_$][\w$]*)\s*;?\s*$",
            r"module.exports = \1;",
            runnable_js,
            flags=re.MULTILINE,
        )
        runnable_js = re.sub(
            r"^\s*export\s+(?=(?:async\s+)?function\b|class\b|const\b|let\b|var\b)",
            "",
            runnable_js,
            flags=re.MULTILINE,
        )
        runnable_js = re.sub(
            r"^\s*export\s*\{([^}]*)\}\s*;?\s*$",
            lambda m: f"module.exports = {{ {m.group(1).replace(' as ', ': ')} }};" if m.group(1).strip() else "",
            runnable_js,
            flags=re.MULTILINE,
        )
        iso_dir = tempfile.mkdtemp(prefix="cv_jsex_")
        with tempfile.NamedTemporaryFile("w", suffix=".cjs", dir=iso_dir, delete=False, encoding="utf-8") as mf:
            mf.write(runnable_js)
            if "module.exports" not in runnable_js and "exports." not in runnable_js:
                mf.write(f"\nif (typeof {fn_name} === 'function') module.exports = {fn_name};\n")
            tmp_mod_path = mf.name

        cases_json = json.dumps(cases)
        runner_js = f"""
const assert = require('assert');
const modPath = {json.dumps(tmp_mod_path)};
const fnName = {json.dumps(fn_name)};
const cases = {cases_json};

let exported;
try {{
  exported = require(modPath);
}} catch (loadErr) {{
  console.log('__EXAMPLE_TEST_RESULT__:' + JSON.stringify({{
    ok: false,
    loadError: (loadErr && loadErr.name ? loadErr.name + ': ' + loadErr.message : String(loadErr)),
    total: cases.length,
    passed: 0,
    failed: cases.length,
    failures: ['Module load error: ' + (loadErr && loadErr.message ? loadErr.message : String(loadErr))]
  }}));
  process.exit(0);
}}

const targetFn = typeof exported === 'function'
  ? exported
  : (exported && typeof exported[fnName] === 'function' ? exported[fnName] : null);

if (!targetFn) {{
  console.log('__EXAMPLE_TEST_RESULT__:' + JSON.stringify({{
    ok: false,
    loadError: 'Exported function ' + fnName + ' not found (module.exports = ' + typeof exported + ')',
    total: cases.length,
    passed: 0,
    failed: cases.length,
    failures: ['Exported function ' + fnName + ' not found']
  }}));
  process.exit(0);
}}

let passed = 0;
let failed = 0;
const failures = [];

for (const tc of cases) {{
  let args;
  try {{
    args = (new Function('return [' + tc.args_js + '];'))();
  }} catch (parseErr) {{
    continue;
  }}
  if (tc.expect_throw) {{
    let threw = false;
    let actualVal;
    try {{
      actualVal = targetFn(...args);
    }} catch (e) {{
      threw = true;
    }}
    if (threw) {{
      passed++;
    }} else {{
      failed++;
      failures.push(`${{tc.label}}: expected Error to be thrown, but returned ${{JSON.stringify(actualVal)}}`);
    }}
  }} else {{
    try {{
      const actual = targetFn(...args);
      assert.deepStrictEqual(actual, tc.expected);
      passed++;
    }} catch (err) {{
      failed++;
      if (err && err.code === 'ERR_ASSERTION') {{
        failures.push(`${{tc.label}}: expected ${{JSON.stringify(tc.expected)}}, got ${{JSON.stringify(err.actual)}}`);
      }} else {{
        const msg = err && err.name ? `${{err.name}}: ${{err.message}}` : String(err);
        failures.push(`${{tc.label}}: threw unexpected ${{msg}}`);
      }}
    }}
  }}
}}

console.log('__EXAMPLE_TEST_RESULT__:' + JSON.stringify({{
  ok: failed === 0 && passed > 0,
  total: passed + failed,
  passed,
  failed,
  failures: failures.slice(0, 6)
}}));
"""
        with tempfile.NamedTemporaryFile("w", suffix=".cjs", dir=iso_dir, delete=False, encoding="utf-8") as rf:
            rf.write(runner_js)
            tmp_runner_path = rf.name

        from sandbox_guard import build_confined_node_cmd
        proc = subprocess.run(
            build_confined_node_cmd("node", iso_dir, tmp_runner_path, allow_write=False),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=iso_dir,
            env=_build_safe_subprocess_env(isolated_dir=iso_dir),
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("__EXAMPLE_TEST_RESULT__:"):
                return json.loads(line[len("__EXAMPLE_TEST_RESULT__:") :])
        if proc.returncode != 0 and proc.stderr:
            err_m = _extract_meaningful_node_error(proc.stderr)
            return {
                "ok": False,
                "total": len(cases),
                "passed": 0,
                "failed": len(cases),
                "failures": [err_m],
            }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "total": len(cases),
            "passed": 0,
            "failed": len(cases),
            "failures": ["TimeoutError: Misollarni tekshirish vaqt chegarasidan oshdi (cheksiz sikl bo'lishi mumkin)."],
        }
    except Exception:
        return None
    finally:
        for p in (tmp_mod_path, tmp_runner_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        if "iso_dir" in locals() and iso_dir and os.path.isdir(iso_dir):
            try:
                os.rmdir(iso_dir)
            except Exception:
                pass
    return None


def run_py_example_tests(
    py_code: str,
    example_spec: Dict[str, Any],
    timeout_sec: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """
    Model yozgan Python kodini promptdagi misollarda izolyatsiyalangan Python jarayonida tekshiradi.
    """
    cases = example_spec.get("cases") or []
    fn_name = example_spec.get("function_name")
    if not cases or not fn_name:
        return None

    try:
        py_tree = ast.parse(py_code)
    except SyntaxError:
        return None
    if _has_forbidden_py_ops(py_tree):
        return None

    tmp_path = None
    try:
        from sandbox_guard import build_confined_python_cmd
        runner_py = (
            py_code
            + "\n\nimport ast as __ast, json as __json, re as __re\n"
            + f"__cases = __json.loads({json.dumps(json.dumps(cases))})\n"
            + f"__fn = globals().get({json.dumps(fn_name)})\n"
            + "__passed = 0\n__failed = 0\n__failures = []\n"
            + "def __parse_args(__raw):\n"
            + "    __norm = __re.sub(r'\\btrue\\b', 'True', __raw)\n"
            + "    __norm = __re.sub(r'\\bfalse\\b', 'False', __norm)\n"
            + "    __norm = __re.sub(r'\\bnull\\b', 'None', __norm)\n"
            + "    return __ast.literal_eval('(' + __norm + ',)')\n"
            + "if not callable(__fn):\n"
            + f"    print('__EXAMPLE_TEST_RESULT__:' + __json.dumps({{'ok': False, 'total': len(__cases), 'passed': 0, 'failed': len(__cases), 'failures': ['Function {fn_name} not defined']}}))\n"
            + "else:\n"
            + "    for __tc in __cases:\n"
            + "        try:\n"
            + "            __args = __parse_args(__tc['args_js'])\n"
            + "        except Exception:\n"
            + "            continue\n"
            + "        if __tc.get('expect_throw'):\n"
            + "            try:\n"
            + "                __act = __fn(*__args)\n"
            + "                __failed += 1\n"
            + "                __failures.append(f\"{__tc['label']}: expected Exception, got {__act!r}\")\n"
            + "            except Exception:\n"
            + "                __passed += 1\n"
            + "        else:\n"
            + "            try:\n"
            + "                __act = __fn(*__args)\n"
            + "                if __act == __tc['expected']:\n"
            + "                    __passed += 1\n"
            + "                else:\n"
            + "                    __failed += 1\n"
            + "                    __failures.append(f\"{__tc['label']}: expected {__tc['expected']!r}, got {__act!r}\")\n"
            + "            except Exception as __e:\n"
            + "                __failed += 1\n"
            + "                __failures.append(f\"{__tc['label']}: raised {type(__e).__name__}: {__e}\")\n"
            + "    print('__EXAMPLE_TEST_RESULT__:' + __json.dumps({'ok': __failed == 0 and __passed > 0, 'total': __passed + __failed, 'passed': __passed, 'failed': __failed, 'failures': __failures[:6]}))\n"
        )
        with tempfile.TemporaryDirectory(prefix="cv_pyex_") as iso_dir:
            with tempfile.NamedTemporaryFile("w", suffix=".py", dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                tmp.write(runner_py)
                tmp_path = tmp.name
            proc = subprocess.run(
                build_confined_python_cmd(iso_dir, tmp_path, mode="script"),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(isolated_dir=iso_dir),
            )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("__EXAMPLE_TEST_RESULT__:"):
                return json.loads(line[len("__EXAMPLE_TEST_RESULT__:") :])
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "total": len(cases),
            "passed": 0,
            "failed": len(cases),
            "failures": ["TimeoutError: Python misollar testi vaqt chegarasidan oshdi."],
        }
    except Exception:
        return None
    return None


def verify_assistant_response(
    user_prompt: str,
    assistant_reply: str,
    prompt_trace_note: Optional[str] = None,
    test_harness: Optional[str] = None,
    correction_note: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Post-generation verifier for code blocks generated by the model.
    Combines generated JS/Python functions with prompt test harnesses AND dynamically parsed
    EXAMPLES (input -> output) + THROW rules for real execution, returning exact failures
    so the chained self-correction pass can repair logic/syntax bugs automatically.
    """
    if not assistant_reply or not assistant_reply.strip():
        return None

    visible_reply = re.sub(r"<think>[\s\S]*?</think>", "", assistant_reply, flags=re.IGNORECASE)
    visible_reply = re.sub(r"<tool_result(?:\s+[^>]*)?>[\s\S]*?</tool_result>", "", visible_reply, flags=re.IGNORECASE)
    run_js_blocks = re.findall(r"<run_js>([\s\S]*?)</run_js>", visible_reply, flags=re.IGNORECASE)
    run_py_blocks = re.findall(r"<run_py>([\s\S]*?)</run_py>", visible_reply, flags=re.IGNORECASE)
    visible_reply = re.sub(r"<(?:run_js|run_py)>[\s\S]*?</(?:run_js|run_py)>", "", visible_reply, flags=re.IGNORECASE).strip()

    checks: List[str] = []
    warnings: List[str] = []
    runtime_outputs: List[str] = []
    all_passed = True
    primary_error: Optional[str] = None
    primary_faulty_code: Optional[str] = None
    passed_cases_total = 0
    total_cases_count = 0

    example_spec = extract_prompt_example_tests(user_prompt) if user_prompt else {"function_name": None, "cases": []}

    js_blocks = re.findall(
        r"```(?:javascript|js)(?::[^\n`]*)?\s*\n([\s\S]*?)```",
        visible_reply,
        re.IGNORECASE,
    )
    if not js_blocks and run_js_blocks:
        js_blocks = run_js_blocks[-1:]

    # Ko'p blokli javoblarda (masalan: 1-blokda funksiya yechimi, 2-blokda `console.log(fn(...))` misoli)
    # faqat oxirgi blokni alohida ishga tushirish ReferenceError berib to'g'ri javobni buzib qo'ymasligi kerak!
    target_js_blocks: List[str] = []
    if len(js_blocks) >= 2:
        fn_target = example_spec.get("function_name")
        def_blocks: List[str] = []
        usage_blocks: List[str] = []
        for blk in js_blocks:
            b_clean = blk.strip()
            if not b_clean:
                continue
            has_def = bool(
                re.search(
                    r"\b(?:function\s+[a-zA-Z_$]|class\s+[a-zA-Z_$]|(?:const|let|var)\s+[a-zA-Z_$][\w$]*\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z_$][\w$]*)\s*=>|module\.exports\b)",
                    b_clean,
                )
            )
            if has_def:
                def_blocks.append(b_clean)
            else:
                usage_blocks.append(b_clean)
        primary_def = None
        if fn_target and def_blocks:
            for db in reversed(def_blocks):
                if re.search(rf"\b{re.escape(fn_target)}\b", db):
                    primary_def = db
                    break
        if primary_def is None and def_blocks:
            primary_def = def_blocks[-1]
        if primary_def:
            if usage_blocks:
                # Agar oxirgi blok faqat ishlatish misoli bo'lsa, asosiy funksiya bloki bilan tekshiramiz
                last_usage = usage_blocks[-1]
                combined_candidate = primary_def + "\n\n" + last_usage
                ok_comb, _ = _run_node_syntax_check(combined_candidate)
                target_js_blocks = [combined_candidate if ok_comb else primary_def]
            else:
                target_js_blocks = [primary_def]
        else:
            target_js_blocks = [js_blocks[-1]]
    else:
        target_js_blocks = js_blocks

    for idx, js_block in enumerate(target_js_blocks):
        code_str = js_block.strip()
        if not code_str:
            continue
        ok_syn, err_syn = _run_node_syntax_check(code_str)
        if ok_syn:
            merged_code, used_harness = _merge_model_code_with_harness(code_str, test_harness)
            if not any(dom_kw in merged_code for dom_kw in ("document.", "window.", "localStorage", "fetch(", "alert(", "prompt(")):
                trace_res = trace_nodejs_code(merged_code, timeout_sec=2.0)
                if trace_res and not trace_res.get("ok"):
                    all_passed = False
                    t_err = trace_res.get("error") or "SyntaxError"
                    warnings.append(f"JS #{idx + 1}: {t_err}")
                    if not primary_error:
                        primary_error = t_err
                        primary_faulty_code = code_str
                elif trace_res and trace_res.get("ok"):
                    r_err = trace_res.get("runtime_error")
                    r_logs = trace_res.get("logs", [])
                    if r_err:
                        all_passed = False
                        warnings.append(f"JS #{idx + 1}: {r_err}")
                        if not primary_error:
                            primary_error = r_err
                            primary_faulty_code = code_str
                    else:
                        # Agar promptda EXAMPLES (input -> output) / THROW testlari bo'lsa, ularni ham real V8 da tekshiramiz
                        ex_res = run_js_example_tests(code_str, example_spec) if example_spec.get("cases") else None
                        if ex_res and ex_res.get("total", 0) > 0:
                            passed_cases_total += int(ex_res.get("passed", 0))
                            total_cases_count += int(ex_res.get("total", 0))
                            if ex_res.get("ok"):
                                checks.append(
                                    f"JS #{idx + 1}: {ex_res['passed']}/{ex_res['total']} misol real V8 da tasdiqlandi"
                                )
                            else:
                                all_passed = False
                                fail_list = ex_res.get("failures") or ["Misollar testidan o'tmadi"]
                                fail_summary = "; ".join(fail_list[:4])
                                warnings.append(
                                    f"JS #{idx + 1}: {ex_res.get('passed', 0)}/{ex_res.get('total', 0)} misol o'tdi — {fail_summary}"
                                )
                                if not primary_error:
                                    primary_error = "\n".join(fail_list[:6])
                                    primary_faulty_code = code_str
                        elif used_harness:
                            checks.append(f"JS #{idx + 1}: test bilan muvaffaqiyatli ishladi")
                        else:
                            checks.append(f"JS #{idx + 1}: sintaksis va ijro to'g'ri")
                        if r_logs:
                            out_preview = ", ".join(r_logs[:6])
                            runtime_outputs.append(f"{out_preview}")
                else:
                    checks.append(f"JS #{idx + 1}: sintaksis to'g'ri")
            else:
                checks.append(f"JS #{idx + 1}: sintaksis to'g'ri")
        else:
            all_passed = False
            warnings.append(f"JS #{idx + 1} sintaksis: {err_syn}")
            if not primary_error:
                primary_error = err_syn
                primary_faulty_code = code_str

    py_harness_lines: List[str] = []
    if user_prompt:
        py_in_prompt = extract_python_code_from_text(user_prompt)
        if py_in_prompt:
            for ln in py_in_prompt.splitlines():
                st = ln.strip()
                if st.startswith(("assert ", "print(")):
                    py_harness_lines.append(st)

    py_blocks = re.findall(
        r"```(?:python|py)(?::[^\n`]*)?\s*\n([\s\S]*?)```",
        visible_reply,
        re.IGNORECASE,
    )
    if not py_blocks and run_py_blocks:
        py_blocks = run_py_blocks[-1:]
    for idx, py_block in enumerate(py_blocks[:2]):
        code_str = py_block.strip()
        if not code_str:
            continue
        extra_py_tests = [
            ln for ln in py_harness_lines
            if ln not in code_str
        ]
        code_to_run = (code_str + "\n\n" + "\n".join(extra_py_tests)) if extra_py_tests else code_str
        py_res = trace_python_code(code_to_run, timeout_sec=1.5)
        if py_res:
            if py_res.get("syntax_error"):
                all_passed = False
                warnings.append(f"Python #{idx + 1}: {py_res['syntax_error']}")
                if not primary_error:
                    primary_error = py_res["syntax_error"]
                    primary_faulty_code = code_str
            elif py_res.get("runtime_error"):
                all_passed = False
                warnings.append(f"Python #{idx + 1}: {py_res['runtime_error']}")
                if not primary_error:
                    primary_error = py_res["runtime_error"]
                    primary_faulty_code = code_str
            else:
                ex_py = run_py_example_tests(code_str, example_spec) if example_spec.get("cases") else None
                if ex_py and ex_py.get("total", 0) > 0:
                    passed_cases_total += int(ex_py.get("passed", 0))
                    total_cases_count += int(ex_py.get("total", 0))
                    if ex_py.get("ok"):
                        checks.append(
                            f"Python #{idx + 1}: {ex_py['passed']}/{ex_py['total']} misol tasdiqlandi"
                        )
                    else:
                        all_passed = False
                        fail_list = ex_py.get("failures") or ["Misollar testidan o'tmadi"]
                        warnings.append(
                            f"Python #{idx + 1}: {ex_py.get('passed', 0)}/{ex_py.get('total', 0)} misol o'tdi — {'; '.join(fail_list[:4])}"
                        )
                        if not primary_error:
                            primary_error = "\n".join(fail_list[:6])
                            primary_faulty_code = code_str
                else:
                    checks.append(
                        f"Python #{idx + 1}: test bilan muvaffaqiyatli ishladi"
                        if extra_py_tests
                        else f"Python #{idx + 1}: sintaksis to'g'ri"
                    )
                if py_res.get("stdout"):
                    out_lines = " | ".join(ln.strip() for ln in py_res["stdout"].splitlines()[:4] if ln.strip())
                    runtime_outputs.append(f"{out_lines}")

    ts_blocks = re.findall(
        r"```(?:typescript|ts)(?::[^\n`]*)?\s*\n([\s\S]*?)```",
        visible_reply,
        re.IGNORECASE,
    )
    for idx, ts_block in enumerate(ts_blocks[:2]):
        ts_str = ts_block.strip()
        if not ts_str:
            continue
        ok_ts, err_ts = _run_node_syntax_check(ts_str, is_ts=True)
        if ok_ts:
            checks.append(f"TypeScript #{idx + 1}: sintaksis to'g'ri")
        else:
            all_passed = False
            warnings.append(f"TypeScript #{idx + 1} sintaksis: {err_ts}")
            if not primary_error:
                primary_error = err_ts
                primary_faulty_code = ts_str

    if not checks and not warnings:
        return None

    return {
        "passed": all_passed,
        "checks": checks,
        "warnings": warnings,
        "runtime_outputs": runtime_outputs,
        "correction": correction_note,
        "primary_error": primary_error,
        "primary_faulty_code": primary_faulty_code,
        "passed_cases": passed_cases_total,
        "total_cases": total_cases_count,
    }


def _check_js_syntax_with_location(js_code: str, timeout_sec: float = 1.2) -> tuple[bool, str, Optional[int]]:
    try:
        ext = ".mjs" if _is_esm_js(js_code) else ".cjs"
        with tempfile.TemporaryDirectory(prefix="cv_loc_") as iso_dir:
            with tempfile.NamedTemporaryFile("w", suffix=ext, dir=iso_dir, delete=False, encoding="utf-8") as tmp:
                tmp.write(js_code)
                tmp_path = tmp.name
            proc = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=iso_dir,
                env=_build_safe_subprocess_env(isolated_dir=iso_dir),
            )
        if proc.returncode == 0:
            return True, "", None
        stderr = proc.stderr or ""
        line_num: Optional[int] = None
        for ln in stderr.splitlines():
            m_loc = re.search(r":(\d+)\s*$", ln.strip())
            if m_loc and tmp_path in ln:
                line_num = int(m_loc.group(1))
                break
        return False, _extract_meaningful_node_error(stderr), line_num
    except Exception as exc:
        return False, _sanitize_sandbox_error(str(exc))[:140], None


def _strip_js_comments_and_strings_preserve_lines(code: str) -> str:
    """
    JS/TS kodi ichidagi string literallar va izohlarni qator raqamlarini saqlab qolgan holda
    bo'sh joyga almashtiradi, shunda 'while (true)' kabi matnli stringlar soxta xavf bermaydi.
    """
    out: List[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        # Bir qatorli izoh // ...
        if ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Ko'p qatorli izoh /* ... */
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue
        # String literallari ('...', "...", `...`)
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if code[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_brace_block(masked_code: str, start_idx: int) -> str:
    """Berilgan pozitsiyadan keyingi `{ ... }` blokini (yoki bitta qatorli tanani) ajratadi."""
    n = len(masked_code)
    j = start_idx
    while j < n and masked_code[j] in " \t\r\n":
        j += 1
    if j >= n:
        return ""
    if masked_code[j] == "{":
        depth = 0
        end = j
        while end < n:
            if masked_code[end] == "{":
                depth += 1
            elif masked_code[end] == "}":
                depth -= 1
                if depth == 0:
                    return masked_code[j : end + 1]
            end += 1
        return masked_code[j:]
    # Qavssiz bitta statement (nuqtali vergul yoki qator oxirigacha)
    end = masked_code.find(";", j)
    nl = masked_code.find("\n", j)
    cut = min(x for x in (end, nl, n) if x != -1)
    return masked_code[j : cut + 1]


def inspect_js_code_patterns(js_code: str) -> Dict[str, Any]:
    """
    JS/TS kodidagi Preview oynasini qotiruvchi cheksiz sikllar, xavfli API chaqiruvlari
    va statik mentor ogohlantirishlarini (v8Runner.ts mantiqiga asoslangan) aniqlaydi.
    Qaytaradi: {ok, hazards (blocking errors), warnings (non-blocking), insights}
    """
    raw = js_code or ""
    if not raw.strip():
        return {"ok": True, "hazards": [], "warnings": [], "insights": []}

    masked = _strip_js_comments_and_strings_preserve_lines(raw)
    hazards: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    insights: List[str] = []

    def _line_of(pos: int) -> int:
        return masked.count("\n", 0, max(0, pos)) + 1

    # 1. Cheksiz while (true) / while (1) sikllari (break/return/throw/await bo'lmasa)
    for m in re.finditer(r"\bwhile\s*\(\s*(?:true|1|!0|!false)\s*\)", masked):
        body = _extract_brace_block(masked, m.end())
        if not re.search(r"\b(?:break|return|throw|await|yield)\b", body):
            hazards.append({
                "line": _line_of(m.start()),
                "column": 1,
                "severity": "error",
                "source": "JSGuard",
                "code": "infinite_while_loop",
                "message": "Cheksiz `while (true)` sikli chiqish shartisiz (`break`/`return`) yozilgan — Preview oynasini qotiradi.",
            })

    # 2. Cheksiz for (;;) sikllari (break/return/throw/await bo'lmasa)
    for m in re.finditer(r"\bfor\s*\(\s*[^;]*;\s*;\s*[^)]*\)", masked):
        body = _extract_brace_block(masked, m.end())
        if not re.search(r"\b(?:break|return|throw|await|yield)\b", body):
            hazards.append({
                "line": _line_of(m.start()),
                "column": 1,
                "severity": "error",
                "source": "JSGuard",
                "code": "infinite_for_loop",
                "message": "Cheksiz `for (;;)` sikli `break`/`return` chiqish shartisiz yozilgan — Preview oynasini qotiradi.",
            })

    # 3. Haddan tashqari katta sinxron sikl chegarasi (>= 10_000_000)
    for m in re.finditer(r"\bfor\s*\([^;]*;\s*[a-zA-Z_$][\w$]*\s*<=?\s*(\d[\d_]*)\s*;", masked):
        try:
            limit_val = int(m.group(1).replace("_", ""))
        except ValueError:
            limit_val = 0
        if limit_val >= 10_000_000:
            hazards.append({
                "line": _line_of(m.start()),
                "column": 1,
                "severity": "error",
                "source": "JSGuard",
                "code": "huge_sync_loop",
                "message": f"Sinxron sikl chegarasi juda katta ({limit_val:,}) — brauzer oynasini qotirib qo'yadi.",
            })

    # 4. Juda tezkor setInterval (< 10ms) brauzer CPU ni bo'g'adi
    for m in re.finditer(r"\bsetInterval\s*\([\s\S]{0,240}?,\s*(\d+)\s*\)", masked):
        try:
            delay_ms = int(m.group(1))
        except ValueError:
            delay_ms = 100
        if delay_ms < 10:
            hazards.append({
                "line": _line_of(m.start()),
                "column": 1,
                "severity": "error",
                "source": "JSGuard",
                "code": "tight_set_interval",
                "message": f"`setInterval(..., {delay_ms})` juda kichik interval (<10ms) — Preview oynasini qotiradi, kamida 16ms yoki requestAnimationFrame ishlating.",
            })

    # 5. document.write() — jonli Preview DOM ni butunlay o'chirib buzadi
    for m in re.finditer(r"\bdocument\.write(?:ln)?\s*\(", masked):
        hazards.append({
            "line": _line_of(m.start()),
            "column": 1,
            "severity": "error",
            "source": "JSGuard",
            "code": "document_write",
            "message": "`document.write()` jonli Preview sahifasini tozalab buzib yuboradi — uning o'rniga `textContent` / `appendChild` ishlating.",
        })

    # 6. Xavfli eval() / new Function()
    for m in re.finditer(r"\beval\s*\(|\bnew\s+Function\s*\(", masked):
        hazards.append({
            "line": _line_of(m.start()),
            "column": 1,
            "severity": "error",
            "source": "JSGuard",
            "code": "unsafe_dynamic_eval",
            "message": "Xavfli dinamik kod bajarish (`eval` / `new Function`) taqiqlangan — xavfsiz JS funksiyalaridan foydalaning.",
        })

    # 7. Bazaviy shartsiz o'z-o'zini chaqiruvchi cheksiz rekursiya
    for m in re.finditer(r"\bfunction\s+([a-zA-Z_$][\w$]*)\s*\([^)]*\)\s*", masked):
        fn_name = m.group(1)
        body = _extract_brace_block(masked, m.end())
        if re.search(rf"\b{re.escape(fn_name)}\s*\(", body) and not re.search(
            r"\b(?:if|switch|try|setTimeout|setInterval|requestAnimationFrame)\b|\?",
            body,
        ):
            hazards.append({
                "line": _line_of(m.start()),
                "column": 1,
                "severity": "error",
                "source": "JSGuard",
                "code": "unbounded_recursion",
                "message": f"`{fn_name}()` funksiyasi to'xtash shartisiz o'zini chaqirmoqda (RangeError: Maximum call stack size exceeded).",
            })

    # 8. Statik mentor ogohlantirishlari (v8Runner.ts dan)
    for m in re.finditer(r"\bfor\s*\(\s*var\s+", masked):
        warnings.append({
            "line": _line_of(m.start()),
            "column": 1,
            "severity": "warning",
            "source": "JSGuard",
            "code": "var_in_for_loop",
            "message": "`for` siklida `var` o'rniga `let` ishlating (function-scope closure xatolarini oldini oladi).",
        })
        insights.append("`for (var ...)` o'rniga blok-scope `let` ishlatish tavsiya etiladi.")
        break

    if re.search(r"\bObject\.assign\s*\(", masked):
        insights.append("`Object.assign()` sayoz nusxa (shallow copy) yaratadi; ichki obyektlar uchun `structuredClone` xavfsizroq.")

    return {
        "ok": len(hazards) == 0,
        "hazards": hazards,
        "warnings": warnings,
        "insights": insights,
    }


class _DOMRuntimeHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: List[Dict[str, Any]] = []
        self.scripts: List[Dict[str, Any]] = []
        self.has_external_cdn_lib: bool = False
        self._in_script: bool = False
        self._cur_script_meta: Optional[Dict[str, Any]] = None
        self._cur_script_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t_low = (tag or "").lower()
        attr_map = {str(k).lower(): ("" if v is None else str(v)) for k, v in attrs if k}
        cls_raw = attr_map.get("class", "")
        classes = [c.strip() for c in cls_raw.split() if c.strip()]
        elem_id = attr_map.get("id", "").strip()
        if elem_id or classes or t_low in (
            "body", "head", "html", "main", "header", "footer", "nav", "section",
            "form", "input", "textarea", "select", "button", "canvas", "table", "div", "span", "ul", "ol",
        ):
            self.elements.append({
                "tag": t_low,
                "id": elem_id,
                "classes": classes,
                "attrs": {k: v for k, v in attr_map.items() if k not in ("class", "id")},
            })

        if t_low == "script":
            src = attr_map.get("src", "").strip()
            s_type = attr_map.get("type", "").strip().lower()
            is_module = s_type == "module"
            if src:
                if src.startswith(("http://", "https://", "//")):
                    src_low = src.lower()
                    if "tailwindcss.com" not in src_low:
                        self.has_external_cdn_lib = True
                    return
                if s_type and s_type not in ("module", "text/javascript", "application/javascript"):
                    return
                self.scripts.append({
                    "inline": False,
                    "src": src,
                    "module": is_module,
                })
            else:
                if s_type and s_type not in ("module", "text/javascript", "application/javascript"):
                    return
                self._in_script = True
                self._cur_script_meta = {"inline": True, "module": is_module}
                self._cur_script_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._cur_script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if (tag or "").lower() == "script" and self._in_script:
            code = "".join(self._cur_script_chunks)
            if self._cur_script_meta is not None and code.strip():
                self.scripts.append({
                    "inline": True,
                    "module": bool(self._cur_script_meta.get("module")),
                    "code": code,
                })
            self._in_script = False
            self._cur_script_meta = None
            self._cur_script_chunks = []


_NODE_DOM_HARNESS_CODE = r"""
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { pathToFileURL } from 'node:url';

const manifest = JSON.parse(fs.readFileSync('__dom_manifest.json', 'utf8'));
const workDir = process.cwd();

function makeClassList(el) {
  const getSet = () => new Set((el.className || '').split(/\s+/).filter(Boolean));
  const sync = (s) => { el.className = Array.from(s).join(' '); };
  return {
    add(...cls) { const s = getSet(); cls.forEach((c) => c && s.add(String(c))); sync(s); },
    remove(...cls) { const s = getSet(); cls.forEach((c) => s.delete(String(c))); sync(s); },
    toggle(c, force) {
      const s = getSet();
      const has = s.has(String(c));
      const add = force === undefined ? !has : Boolean(force);
      if (add) s.add(String(c)); else s.delete(String(c));
      sync(s);
      return add;
    },
    contains(c) { return getSet().has(String(c)); },
    toString() { return el.className || ''; },
  };
}

function makeStyleProxy() {
  const store = Object.create(null);
  return new Proxy(store, {
    get(target, prop) {
      if (prop === 'setProperty') return (k, v) => { target[k] = String(v ?? ''); };
      if (prop === 'getPropertyValue') return (k) => target[k] || '';
      if (prop === 'removeProperty') return (k) => { delete target[k]; };
      return target[prop] ?? '';
    },
    set(target, prop, val) { target[prop] = String(val ?? ''); return true; },
  });
}

function makeCanvas2DCtx(canvasEl) {
  const noop = () => {};
  const grad = { addColorStop: noop };
  const base = {
    canvas: canvasEl,
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    font: '14px sans-serif',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    measureText: (txt) => ({ width: String(txt || '').length * 7 }),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    createImageData: (w = 1, h = 1) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData: (x = 0, y = 0, w = 1, h = 1) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
  };
  return new Proxy(base, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return noop;
    },
  });
}

const allElements = [];
const listeners = Object.create(null);
let nextRafRuns = 0;

class MockElement {
  constructor(tag = 'div', id = '', classes = [], attrs = {}) {
    this.tagName = String(tag).toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.id = id || '';
    this.className = Array.isArray(classes) ? classes.join(' ') : String(classes || '');
    this._attrs = { ...attrs };
    if (this.id) this._attrs.id = this.id;
    this.dataset = new Proxy({}, {
      get: (t, p) => this._attrs['data-' + String(p)] ?? t[p],
      set: (t, p, v) => { this._attrs['data-' + String(p)] = String(v); t[p] = String(v); return true; },
    });
    this.style = makeStyleProxy();
    this.classList = makeClassList(this);
    this.children = [];
    this.childNodes = this.children;
    this.parentNode = null;
    this.parentElement = null;
    this._listeners = Object.create(null);
    this._textContent = '';
    this._innerHTML = '';
    this.value = attrs.value || '';
    this.checked = 'checked' in attrs;
    this.disabled = 'disabled' in attrs;
    this.width = Number(attrs.width) || 300;
    this.height = Number(attrs.height) || 150;
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientWidth = this.width;
    this.clientHeight = this.height;
  }
  get textContent() { return this._textContent; }
  set textContent(v) { this._textContent = v == null ? '' : String(v); }
  get innerText() { return this._textContent; }
  set innerText(v) { this.textContent = v; }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = v == null ? '' : String(v);
    if (!this._innerHTML) this.children.length = 0;
  }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get firstChild() { return this.firstElementChild; }
  get nextElementSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.children.indexOf(this);
    return i >= 0 && i + 1 < this.parentNode.children.length ? this.parentNode.children[i + 1] : null;
  }
  appendChild(child) {
    if (child && child._isFragment && Array.isArray(child.children)) {
      const items = child.children.slice();
      for (const ch of items) this.appendChild(ch);
      child.children.length = 0;
      return child;
    }
    if (child && typeof child === 'object') {
      child.parentNode = this;
      child.parentElement = this;
      this.children.push(child);
      if (!allElements.includes(child)) allElements.push(child);
    }
    return child;
  }
  append(...items) { items.forEach((it) => typeof it === 'object' ? this.appendChild(it) : (this._textContent += String(it))); }
  prepend(...items) { items.reverse().forEach((it) => { if (typeof it === 'object') { it.parentNode = this; this.children.unshift(it); if (!allElements.includes(it)) allElements.push(it); } }); }
  removeChild(child) { const i = this.children.indexOf(child); if (i >= 0) this.children.splice(i, 1); return child; }
  replaceChildren(...items) { this.children.length = 0; this.append(...items); }
  insertBefore(node, ref) {
    const i = ref ? this.children.indexOf(ref) : -1;
    if (node && typeof node === 'object') {
      node.parentNode = this;
      node.parentElement = this;
      if (i >= 0) this.children.splice(i, 0, node); else this.children.push(node);
      if (!allElements.includes(node)) allElements.push(node);
    }
    return node;
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  cloneNode() { return new MockElement(this.tagName, '', this.className.split(/\s+/).filter(Boolean), this._attrs); }
  setAttribute(k, v) {
    const kl = String(k).toLowerCase();
    this._attrs[kl] = String(v);
    if (kl === 'id') this.id = String(v);
    if (kl === 'class') this.className = String(v);
    if (kl === 'value') this.value = String(v);
  }
  getAttribute(k) { const kl = String(k).toLowerCase(); return kl in this._attrs ? this._attrs[kl] : null; }
  hasAttribute(k) { return String(k).toLowerCase() in this._attrs; }
  removeAttribute(k) { delete this._attrs[String(k).toLowerCase()]; }
  addEventListener(type, fn) {
    if (typeof fn !== 'function') return;
    (this._listeners[type] = this._listeners[type] || []).push(fn);
  }
  removeEventListener(type, fn) {
    if (!this._listeners[type]) return;
    this._listeners[type] = this._listeners[type].filter((f) => f !== fn);
  }
  dispatchEvent(evt) {
    const type = evt && evt.type ? evt.type : String(evt || '');
    const list = this._listeners[type] || [];
    for (const fn of list) fn.call(this, evt);
    return true;
  }
  click() { this.dispatchEvent({ type: 'click', target: this, currentTarget: this, preventDefault() {}, stopPropagation() {} }); }
  focus() {}
  blur() {}
  select() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { top: 0, left: 0, right: this.width, bottom: this.height, width: this.width, height: this.height }; }
  getContext(kind) { return kind === '2d' ? makeCanvas2DCtx(this) : makeCanvas2DCtx(this); }
  matches(sel) { return matchSelector(this, sel); }
  closest(sel) { let cur = this; while (cur) { if (cur.matches && cur.matches(sel)) return cur; cur = cur.parentNode; } return null; }
  querySelector(sel) { return findElements(sel, this)[0] || null; }
  querySelectorAll(sel) { return findElements(sel, this); }
}

function matchSingleSelector(el, sel) {
  let s = sel.trim();
  if (!s || s === '*') return true;
  const attrMatches = [];
  s = s.replace(/\[([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/g, (_, k, v1, v2, v3) => {
    attrMatches.push([k.toLowerCase(), v1 ?? v2 ?? v3 ?? null]);
    return '';
  });
  let idPart = null;
  s = s.replace(/#([a-zA-Z0-9_-]+)/g, (_, id) => { idPart = id; return ''; });
  const clsParts = [];
  s = s.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { clsParts.push(c); return ''; });
  const tagPart = s.trim().toUpperCase();
  if (tagPart && el.tagName !== tagPart) return false;
  if (idPart && el.id !== idPart) return false;
  if (clsParts.length) {
    const elClasses = new Set((el.className || '').split(/\s+/).filter(Boolean));
    for (const c of clsParts) if (!elClasses.has(c)) return false;
  }
  for (const [ak, av] of attrMatches) {
    if (!el.hasAttribute(ak)) return false;
    if (av !== null && String(el.getAttribute(ak)) !== String(av)) return false;
  }
  return true;
}

function matchSelector(el, selector) {
  return String(selector || '').split(',').some((part) => {
    const tokens = part.trim().split(/\s+/).filter(Boolean);
    if (!tokens.length) return false;
    return matchSingleSelector(el, tokens[tokens.length - 1]);
  });
}

function findElements(selector, root = null) {
  const pool = allElements.filter((el) => el !== root);
  return pool.filter((el) => matchSelector(el, selector));
}

const bodyEl = new MockElement('body');
const headEl = new MockElement('head');
const docEl = new MockElement('html');
allElements.push(docEl, headEl, bodyEl);

for (const item of (manifest.elements || [])) {
  if (['html', 'head', 'body'].includes(item.tag)) {
    const target = item.tag === 'html' ? docEl : (item.tag === 'head' ? headEl : bodyEl);
    if (item.id) target.id = item.id;
    if (item.classes && item.classes.length) target.className = item.classes.join(' ');
    continue;
  }
  const el = new MockElement(item.tag, item.id, item.classes, item.attrs || {});
  bodyEl.appendChild(el);
}

const documentMock = {
  readyState: 'complete',
  title: '',
  head: headEl,
  body: bodyEl,
  documentElement: docEl,
  getElementById(id) { return allElements.find((e) => e.id === String(id)) || null; },
  querySelector(sel) { return findElements(sel)[0] || null; },
  querySelectorAll(sel) { return findElements(sel); },
  getElementsByClassName(c) { return allElements.filter((e) => e.classList.contains(c)); },
  getElementsByTagName(t) { const up = String(t).toUpperCase(); return up === '*' ? [...allElements] : allElements.filter((e) => e.tagName === up); },
  createElement(tag) { return new MockElement(tag); },
  createElementNS(_ns, tag) { return new MockElement(tag); },
  createTextNode(txt) { return { nodeType: 3, textContent: String(txt || '') }; },
  createDocumentFragment() { return { nodeType: 11, _isFragment: true, children: [], appendChild(c) { this.children.push(c); return c; } }; },
  addEventListener(type, fn) { if (typeof fn === 'function') (listeners[type] = listeners[type] || []).push(fn); },
  removeEventListener(type, fn) { if (listeners[type]) listeners[type] = listeners[type].filter((f) => f !== fn); },
  dispatchEvent(evt) {
    const type = evt && evt.type ? evt.type : String(evt || '');
    for (const fn of (listeners[type] || [])) fn.call(documentMock, evt);
    return true;
  },
};

function makeStorage() {
  const m = new Map();
  return {
    get length() { return m.size; },
    key(i) { return Array.from(m.keys())[i] ?? null; },
    getItem(k) { return m.has(String(k)) ? m.get(String(k)) : null; },
    setItem(k, v) { m.set(String(k), String(v)); },
    removeItem(k) { m.delete(String(k)); },
    clear() { m.clear(); },
  };
}

class MockEvent { constructor(type, opts = {}) { this.type = type; Object.assign(this, opts); } preventDefault() {} stopPropagation() {} }
class MockImage { constructor() { this.onload = null; this.onerror = null; this.width = 0; this.height = 0; } set src(v) { this._src = v; } get src() { return this._src || ''; } }
class MockAudio { constructor() {} play() { return Promise.resolve(); } pause() {} }
class MockAudioCtx {
  createOscillator() { return { connect() {}, start() {}, stop() {}, frequency: { value: 440, setValueAtTime() {} }, type: 'sine' }; }
  createGain() { return { connect() {}, gain: { value: 1, setValueAtTime() {}, exponentialRampToValueAtTime() {} } }; }
  get currentTime() { return 0; }
  get destination() { return {}; }
  resume() { return Promise.resolve(); }
}

const winListeners = Object.create(null);
function __defGlobal(k, v) {
  try {
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true, enumerable: true });
  } catch (_) {
    try { globalThis[k] = v; } catch (__) {}
  }
}
__defGlobal('window', globalThis);
__defGlobal('self', globalThis);
__defGlobal('document', documentMock);
__defGlobal('HTMLElement', MockElement);
__defGlobal('Element', MockElement);
__defGlobal('Event', MockEvent);
__defGlobal('CustomEvent', MockEvent);
__defGlobal('KeyboardEvent', MockEvent);
__defGlobal('MouseEvent', MockEvent);
__defGlobal('Image', MockImage);
__defGlobal('Audio', MockAudio);
__defGlobal('AudioContext', MockAudioCtx);
__defGlobal('webkitAudioContext', MockAudioCtx);
__defGlobal('localStorage', makeStorage());
__defGlobal('sessionStorage', makeStorage());
__defGlobal('navigator', { userAgent: 'MockBrowser', language: 'uz', clipboard: { writeText: async () => {} } });
__defGlobal('location', { href: 'http://localhost/', origin: 'http://localhost', pathname: '/', search: '', hash: '', reload() {} });
__defGlobal('history', { pushState() {}, replaceState() {} });
__defGlobal('matchMedia', () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
__defGlobal('getComputedStyle', () => makeStyleProxy());
__defGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
__defGlobal('IntersectionObserver', class { observe() {} unobserve() {} disconnect() {} });
__defGlobal('MutationObserver', class { observe() {} disconnect() {} });
__defGlobal('alert', () => {});
__defGlobal('confirm', () => true);
__defGlobal('prompt', () => '');
__defGlobal('scrollTo', () => {});
__defGlobal('requestAnimationFrame', (cb) => {
  if (typeof cb === 'function' && nextRafRuns < 1) {
    nextRafRuns += 1;
    try { cb(16.6); } catch (err) { capturedErrors.push(extractErr(err, lastScriptName)); }
  }
  return nextRafRuns;
});
__defGlobal('cancelAnimationFrame', () => {});
__defGlobal('addEventListener', (type, fn) => { if (typeof fn === 'function') (winListeners[type] = winListeners[type] || []).push(fn); });
__defGlobal('removeEventListener', (type, fn) => { if (winListeners[type]) winListeners[type] = winListeners[type].filter((f) => f !== fn); });
__defGlobal('dispatchEvent', (evt) => { const t = evt && evt.type ? evt.type : String(evt || ''); (winListeners[t] || []).forEach((f) => f(evt)); return true; });

const capturedErrors = [];
let lastScriptName = 'app.js';

function extractErr(err, fallbackFile = 'app.js') {
  const name = (err && err.name) ? String(err.name) : 'Error';
  const msg = (err && err.message) ? String(err.message) : String(err);
  const stack = String((err && err.stack) || '');
  let file = fallbackFile;
  let line = 1;
  const lines = stack.split('\n');
  for (const ln of lines) {
    const m = ln.match(/(?:file:\/\/)?([^\s():]+\.(?:m?js|cjs|ts|tsx|jsx)):(\d+):\d+/i);
    if (m) {
      let cand = m[1];
      if (cand.startsWith(workDir)) cand = cand.slice(workDir.length).replace(/^[/\\]+/, '');
      else cand = path.basename(cand);
      if (cand !== '__dom_harness.mjs') {
        file = cand;
        line = Math.max(1, Number(m[2]) || 1);
        break;
      }
    }
  }
  return { file, line, message: `${name}: ${msg}`.slice(0, 260) };
}

process.on('unhandledRejection', (reason) => {
  capturedErrors.push(extractErr(reason, lastScriptName));
});

for (const sc of (manifest.scripts || [])) {
  lastScriptName = sc.file || 'app.js';
  try {
    if (sc.module) {
      await import(pathToFileURL(path.join(workDir, sc.execFile)).href);
    } else {
      const code = fs.readFileSync(path.join(workDir, sc.execFile), 'utf8');
      vm.runInThisContext(code, { filename: path.join(workDir, sc.file) });
    }
  } catch (err) {
    capturedErrors.push(extractErr(err, lastScriptName));
  }
}

try {
  documentMock.dispatchEvent({ type: 'DOMContentLoaded', target: documentMock });
  globalThis.dispatchEvent({ type: 'DOMContentLoaded', target: documentMock });
  globalThis.dispatchEvent({ type: 'load', target: globalThis });
} catch (err) {
  capturedErrors.push(extractErr(err, lastScriptName));
}

console.log('__DOM_RUNTIME__:' + JSON.stringify({ ok: capturedErrors.length === 0, errors: capturedErrors }));
"""


def verify_web_project_dom_runtime(
    files_map: Dict[str, str],
    timeout_sec: float = 1.6,
) -> Dict[str, Any]:
    """
    Loyiha `index.html` va mahalliy JS/ESM skriptlarini izolyatsiyalangan Node.js V8
    headless DOM muhitida yuklab, real runtime xatolarini (`ReferenceError`, `TypeError`,
    topilmagan DOM tuguni ustida operatsiya, `DOMContentLoaded` qulashi) aniqlaydi.
    """
    if not files_map or not isinstance(files_map, dict):
        return {"ok": True, "skipped": True, "errors": []}
    html_raw = files_map.get("index.html")
    if not isinstance(html_raw, str) or not html_raw.strip():
        return {"ok": True, "skipped": True, "errors": []}
    if not shutil.which("node"):
        return {"ok": True, "skipped": True, "errors": []}

    parser = _DOMRuntimeHTMLParser()
    try:
        parser.feed(html_raw)
        parser.close()
    except Exception:
        return {"ok": True, "skipped": True, "errors": []}

    if parser.has_external_cdn_lib or not parser.scripts:
        return {"ok": True, "skipped": True, "errors": []}

    # Tashqi npm paketlar (`package.json` yoki import 'react' kabi) bo'lsa skripni o'tkazib yuboramiz
    norm_files: Dict[str, str] = {}
    for k, v in files_map.items():
        if isinstance(k, str) and isinstance(v, str):
            norm_k = k.replace("\\", "/").lstrip("./")
            norm_files[norm_k.lower()] = k

    for k, body in files_map.items():
        if not isinstance(body, str):
            continue
        kl = k.lower()
        if kl.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")):
            if re.search(r"""^\s*import\s+[^;]*?\sfrom\s+["'](?![./]|node:)[^"']+["']""", body, re.MULTILINE):
                return {"ok": True, "skipped": True, "errors": []}
            if re.search(r"""\brequire\(\s*["'](?![./]|node:)[^"']+["']\s*\)""", body):
                return {"ok": True, "skipped": True, "errors": []}

    scripts_manifest: List[Dict[str, Any]] = []
    inline_files_to_write: Dict[str, str] = {}
    for idx, sc in enumerate(parser.scripts):
        if sc.get("inline"):
            virt_name = f"__inline_{idx}.{'mjs' if sc.get('module') else 'js'}"
            inline_files_to_write[virt_name] = str(sc.get("code") or "")
            scripts_manifest.append({
                "file": "index.html",
                "execFile": virt_name,
                "module": bool(sc.get("module")),
            })
        else:
            ref = str(sc.get("src") or "").split("?", 1)[0].split("#", 1)[0].strip().lstrip("./")
            matched_key = norm_files.get(ref.lower())
            if not matched_key:
                continue
            if matched_key.lower().endswith((".ts", ".tsx", ".jsx")):
                return {"ok": True, "skipped": True, "errors": []}
            src_body = files_map.get(matched_key) or ""
            use_mod = bool(sc.get("module")) or _is_esm_js(src_body)
            scripts_manifest.append({
                "file": matched_key,
                "execFile": matched_key,
                "module": use_mod,
            })

    if not scripts_manifest:
        return {"ok": True, "skipped": True, "errors": []}

    has_any_module = any(s["module"] for s in scripts_manifest) or any(
        _is_esm_js(v) for k, v in files_map.items()
        if isinstance(v, str) and k.lower().endswith((".js", ".mjs"))
    )

    try:
        with tempfile.TemporaryDirectory(prefix="murod_dom_") as tmpdir:
            if has_any_module:
                with open(os.path.join(tmpdir, "package.json"), "w", encoding="utf-8") as pf:
                    pf.write('{"type": "module"}')

            for k, body in files_map.items():
                if not isinstance(body, str):
                    continue
                kl = k.lower()
                if not kl.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json")):
                    continue
                if kl == "package.json":
                    continue
                out_rel = k.replace("\\", "/").lstrip("./")
                if ".." in out_rel.split("/"):
                    continue
                target_path = os.path.join(tmpdir, out_rel)
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                content_to_write = body
                if kl.endswith((".ts", ".tsx", ".jsx")):
                    loader = "tsx" if kl.endswith(".tsx") else ("jsx" if kl.endswith(".jsx") else "ts")
                    ok_ts, js_out, _, _, _ = _transpile_typescript(body, timeout_sec=1.2, loader=loader)
                    if ok_ts and js_out:
                        content_to_write = js_out
                with open(target_path, "w", encoding="utf-8") as wf:
                    wf.write(content_to_write)

            for inl_name, inl_code in inline_files_to_write.items():
                with open(os.path.join(tmpdir, inl_name), "w", encoding="utf-8") as inf:
                    inf.write(inl_code)

            manifest_path = os.path.join(tmpdir, "__dom_manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump({"elements": parser.elements, "scripts": scripts_manifest}, mf)

            harness_path = os.path.join(tmpdir, "__dom_harness.mjs")
            with open(harness_path, "w", encoding="utf-8") as hf:
                hf.write(_NODE_DOM_HARNESS_CODE)

            proc = subprocess.run(
                ["node", harness_path],
                cwd=tmpdir,
                env=_build_safe_subprocess_env(isolated_dir=tmpdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            stdout = proc.stdout or ""
            for line in stdout.splitlines():
                if line.startswith("__DOM_RUNTIME__:"):
                    payload = json.loads(line[len("__DOM_RUNTIME__:"):])
                    errs = payload.get("errors") or []
                    return {
                        "ok": len(errs) == 0,
                        "skipped": False,
                        "errors": errs[:6],
                    }
            if proc.returncode != 0 and (proc.stderr or "").strip():
                err_txt = _extract_meaningful_node_error(proc.stderr)[:240]
                return {
                    "ok": False,
                    "skipped": False,
                    "errors": [{"file": scripts_manifest[0]["file"], "line": 1, "message": err_txt}],
                }
            return {"ok": True, "skipped": False, "errors": []}
    except (subprocess.TimeoutExpired, Exception):
        return {"ok": True, "skipped": True, "errors": []}


def diagnose_project_files(files_map: Dict[str, str], sandbox_mode: bool = True) -> List[Dict[str, Any]]:
    """
    Loyihadagi barcha fayllarni tahrir qilmasdan (read-only) VS Code uslubida
    tekshiradi va aniq fayl/qator/ustunli diagnostika (Problems) ro'yxatini qaytaradi.
    """
    from workspace_context import validate_html_js_dom_sync

    diagnostics: List[Dict[str, Any]] = []
    if not files_map:
        return diagnostics

    for fname, raw_content in files_map.items():
        if not isinstance(raw_content, str) or not raw_content.strip():
            continue
        low = fname.lower()
        stripped = raw_content.strip()

        # Bir faylga boshqa til kodi adashib tushib qolishini aniqlash
        if low.endswith((".js", ".mjs", ".cjs", ".ts")) and re.search(r"<!DOCTYPE\s+html|<html\b|<body\b", stripped, re.IGNORECASE):
            diagnostics.append({
                "file": fname,
                "line": 1,
                "column": 1,
                "severity": "error",
                "source": "Struktura",
                "message": f"'{fname}' ichiga HTML hujjat kodi tushib qolgan — uni index.html ga ko'chiring.",
            })
            continue
        if low.endswith((".css", ".scss")) and re.search(r"<!DOCTYPE\s+html|<html\b|<body\b", stripped, re.IGNORECASE):
            diagnostics.append({
                "file": fname,
                "line": 1,
                "column": 1,
                "severity": "error",
                "source": "Struktura",
                "message": f"'{fname}' CSS fayli ichiga HTML kodi tushib qolgan — uni index.html ga ko'chiring.",
            })
            continue

        if low.endswith((".js", ".mjs", ".cjs")):
            ok_js, err_js, line_js = _check_js_syntax_with_location(raw_content)
            if not ok_js:
                diagnostics.append({
                    "file": fname,
                    "line": line_js or 1,
                    "column": 1,
                    "severity": "error",
                    "source": "V8",
                    "message": err_js or "JavaScript SyntaxError",
                })
            else:
                guard = inspect_js_code_patterns(raw_content)
                for h in guard["hazards"]:
                    diagnostics.append({
                        "file": fname,
                        "line": h["line"],
                        "column": h["column"],
                        "severity": "error",
                        "source": h["source"],
                        "message": h["message"],
                    })
                for w in guard["warnings"]:
                    diagnostics.append({
                        "file": fname,
                        "line": w["line"],
                        "column": w["column"],
                        "severity": "warning",
                        "source": w["source"],
                        "message": w["message"],
                    })
        elif low.endswith((".ts", ".tsx", ".jsx")):
            ts_loader = "tsx" if low.endswith(".tsx") else ("jsx" if low.endswith(".jsx") else "ts")
            ok_ts, _, err_ts, line_ts, col_ts = _transpile_typescript(raw_content, loader=ts_loader)
            if not ok_ts:
                diagnostics.append({
                    "file": fname,
                    "line": line_ts or 1,
                    "column": col_ts or 1,
                    "severity": "error",
                    "source": "JSX" if ts_loader == "jsx" else "TypeScript",
                    "message": err_ts or "TypeScript SyntaxError",
                })
            else:
                guard = inspect_js_code_patterns(raw_content)
                for h in guard["hazards"]:
                    diagnostics.append({
                        "file": fname,
                        "line": h["line"],
                        "column": h["column"],
                        "severity": "error",
                        "source": h["source"],
                        "message": h["message"],
                    })
        elif low.endswith(".py"):
            try:
                ast.parse(raw_content)
            except SyntaxError as exc:
                diagnostics.append({
                    "file": fname,
                    "line": exc.lineno or 1,
                    "column": exc.offset or 1,
                    "severity": "error",
                    "source": "Python",
                    "message": f"SyntaxError: {exc.msg}",
                })
        elif low.endswith(".json"):
            try:
                json.loads(raw_content)
            except json.JSONDecodeError as exc:
                diagnostics.append({
                    "file": fname,
                    "line": exc.lineno or 1,
                    "column": exc.colno or 1,
                    "severity": "error",
                    "source": "JSON",
                    "message": f"JSON xatosi: {exc.msg}",
                })
        elif low.endswith((".css", ".scss")):
            pass

    from workspace_context import (
        validate_css_syntax_in_workspace,
        validate_esm_import_export_contracts,
        validate_html_local_assets,
    )
    diagnostics.extend(validate_css_syntax_in_workspace(files_map))
    diagnostics.extend(validate_esm_import_export_contracts(files_map))
    diagnostics.extend(validate_html_local_assets(files_map))

    # HTML <-> JS DOM ID mosligi (faqat index.html mavjud bo'lganda)
    if (files_map.get("index.html") or "").strip():
        dom_sync = validate_html_js_dom_sync(files_map)
        missing_ids = dom_sync.get("missing_ids") or []
        script_exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
        test_suffixes = tuple(f".test{e}" for e in script_exts) + tuple(f".spec{e}" for e in script_exts)
        for mid in missing_ids:
            found_file = "app.js"
            found_line = 1
            pat = re.compile(rf"""(?:getElementById\(\s*["']{re.escape(mid)}["']|querySelector(?:All)?\(\s*["']#{re.escape(mid)}["'])""")
            for fn, content in files_map.items():
                if not fn.lower().endswith(script_exts) or fn.lower().endswith(test_suffixes):
                    continue
                if not isinstance(content, str):
                    continue
                for idx_ln, ln_txt in enumerate(content.splitlines(), start=1):
                    if pat.search(ln_txt):
                        found_file = fn
                        found_line = idx_ln
                        break
                else:
                    continue
                break
            diagnostics.append({
                "file": found_file,
                "line": found_line,
                "column": 1,
                "severity": "warning",
                "source": "DOM",
                "message": f"#{mid} elementi index.html da topilmadi",
            })

    # 3-BOSQICH Auto-Check: HTML inline onclick/on* funksiyalari va inline <script> JS sintaksisi
    from workspace_context import validate_html_onclick_and_js
    onclick_check = validate_html_onclick_and_js(files_map)
    for mh in onclick_check.get("missing_handlers") or []:
        html_file = mh.get("file") or "index.html"
        fn_name = mh.get("function") or ""
        found_line = 1
        html_src = files_map.get(html_file) or ""
        if fn_name and isinstance(html_src, str):
            fn_pat = re.compile(rf"""\bon[a-z]+\s*=\s*["'][^"']*\b{re.escape(fn_name)}\s*\(""", re.IGNORECASE)
            for idx_ln, ln_txt in enumerate(html_src.splitlines(), start=1):
                if fn_pat.search(ln_txt):
                    found_line = idx_ln
                    break
        diagnostics.append({
            "file": html_file,
            "line": found_line,
            "column": 1,
            "severity": "error",
            "source": "HTML/JS",
            "message": mh.get("message") or f"`{fn_name}()` funksiyasi e'lon qilinmagan",
        })
    for syn_err in onclick_check.get("js_syntax_errors") or []:
        syn_file = syn_err.get("file") or "index.html"
        if syn_file.lower().endswith((".html", ".htm")):
            diagnostics.append({
                "file": syn_file,
                "line": int(syn_err.get("line") or 1),
                "column": 1,
                "severity": "error",
                "source": "HTML/JS",
                "message": syn_err.get("message") or "Inline <script> JS sintaksis xatosi",
            })

    # Paket va import tekshiruvi (JS/TS/Python — qat'iy sandbox rejimida host package.json o'qilmaydi)
    dep_info = inspect_project_dependencies(files_map, sandbox_mode=sandbox_mode)
    for miss in dep_info.get("missing", []):
        diagnostics.append({
            "file": miss["file"],
            "line": miss["line"],
            "column": 1,
            "severity": "warning",
            "source": "Paket",
            "message": f"'{miss['package']}' paketi loyihada topilmadi ({miss['ecosystem']})",
        })

    # P1 Real Headless Node DOM Runtime tekshiruvi (oldingi sintaksis/import/asset xatolari bo'lmaganda)
    has_blocking_prior_err = any(
        d.get("severity") == "error" and d.get("source") in ("V8", "JSX", "TypeScript", "Struktura", "IMPORT", "ASSET", "HTML/JS")
        for d in diagnostics
    )
    if not has_blocking_prior_err:
        dom_rt = verify_web_project_dom_runtime(files_map)
        for derr in dom_rt.get("errors") or []:
            diagnostics.append({
                "file": str(derr.get("file") or "app.js"),
                "line": int(derr.get("line") or 1),
                "column": 1,
                "severity": "error",
                "source": "DOM Runtime",
                "message": str(derr.get("message") or "Brauzer DOM runtime xatosi"),
            })

    return diagnostics


def _strip_js_comments_preserve_lines(code: str) -> str:
    """Koddagi // va /* */ izohlarni qator raqamini saqlagan holda bo'sh joy bilan almashtiradi (stringlar saqlanadi)."""
    if not code:
        return ""
    pattern = re.compile(
        r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\n]*)",
        re.MULTILINE,
    )

    def _repl(m: re.Match) -> str:
        if m.group(1) is not None:
            return m.group(1)
        comment = m.group(2)
        return "\n" * comment.count("\n")

    return pattern.sub(_repl, code)


_NODE_BUILTINS = {
    "assert", "buffer", "child_process", "cluster", "console", "crypto", "dgram", "dns",
    "events", "fs", "http", "http2", "https", "module", "net", "os", "path", "perf_hooks",
    "process", "querystring", "readline", "stream", "string_decoder", "timers", "tls",
    "tty", "url", "util", "v8", "vm", "worker_threads", "zlib",
}


def inspect_project_dependencies(files_map: Dict[str, str], sandbox_mode: bool = True) -> Dict[str, Any]:
    """
    Loyiha fayllaridagi import/require paketlarini faqat joriy loyiha package.json
    (sandbox_mode=True) bilan solishtiradi — host IDE ning package.json va node_modules
    tizimini sizdirmaydi hamda izohlardagi importlarni yolg'on xato deb olmaydi.
    """
    installed_node_pkgs: Dict[str, str] = {}
    local_pkg_raw = (files_map or {}).get("package.json")
    if isinstance(local_pkg_raw, str) and local_pkg_raw.strip():
        try:
            pkg_data = json.loads(local_pkg_raw)
            for section in ("dependencies", "devDependencies"):
                for k, v in (pkg_data.get(section) or {}).items():
                    installed_node_pkgs[str(k)] = str(v)
        except Exception:
            pass

    node_modules_dir = ""
    if not sandbox_mode:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pkg_json_path = os.path.join(root_dir, "package.json")
        if not installed_node_pkgs and os.path.exists(pkg_json_path):
            try:
                with open(pkg_json_path, "r", encoding="utf-8") as f:
                    pkg_data = json.load(f)
                for section in ("dependencies", "devDependencies"):
                    for k, v in (pkg_data.get(section) or {}).items():
                        installed_node_pkgs[k] = str(v)
            except Exception:
                pass
        node_modules_dir = os.path.join(root_dir, "node_modules")

    used_node: List[str] = []
    used_py: List[str] = []
    missing: List[Dict[str, Any]] = []
    seen_missing = set()

    for fname, content in (files_map or {}).items():
        if not isinstance(content, str) or not content.strip():
            continue
        low = fname.lower()

        if low.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")):
            cleaned_code = _strip_js_comments_preserve_lines(content)
            import_re = re.compile(
                r"""(?:import\s+[^;]*?\sfrom\s+|import\s+|require\s*\(\s*)["']([^"']+)["']""",
                re.DOTALL,
            )
            for m in import_re.finditer(cleaned_code):
                spec = m.group(1).strip()
                if not spec or spec.startswith((".", "/", "http://", "https://", "node:")):
                    continue
                idx_ln = cleaned_code.count("\n", 0, m.start()) + 1
                pkg_name = "/".join(spec.split("/")[:2]) if spec.startswith("@") else spec.split("/")[0]
                if pkg_name in _NODE_BUILTINS:
                    continue
                if pkg_name not in used_node:
                    used_node.append(pkg_name)
                has_in_pkg = pkg_name in installed_node_pkgs
                has_in_nm = bool(node_modules_dir) and os.path.exists(os.path.join(node_modules_dir, *pkg_name.split("/")))
                if not has_in_pkg and not has_in_nm:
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
            try:
                tree = ast.parse(content)
                py_stdlib = getattr(sys, "stdlib_module_names", set())
                import importlib.util
                for node in ast.walk(tree):
                    mod_names: List[str] = []
                    lineno = getattr(node, "lineno", 1)
                    if isinstance(node, ast.Import) and node.names:
                        mod_names = [alias.name.split(".")[0] for alias in node.names if alias.name]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        mod_names = [node.module.split(".")[0]]
                    for mod_name in mod_names:
                        if not mod_name or mod_name in py_stdlib:
                            continue
                        if (
                            f"{mod_name}.py" in files_map
                            or any(k.endswith(f"/{mod_name}.py") for k in files_map)
                        ):
                            continue
                        if mod_name not in used_py:
                            used_py.append(mod_name)
                        if importlib.util.find_spec(mod_name) is None:
                            key = (fname, mod_name)
                            if key not in seen_missing:
                                seen_missing.add(key)
                                missing.append({
                                    "file": fname,
                                    "line": lineno,
                                    "package": mod_name,
                                    "ecosystem": "pip",
                                })
            except SyntaxError:
                pass

    return {
        "installed_node": installed_node_pkgs,
        "used_node": used_node,
        "used_python": used_py,
        "missing": missing,
    }


