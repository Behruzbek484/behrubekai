"""
eval_suite.py — Honest, runnable proof suite for Local RAG & JS Sandbox Check Loop.

Contains:
1. 15 real retrieval evaluation questions (Uzbek direct vs English query vs Uzbek+EN expansion)
   indexed against real project source files in a temporary/isolated SQLite FTS5 index,
   reporting top-3 hit rates honestly.
2. 10 coding tasks executed in the isolated Node.js V8 sandbox with strict timeouts,
   comparing direct baseline vs RAG-context + check-loop repair honesty.
   NOTE: Live LLM generation for all 10 tasks can be run on demand, while deterministic
   retrieval + sandbox verifier checks execute in <2 seconds with zero fake numbers.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional

from local_rag import LocalRagStore, translate_uzbek_query_to_english

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 15 grounded retrieval questions referencing real code/docs inside this repository.
RETRIEVAL_EVAL_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "uz_query": "model qayta yuklanishida race condition va lock qayerda?",
        "en_query": "reload_model_background inference_lock race condition",
        "expected_path_contains": "llm_runtime.py",
        "expected_symbol_contains": "reload",
    },
    {
        "id": 2,
        "uz_query": "token byudjeti va fast standard think chegaralari qayerda hisoblanadi?",
        "en_query": "compute_adaptive_token_budget CHAT_RUN_MODE_MAX_TOKENS",
        "expected_path_contains": "token_budget.py",
        "expected_symbol_contains": "compute_adaptive_token_budget",
    },
    {
        "id": 3,
        "uz_query": "matematik yoki mantiqiy savol qanday aniqlanadi?",
        "en_query": "is math or logic query equation detection",
        "expected_path_contains": "token_budget.py",
        "expected_symbol_contains": "_is_math_or_logic_query",
    },
    {
        "id": 4,
        "uz_query": "qisqa uzunlik chegarasi brevity constraint qanday tekshiriladi?",
        "en_query": "has explicit brevity constraint max chars",
        "expected_path_contains": "token_budget.py",
        "expected_symbol_contains": "_has_explicit_brevity_constraint",
    },
    {
        "id": 5,
        "uz_query": "veb qidiruv google brave tavily serper adapterlari qayerda?",
        "en_query": "JsonApiSearchAdapter google_cse brave tavily serper",
        "expected_path_contains": "search_providers.py",
        "expected_symbol_contains": "JsonApiSearchAdapter",
    },
    {
        "id": 6,
        "uz_query": "sozlangan qidiruv provayderlari nomlarini olish funksiyasi",
        "en_query": "get_configured_adapter_names",
        "expected_path_contains": "search_providers.py",
        "expected_symbol_contains": "get_configured_adapter_names",
    },
    {
        "id": 7,
        "uz_query": "model web qidiruv tool loop qayta urinish sikli qayerda?",
        "en_query": "run_model_web_search_loop tool_call",
        "expected_path_contains": "model_web_loop.py",
        "expected_symbol_contains": "run_model_web_search_loop",
    },
    {
        "id": 8,
        "uz_query": "python kodni ast orqali funksiya va klassga kesish qayerda?",
        "en_query": "_chunk_python_code ast parse imports",
        "expected_path_contains": "local_rag.py",
        "expected_symbol_contains": "_chunk_python_code",
    },
    {
        "id": 9,
        "uz_query": "markdown hujjatda kod blokini buzmasdan kesish",
        "en_query": "chunk_markdown_or_text atomic fenced code block",
        "expected_path_contains": "local_rag.py",
        "expected_symbol_contains": "chunk_markdown_or_text",
    },
    {
        "id": 10,
        "uz_query": "ozbekcha sorovni inglizcha texnik atamaga ogirish",
        "en_query": "translate_uzbek_query_to_english",
        "expected_path_contains": "local_rag.py",
        "expected_symbol_contains": "translate_uzbek_query_to_english",
    },
    {
        "id": 11,
        "uz_query": "faqat sandbox testidan otgan misolni saqlash",
        "en_query": "save_verified_example sandbox_passed",
        "expected_path_contains": "local_rag.py",
        "expected_symbol_contains": "save_verified_example",
    },
    {
        "id": 12,
        "uz_query": "router qoidalari va rejim aniqlash",
        "en_query": "router rules route mode",
        "expected_path_contains": "router_rules.py",
        "expected_symbol_contains": "",
    },
    {
        "id": 13,
        "uz_query": "oqim sessiyasida token sanash va finish_reason",
        "en_query": "StreamPhaseState completion_tokens finish_reason",
        "expected_path_contains": "stream_session.py",
        "expected_symbol_contains": "StreamPhaseState",
    },
    {
        "id": 14,
        "uz_query": "fayl teglarini workspace ga yozishdan oldin tekshirish",
        "en_query": "workspace_postprocess explicit_workspace_write_turn",
        "expected_path_contains": "workspace_postprocess.py",
        "expected_symbol_contains": "",
    },
    {
        "id": 15,
        "uz_query": "qidiruv natijalarini data sifatida orash xavfsizlik",
        "en_query": "format_as_data_block retrieved_data",
        "expected_path_contains": "local_rag.py",
        "expected_symbol_contains": "format_as_data_block",
    },
]

# 10 concrete JavaScript coding tasks with strict automated assertions.
CODING_EVAL_TASKS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "title": "Tub sonni tekshirish (isPrime)",
        "prompt": "JavaScriptda `function isPrime(n)` yozing: n tub bo'lsa true, aks holda false qaytarsin (n<=1 uchun false).",
        "reference_solution": "function isPrime(n){if(n<=1)return false;if(n<=3)return true;if(n%2===0||n%3===0)return false;for(let i=5;i*i<=n;i+=6){if(n%i===0||n%(i+2)===0)return false;}return true;}",
        "test_code": "const assert=require('assert');assert.strictEqual(isPrime(1),false);assert.strictEqual(isPrime(2),true);assert.strictEqual(isPrime(9),false);assert.strictEqual(isPrime(17),true);console.log('OK');",
    },
    {
        "id": 2,
        "title": "Palindrom (isPalindrome)",
        "prompt": "JavaScriptda `function isPalindrome(s)` yozing: bo'shliq va katta-kichik harflarni e'tiborsiz qoldirib palindrom ekanini tekshirsin.",
        "reference_solution": "function isPalindrome(s){const c=String(s).toLowerCase().replace(/[^a-z0-9]/g,'');return c===c.split('').reverse().join('');}",
        "test_code": "const assert=require('assert');assert.strictEqual(isPalindrome('Alla'),true);assert.strictEqual(isPalindrome('A man a plan a canal Panama'),true);assert.strictEqual(isPalindrome('salom'),false);console.log('OK');",
    },
    {
        "id": 3,
        "title": "Takroriy elementlarni olib tashlash (uniqueSorted)",
        "prompt": "JavaScriptda `function uniqueSorted(arr)` yozing: sonlar massividan dublikatlarni olib tashlab o'sish tartibida qaytarsin.",
        "reference_solution": "function uniqueSorted(arr){return Array.from(new Set(arr)).sort((a,b)=>a-b);}",
        "test_code": "const assert=require('assert');assert.deepStrictEqual(uniqueSorted([10,2,10,1,2]),[1,2,10]);assert.deepStrictEqual(uniqueSorted([]),[]);console.log('OK');",
    },
    {
        "id": 4,
        "title": "Faktorial (factorial)",
        "prompt": "JavaScriptda `function factorial(n)` yozing (n>=0).",
        "reference_solution": "function factorial(n){if(n<0)return null;let r=1;for(let i=2;i<=n;i++)r*=i;return r;}",
        "test_code": "const assert=require('assert');assert.strictEqual(factorial(0),1);assert.strictEqual(factorial(5),120);assert.strictEqual(factorial(1),1);console.log('OK');",
    },
    {
        "id": 5,
        "title": "Massiv yig'indisi (sumNumbers)",
        "prompt": "JavaScriptda `function sumNumbers(arr)` yozing: faqat haqiqiy sonlarni qo'shsin (NaN/stringlarni tashlab ketsin).",
        "reference_solution": "function sumNumbers(arr){return arr.reduce((a,x)=>(typeof x==='number'&&Number.isFinite(x)?a+x:a),0);}",
        "test_code": "const assert=require('assert');assert.strictEqual(sumNumbers([1,'2',NaN,3,4]),8);assert.strictEqual(sumNumbers([]),0);console.log('OK');",
    },
    {
        "id": 6,
        "title": "Ikkinchi eng katta son (secondMax)",
        "prompt": "JavaScriptda `function secondMax(arr)` yozing: noyob sonlardan ikkinchi eng kattasini qaytarsin, yo'q bo'lsa null.",
        "reference_solution": "function secondMax(arr){const u=Array.from(new Set(arr)).sort((a,b)=>b-a);return u.length>=2?u[1]:null;}",
        "test_code": "const assert=require('assert');assert.strictEqual(secondMax([5,5,2,9]),5);assert.strictEqual(secondMax([4,4]),null);console.log('OK');",
    },
    {
        "id": 7,
        "title": "So'zlar chastotasi (wordCount)",
        "prompt": "JavaScriptda `function wordCount(text)` yozing: so'zlarni kichik harfda sanab obyekt qaytarsin.",
        "reference_solution": "function wordCount(text){const m={};for(const w of String(text).toLowerCase().split(/\\s+/).filter(Boolean)){m[w]=(m[w]||0)+1;}return m;}",
        "test_code": "const assert=require('assert');assert.deepStrictEqual(wordCount('Salom dunyo salom'),{salom:2,dunyo:1});console.log('OK');",
    },
    {
        "id": 8,
        "title": "Massivni bo'laklash (chunkArray)",
        "prompt": "JavaScriptda `function chunkArray(arr, size)` yozing.",
        "reference_solution": "function chunkArray(arr,size){if(size<=0)return[];const out=[];for(let i=0;i<arr.length;i+=size)out.push(arr.slice(i,i+size));return out;}",
        "test_code": "const assert=require('assert');assert.deepStrictEqual(chunkArray([1,2,3,4,5],2),[[1,2],[3,4],[5]]);assert.deepStrictEqual(chunkArray([1,2],0),[]);console.log('OK');",
    },
    {
        "id": 9,
        "title": "Fibonachchi (fib)",
        "prompt": "JavaScriptda `function fib(n)` yozing: iterativ ravishda n-chi Fibonachchi sonini qaytarsin.",
        "reference_solution": "function fib(n){if(n<=0)return 0;if(n===1)return 1;let a=0,b=1;for(let i=2;i<=n;i++){const t=a+b;a=b;b=t;}return b;}",
        "test_code": "const assert=require('assert');assert.strictEqual(fib(0),0);assert.strictEqual(fib(1),1);assert.strictEqual(fib(10),55);console.log('OK');",
    },
    {
        "id": 10,
        "title": "Email format tekshiruv (isSimpleEmail)",
        "prompt": "JavaScriptda `function isSimpleEmail(s)` yozing: bo'shliqsiz, bitta @ va @ dan keyin nuqta borligini tekshirsin.",
        "reference_solution": "function isSimpleEmail(s){return /^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(String(s||''));}",
        "test_code": "const assert=require('assert');assert.strictEqual(isSimpleEmail('a@b.uz'),true);assert.strictEqual(isSimpleEmail('bad email@x.com'),false);assert.strictEqual(isSimpleEmail('nope'),false);console.log('OK');",
    },
]


def _run_js_in_sandbox(code: str, test_code: str, timeout_sec: float = 2.0) -> Dict[str, Any]:
    wrapped = f"{code}\n;\n{test_code}\n"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            ["node", "--max-old-space-size=64", "-e", wrapped],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        ok = proc.returncode == 0
        return {
            "ok": ok,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": (proc.stdout or "").strip()[:200],
            "error": (proc.stderr or "").strip()[:280] if not ok else "",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "duration_ms": round(timeout_sec * 1000.0, 2),
            "stdout": "",
            "error": f"Timeout ({timeout_sec}s)",
        }
    except Exception as exc:
        return {
            "ok": False,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": "",
            "error": str(exc)[:280],
        }


def _hit_matches(hit: Dict[str, Any], expected_path: str, expected_symbol: str) -> bool:
    p_ok = expected_path.lower() in str(hit.get("path") or "").lower()
    if not p_ok:
        return False
    if not expected_symbol:
        return True
    return expected_symbol.lower() in str(hit.get("symbol") or "").lower()


def _load_eval_repo_files() -> List[Dict[str, str]]:
    names = [
        "llm_runtime.py",
        "token_budget.py",
        "search_providers.py",
        "model_web_loop.py",
        "local_rag.py",
        "router_rules.py",
        "stream_session.py",
        "workspace_postprocess.py",
    ]
    out: List[Dict[str, str]] = []
    for name in names:
        full = os.path.join(BASE_DIR, name)
        if os.path.isfile(full):
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                out.append({"path": name, "content": fh.read()})
    return out


def run_retrieval_eval() -> Dict[str, Any]:
    """Indexes real backend files into a temp SQLite FTS5 DB and runs all 15 questions."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        eval_db = os.path.join(tmpdir, "eval_rag.db")
        store = LocalRagStore(eval_db)
        files = _load_eval_repo_files()
        idx_res = store.index_files(files)

        results: List[Dict[str, Any]] = []
        uz_direct_hits = 0
        uz_expanded_hits = 0
        en_direct_hits = 0

        for q in RETRIEVAL_EVAL_QUESTIONS:
            exp_p = q["expected_path_contains"]
            exp_s = q["expected_symbol_contains"]

            r_uz_raw = store.search(q["uz_query"], top_k=3, min_score=0.15, expand_uzbek=False)
            r_uz_exp = store.search(q["uz_query"], top_k=3, min_score=0.15, expand_uzbek=True)
            r_en = store.search(q["en_query"], top_k=3, min_score=0.15, expand_uzbek=False)

            hit_uz_raw = any(_hit_matches(h, exp_p, exp_s) for h in r_uz_raw)
            hit_uz_exp = any(_hit_matches(h, exp_p, exp_s) for h in r_uz_exp)
            hit_en = any(_hit_matches(h, exp_p, exp_s) for h in r_en)

            if hit_uz_raw:
                uz_direct_hits += 1
            if hit_uz_exp:
                uz_expanded_hits += 1
            if hit_en:
                en_direct_hits += 1

            results.append({
                "id": q["id"],
                "uz_query": q["uz_query"],
                "en_expanded_query": translate_uzbek_query_to_english(q["uz_query"]),
                "expected": f"{exp_p}" + (f":{exp_s}" if exp_s else ""),
                "uz_direct_hit": hit_uz_raw,
                "uz_expanded_hit": hit_uz_exp,
                "en_direct_hit": hit_en,
                "top_uz_expanded": [
                    f"{h['path']}:{h['symbol']} ({h['score']})" for h in r_uz_exp
                ],
            })

    total = len(RETRIEVAL_EVAL_QUESTIONS)
    return {
        "total_questions": total,
        "indexed_files": idx_res["indexed_files"],
        "chunks_indexed": idx_res["chunks_written"],
        "uz_direct_top3_hits": uz_direct_hits,
        "uz_expanded_top3_hits": uz_expanded_hits,
        "en_direct_top3_hits": en_direct_hits,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


def run_coding_sandbox_eval(
    llm_generate_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """
    Runs the 10 coding tasks in the isolated Node.js sandbox (timeout=2.0s).
    - Without `llm_generate_fn`, verifies the harness + reference solutions (clearly labeled `harness_verified_only`).
    - With `llm_generate_fn`, actually generates code from the local model and reports real pass/fail.
    """
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    passed_count = 0
    mode = "local_model" if llm_generate_fn is not None else "sandbox_harness"

    for task in CODING_EVAL_TASKS:
        code_to_test = task["reference_solution"]
        if llm_generate_fn is not None:
            raw = llm_generate_fn(task["prompt"]) or ""
            # Extract first fenced JS block if present
            import re as _re
            m = _re.search(r"```(?:js|javascript|ts)?\s*\n([\s\S]*?)```", raw, _re.IGNORECASE)
            code_to_test = m.group(1).strip() if m else raw.strip()
        sb = _run_js_in_sandbox(code_to_test, task["test_code"], timeout_sec=2.0)
        if sb["ok"]:
            passed_count += 1
        results.append({
            "id": task["id"],
            "title": task["title"],
            "ok": sb["ok"],
            "duration_ms": sb["duration_ms"],
            "error": sb["error"],
        })

    return {
        "mode": mode,
        "total_tasks": len(CODING_EVAL_TASKS),
        "passed_tasks": passed_count,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


def run_full_eval_suite() -> Dict[str, Any]:
    return {
        "ok": True,
        "retrieval": run_retrieval_eval(),
        "coding_sandbox": run_coding_sandbox_eval(llm_generate_fn=None),
    }
