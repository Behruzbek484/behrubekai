"""
Shaxsiy AI Yordamchi va Kod Studiyasi Backend (FastAPI + Qwen3.5-4B GGUF + SQLite FTS5 + Hybrid RAG).
Asosiy imkoniyatlar:
1. Qwen3.5-4B (GGUF Q5_K_M) modeli (llama.cpp CPU + Flash Attention + Q8_0 KV-kesh + Prefix kesh).
2. Qat'iy 4 bosqichli konveyer (Router -> Brain majburiy tool calling -> Auto-Check -> Toza Stream).
3. Oflayn Hybrid RAG (SQLite FTS5 + TF-IDF) va uzluksiz suhbat xotirasi.
4. Ish muhiti fayllari (index.html, style.css, app.js) bilan integratsiya, patch-first tahrir va .ZIP yuklab olish.
"""

import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Dict, Any, Optional, Sequence, Tuple

_RAW_CPU_COUNT = max(2, os.cpu_count() or 4)
_DEFAULT_CPU_THREADS = str(max(2, _RAW_CPU_COUNT - 1) if _RAW_CPU_COUNT <= 4 else _RAW_CPU_COUNT)
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _DEFAULT_CPU_THREADS)
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, Response
from pydantic import BaseModel
from llama_cpp import Llama, StoppingCriteriaList

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from uzbek_nlp import (
    analyze_uzbek_query,
    build_uzbek_colloquial_hint,
    build_uzbek_intent_hint,
    is_trivial_greeting_or_noise,
    lookup_russian_tech_synonyms,
    normalize_uzbek_text,
    sanitize_uzbek_stream_token,
)
from code_verifier import (
    analyze_and_verify_code_in_prompt,
    check_and_repair_js_syntax,
    diagnose_project_files,
    extract_test_harness_from_prompt,
    is_implementation_task_prompt,
    run_code_snippet,
    verify_assistant_response,
)
from rag_engine import HybridUzbekRAGEngine
from chat_memory import (
    build_smart_chat_history as _chat_memory_build_history,
    build_unified_memory_block,
    is_memory_recall_query as _is_memory_recall_query,
    is_technical_or_coding_query,
    scrub_sycophantic_opener as _scrub_sycophantic_opener,
)
from user_profile import format_profile_for_prompt
from project_memory import format_project_memory_for_prompt
from inference_tuning import (
    PROMPT_LOOKUP_DRAFT_TOKENS,
    PROMPT_LOOKUP_MAX_OUTPUTS,
    PROMPT_LOOKUP_NGRAM_MIN,
    can_use_prompt_lookup_on_llm,
    compact_grounding_hints,
    compute_optimal_cpu_config,
    create_prompt_lookup_decoder,
    has_repetition_loop_window,
    patch_context_outputs_for_lookup,
    should_append_format_cue,
    should_append_math_rule,
)
from sql_engine import (
    init_db,
    get_app_setting,
    set_app_setting,
    search_fts5_knowledge,
    log_interaction,
    save_chat_message,
    create_chat_message_returning_id,
    update_chat_message_by_id,
    delete_chat_message_by_id,
    delete_chat_message_and_sync_memory,
    pop_last_assistant_message,
    get_last_assistant_message_record,
    get_latest_message_ids,
    merge_continuation_text,
    update_last_assistant_message,
    get_chat_history,
    search_chat_fts5_memory,
    get_authorized_session_ids,
    search_authorized_chat_history,
    get_project_memory,
    save_project_memory,
    update_project_memory_from_turn,
    list_chat_sessions,
    clear_chat_history,
    update_and_get_session_memory_structured,
    sync_session_chat_and_memory,
    get_user_profile,
    save_user_profile,
    update_user_profile_from_message,
    rebuild_user_profile_from_all_chats,
    reset_user_profile,
    get_all_projects,
    get_project_by_id,
    get_project_by_chat_id,
    save_project,
    rename_project,
    get_project_snapshots,
    create_manual_snapshot,
    restore_project_snapshot,
    delete_project,
    build_project_zip_bytes,
    import_workspace_items_to_project,
    verify_and_repair_project_files,
    get_training_samples,
    add_training_sample,
    delete_training_sample,
    export_dataset_jsonl_bytes,
    get_unsloth_training_script,
)
from workspace_context import (
    SAFE_PROJECT_EXT_PATTERN,
    apply_search_replace_patches,
    build_selective_workspace_context,
    extract_filename_from_context,
    is_large_existing_file,
    merge_project_decision_memory,
    normalize_project_filename,
    strip_outer_markdown_fences,
    validate_html_js_dom_sync,
)
import inspect
import offline_rag_db as _offline_rag_db
from web_search import (
    DEFAULT_WEB_TIMEOUT_SEC,
    EMPTY_WEB_SEARCH_WEB_CONTEXT,
    MAX_WEB_SEARCH_TIMEOUT_SEC,
    MIN_WEB_SEARCH_TIMEOUT_SEC,
    is_followup_search_command,
    live_web_search,
    normalize_web_timeout_sec,
    resolve_contextual_search_query,
    test_web_search_connectivity,
    format_web_context_block,
)
import web_search as _web_search_mod
from ephemeral_search import ephemeral_web_search as _ephemeral_deep_web_search
from search_orchestrator import SearchOrchestrator, canonicalize_url as _canonicalize_search_url
from wikidata_provider import wikidata_search_provider as _default_wikidata_provider
from extra_search_providers import (
    openalex_search_provider as _default_openalex_provider,
    mdn_docs_search_provider as _default_mdn_provider,
)
from session_web_cache import (
    delete_session_web_cache,
    get_session_topic_digests,
    pack_hits_to_token_budget,
)
from model_web_loop import ModelWebLoopResult, run_model_web_search_loop
from phase3_tool_loop import (
    Phase3LoopResult,
    resolve_phase3_target_scope,
    run_phase3_readonly_tool_loop,
)
from stream_session import (
    StreamPhaseState,
    StreamReplyPersister,
    StreamTraceEmitter,
    run_stream_phase_loop,
)
from workspace_postprocess import (
    WorkspacePostprocessResult,
    run_workspace_postprocessing,
)
from stream_grounding import (
    GroundingRetrievalResult,
    PreflightGroundingResult,
    build_preflight_and_workspace_grounding,
    run_grounding_retrieval_stage,
)

wikidata_search_provider = _default_wikidata_provider
openalex_search_provider = _default_openalex_provider
mdn_docs_search_provider = _default_mdn_provider
from sandbox import WorkspaceSandbox, audit_code_blocks_lightweight
from agent_tools import AgentToolset
from tool_permissions import (
    ChatHistoryReadOnlyToolset,
    HostRepoReadOnlyToolset,
    TOOL_SCOPE_CHAT_MEMORY,
    TOOL_SCOPE_HOST_REPO,
    TOOL_SCOPE_VIRTUAL,
    permission_manager,
)
from react_agent import (
    KNOWN_TOOL_NAMES,
    RateLimitGuard,
    _claims_unapplied_code_fix,
    _extract_first_runnable_fenced_code,
    extract_model_knowledge_tool_calls,
    extract_model_web_search_queries,
    is_ephemeral_code_execution_request,
    parse_tool_calls,
    resolve_react_max_steps_for_mode,
    run_react_agent_loop,
    strip_tool_call_tags,
)
from pipeline_router import (
    CUSTOM_PROMPT_GROUNDING_GUARD,
    DAVOM_ET_CONTINUE_HINT,
    FAST_RAG_MAX_CHARS,
    FAST_RAG_MAX_DOCS,
    FAST_WEB_TIMEOUT_SEC,
    MAX_ACTIVE_HISTORY_MESSAGES,
    MAX_ACTIVE_HISTORY_TAIL,
    MAX_CHAT_MEMORY_CHARS,
    MAX_FACTUAL_RAG_CHARS,
    MAX_RAG_CONTEXT_CHARS,
    MAX_RAG_DOCS,
    MAX_TECH_RAG_CHARS,
    MAX_TECH_RAG_DOCS,
    MIN_GENERATION_RESERVE_TOKENS,
    MIN_VALID_SYSTEM_PROMPT_LEN,
    MODEL_WEB_SEARCH_TOOL_HINT,
    SOFT_STOP_CONTINUE_OFFER_TEXT,
    SOFT_STOP_REMINDER_NOTE,
    STATIC_LAYER1_SYSTEM_PROMPT,
    UNCLOSED_CODE_GRACE_TOKENS,
    build_model_search_tool_hint,
    classify_chat_profile,
    classify_rag_domain,
    compute_soft_stop_4096_limit,
    enforce_4096_context_budget,
    ensure_studio_awareness_in_system_prompt,
    apply_rag_entity_specificity_filter,
    filter_and_pack_rag_results,
    format_concise_error_message,
    format_tashkent_time_prefix,
    format_tashkent_year_hint,
    get_layer2_mode_rule,
    has_continue_offer_text,
    has_explicit_workspace_cue_words,
    is_explicit_continue_prompt,
    is_explicit_webapp_request as _is_explicit_webapp_request,
    is_host_repo_inspection_query,
    is_formal_letter_or_translation_or_coding,
    is_pure_historical_query,
    is_query_relevant_to_workspace,
    is_underspecified_creation_request,
    map_tool_or_event_to_ui_status,
    normalize_rag_query,
    resolve_system_prompt_placeholders,
    route_user_request,
    sanitize_system_prompt,
    select_active_history_window,
    should_attach_time_prefix,
    should_skip_rag,
    verify_and_reconcile_grounding_sources,
)
from turn_planner import (
    analyze_turn_signals,
    compute_model_rag_tool_enabled,
    compute_model_web_tool_enabled,
    plan_web_search,
    resolve_followup_search,
)

from image_ocr import (
    MAX_OCR_CHAT_IMAGES,
    MAX_OCR_IMAGE_BYTES,
    extract_text_from_base64,
    extract_text_from_image_bytes,
    format_ocr_results_for_prompt,
    is_ocr_available,
    parse_ocr_multipart,
)
from ide_workspace import (
    MAX_IDE_WORKSPACE_FILES,
    MAX_IDE_WORKSPACE_TOTAL_BYTES,
    apply_workspace_file_op,
    diff_workspace_files,
    extract_workspace_symbols,
    replace_in_workspace_files,
    sanitize_workspace_files_map,
    search_workspace_files,
)

app = FastAPI(title="Shaxsiy AI Yordamchi Backend", version="8.2.0")

LOCAL_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

_ALLOWED_LOCAL_ORIGIN_HOSTS = frozenset({
    "localhost:3000",
    "127.0.0.1:3000",
    "localhost:5173",
    "127.0.0.1:5173",
    "localhost:8765",
    "127.0.0.1:8765",
})

app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept", "X-Requested-With", "X-Stream-Request-Id"],
)


def _is_allowed_fastapi_mutation_origin(request: Request) -> bool:
    method = (request.method or "GET").upper()
    if method in ("GET", "HEAD", "OPTIONS"):
        return True
    raw_origin = str(request.headers.get("origin") or "").strip()
    if not raw_origin:
        # Non-browser / server-to-server / same-origin requests without Origin header
        return True
    if raw_origin.lower() == "null":
        # Sandboxed iframes have opaque "null" origin and must never invoke backend mutations
        return False
    try:
        parsed_origin = urllib.parse.urlparse(raw_origin)
        if parsed_origin.scheme not in ("http", "https") or not parsed_origin.netloc:
            return False
        origin_host = parsed_origin.netloc.lower()
    except Exception:
        return False
    if origin_host in _ALLOWED_LOCAL_ORIGIN_HOSTS:
        return True
    req_host = str(request.headers.get("host") or "").split(",")[0].strip().lower()
    fwd_host = str(request.headers.get("x-forwarded-host") or "").split(",")[0].strip().lower()
    return bool((req_host and origin_host == req_host) or (fwd_host and origin_host == fwd_host))


@app.middleware("http")
async def _backend_security_middleware(request: Request, call_next):
    if request.url.path.startswith("/api") and not _is_allowed_fastapi_mutation_origin(request):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "detail": "Ruxsat etilmagan manba (Origin) bloklandi."},
            headers={
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            },
        )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api") and "cache-control" not in response.headers:
        response.headers["Cache-Control"] = "no-store"
    return response


HF_GGUF_URL = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q5_K_M.gguf"
MODEL_NAME = "Qwen/Qwen3.5-2B (GGUF Q5_K_M)"
LOCAL_MODEL_FILENAME = "model_qwen35_2b_q5_k_m.gguf"
MODEL_CTX_SIZE = 8192
QWEN3_NO_THINK_PREFIX = "<think>\n\n</think>\n\n"
_MODEL_DOWNLOAD_LOCK = threading.Lock()
_MIN_GGUF_BYTES = 1_100_000_000
_COMPLETE_PART_BYTES = 1_430_000_000
RUNTIME_SETTINGS_PATH = os.path.join(BACKEND_DIR, "runtime_settings.json")
_RUNTIME_SETTINGS_LOCK = threading.RLock()
DEFAULT_RUNTIME_SETTINGS: Dict[str, Any] = {
    "web_search_enabled": True,
    "web_search_timeout_sec": float(DEFAULT_WEB_TIMEOUT_SEC),
    "model_path": "",
    "rag_db_path": "",
}
_RESERVED_INTERNAL_DB_NAMES = frozenset({
    "data.db",
    "data.db-wal",
    "data.db-shm",
    "session_web_cache.db",
    "session_web_cache.db-wal",
    "session_web_cache.db-shm",
})


def _allowed_runtime_file_roots() -> Tuple[str, ...]:
    project_root = os.path.dirname(BACKEND_DIR)
    roots = [
        os.path.realpath(BACKEND_DIR),
        os.path.realpath(project_root),
        os.path.realpath(tempfile.gettempdir()),
    ]
    deduped: List[str] = []
    for r in roots:
        if r and r not in deduped:
            deduped.append(r)
    return tuple(deduped)


def _is_path_within_allowed_runtime_roots(candidate_path: str) -> bool:
    if not candidate_path:
        return False
    real_cand = os.path.realpath(candidate_path)
    for root in _allowed_runtime_file_roots():
        try:
            if os.path.commonpath([real_cand, root]) == root and real_cand != root:
                return True
        except ValueError:
            continue
    return False


def _resolve_runtime_candidate_path(raw_path: Optional[str]) -> str:
    clean = str(raw_path or "").strip()
    if not clean:
        return ""
    norm = os.path.normpath(clean)
    if os.path.isabs(norm):
        return norm
    cand_backend = os.path.normpath(os.path.join(BACKEND_DIR, norm))
    if os.path.exists(cand_backend):
        return cand_backend
    cand_root = os.path.normpath(os.path.join(os.path.dirname(BACKEND_DIR), norm))
    if os.path.exists(cand_root):
        return cand_root
    return cand_backend


def _validate_runtime_file_path(
    raw_path: Optional[str],
    *,
    allowed_exts: tuple[str, ...],
    field_name: str,
) -> str:
    if raw_path is None:
        return ""
    clean = str(raw_path).strip()
    if not clean:
        return ""
    if "\x00" in clean or "\n" in clean or "\r" in clean:
        raise HTTPException(status_code=400, detail=f"{field_name} tarkibida taqiqlangan belgi bor.")
    if len(clean) > 512:
        raise HTTPException(status_code=400, detail=f"{field_name} juda uzun (maks 512 belgi).")
    # Path traversal segmentlarini qat'iy rad etish
    raw_parts = [p for p in clean.replace("\\", "/").split("/") if p]
    if any(p == ".." for p in raw_parts):
        raise HTTPException(status_code=400, detail=f"{field_name} ichida nisbiy '..' ko'chish yo'li ruxsat etilmaydi.")
    low = clean.lower()
    if not any(low.endswith(ext) for ext in allowed_exts):
        exts_txt = ", ".join(allowed_exts)
        raise HTTPException(status_code=400, detail=f"{field_name} faqat {exts_txt} kengaytmali fayl bo'lishi kerak.")
    resolved = _resolve_runtime_candidate_path(clean)
    if not _is_path_within_allowed_runtime_roots(resolved):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} faqat loyiha papkasi yoki ruxsat etilgan ishchi katalog ichida bo'lishi kerak.",
        )
    if field_name == "rag_db_path":
        base_low = os.path.basename(os.path.realpath(resolved)).lower()
        if base_low in _RESERVED_INTERNAL_DB_NAMES:
            raise HTTPException(
                status_code=400,
                detail="Tizimning ichki ma'lumotlar bazasini RAG bazasi sifatida ulash taqiqlangan.",
            )
    return os.path.normpath(clean)


def _apply_runtime_settings_side_effects(settings: Dict[str, Any]) -> None:
    timeout_val = normalize_web_timeout_sec(settings.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC))
    _web_search_mod.DEFAULT_WEB_TIMEOUT_SEC = timeout_val

    raw_rag = str(settings.get("rag_db_path") or "").strip()
    if raw_rag:
        resolved_rag = _resolve_runtime_candidate_path(raw_rag)
        base_low = os.path.basename(os.path.realpath(resolved_rag)).lower() if resolved_rag else ""
        if (
            resolved_rag
            and _is_path_within_allowed_runtime_roots(resolved_rag)
            and base_low not in _RESERVED_INTERNAL_DB_NAMES
            and os.path.isfile(resolved_rag)
        ):
            _offline_rag_db.RAG_DB_PATH_OVERRIDE = resolved_rag
        else:
            _offline_rag_db.RAG_DB_PATH_OVERRIDE = None
    else:
        _offline_rag_db.RAG_DB_PATH_OVERRIDE = None


def load_runtime_settings(settings_path: Optional[str] = None) -> Dict[str, Any]:
    path = settings_path or RUNTIME_SETTINGS_PATH
    with _RUNTIME_SETTINGS_LOCK:
        merged = dict(DEFAULT_RUNTIME_SETTINGS)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, dict):
                    if "web_search_enabled" in raw:
                        merged["web_search_enabled"] = bool(raw["web_search_enabled"])
                    if "web_search_timeout_sec" in raw:
                        merged["web_search_timeout_sec"] = normalize_web_timeout_sec(raw["web_search_timeout_sec"])
                    if isinstance(raw.get("model_path"), str):
                        merged["model_path"] = raw["model_path"].strip()
                    if isinstance(raw.get("rag_db_path"), str):
                        merged["rag_db_path"] = raw["rag_db_path"].strip()
            except Exception as exc:
                print(f"[Settings] runtime_settings.json o'qishda xatolik: {exc}", flush=True)
        _apply_runtime_settings_side_effects(merged)
        return merged


def save_runtime_settings(settings: Dict[str, Any], settings_path: Optional[str] = None) -> Dict[str, Any]:
    path = settings_path or RUNTIME_SETTINGS_PATH
    with _RUNTIME_SETTINGS_LOCK:
        clean = {
            "web_search_enabled": bool(settings.get("web_search_enabled", True)),
            "web_search_timeout_sec": normalize_web_timeout_sec(settings.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC)),
            "model_path": str(settings.get("model_path") or "").strip(),
            "rag_db_path": str(settings.get("rag_db_path") or "").strip(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
        _apply_runtime_settings_side_effects(clean)
        return clean


active_runtime_settings: Dict[str, Any] = load_runtime_settings()


def _detect_existing_model_path() -> tuple[str, bool]:
    cfg_model = str(active_runtime_settings.get("model_path") or "").strip()
    if cfg_model:
        resolved = _resolve_runtime_candidate_path(cfg_model)
        exists = bool(resolved and os.path.isfile(resolved) and os.path.getsize(resolved) > 0)
        return resolved, exists

    existing = _find_existing_model_candidate()
    if existing:
        return existing, True

    return os.path.join(BACKEND_DIR, LOCAL_MODEL_FILENAME), False


def _resolve_hf_hub_cache_roots() -> List[str]:
    roots: List[str] = []
    for raw_root in (
        os.environ.get("HF_HUB_CACHE") or "",
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else "",
        os.path.join(os.environ["XDG_CACHE_HOME"], "huggingface", "hub") if os.environ.get("XDG_CACHE_HOME") else "",
        os.path.expanduser("~/.cache/huggingface/hub"),
        "/root/.cache/huggingface/hub",
    ):
        clean = os.path.normpath(raw_root.strip()) if raw_root and raw_root.strip() else ""
        if clean and clean not in roots:
            roots.append(clean)
    return roots


def _find_existing_model_candidate() -> Optional[str]:
    env_model_path = (os.environ.get("QWEN_MODEL_PATH") or "").strip()
    if env_model_path:
        norm_env = os.path.normpath(env_model_path)
        if os.path.isfile(norm_env) and os.path.getsize(norm_env) > _MIN_GGUF_BYTES:
            return norm_env

    primary_path = os.path.join(BACKEND_DIR, LOCAL_MODEL_FILENAME)
    if os.path.isfile(primary_path) and os.path.getsize(primary_path) > _MIN_GGUF_BYTES:
        return primary_path

    # Dynamic HF cache lookup across HF_HUB_CACHE / HF_HOME / XDG_CACHE_HOME / ~/.cache / /root/.cache
    repo_folders = (
        "models--unsloth--Qwen3.5-2B-GGUF",
        "models--Qwen--Qwen3.5-2B-GGUF",
        "models--bartowski--Qwen_Qwen3.5-2B-GGUF",
        "models--unsloth--Qwen3.5-4B-GGUF",
        "models--Qwen--Qwen3.5-4B-GGUF",
        "models--bartowski--Qwen_Qwen3.5-4B-GGUF",
    )
    for hub_root in _resolve_hf_hub_cache_roots():
        for repo_folder in repo_folders:
            hf_dir = os.path.join(hub_root, repo_folder)
            if not os.path.isdir(hf_dir):
                continue
            for root, _, files in os.walk(hf_dir):
                for f in files:
                    fl = f.lower()
                    if fl.endswith(".gguf") and ("q5_k_m" in fl or "q4_k_m" in fl):
                        candidate = os.path.join(root, f)
                        if os.path.isfile(candidate) and os.path.getsize(candidate) > _MIN_GGUF_BYTES:
                            return candidate

    for legacy_name in ("model_qwen35_4b_q5_k_m.gguf", "model.gguf"):
        legacy_local_path = os.path.join(BACKEND_DIR, legacy_name)
        if os.path.isfile(legacy_local_path) and os.path.getsize(legacy_local_path) > _MIN_GGUF_BYTES:
            return legacy_local_path

    return None


def _build_runtime_settings_response(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cur = dict(settings or active_runtime_settings)
    resolved_model, model_exists = _detect_existing_model_path()
    cfg_rag = str(cur.get("rag_db_path") or "").strip()
    if cfg_rag:
        resolved_rag = _resolve_runtime_candidate_path(cfg_rag)
        rag_exists = bool(resolved_rag and os.path.isfile(resolved_rag))
    else:
        resolved_rag = _offline_rag_db.get_rag_db_path()
        rag_exists = bool(resolved_rag and os.path.isfile(resolved_rag))
    loaded_path = getattr(globals().get("runtime"), "loaded_model_path", None)
    return {
        "web_search_enabled": bool(cur.get("web_search_enabled", True)),
        "web_search_timeout_sec": normalize_web_timeout_sec(cur.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC)),
        "min_web_timeout_sec": MIN_WEB_SEARCH_TIMEOUT_SEC,
        "max_web_timeout_sec": MAX_WEB_SEARCH_TIMEOUT_SEC,
        "model_path": str(cur.get("model_path") or ""),
        "rag_db_path": cfg_rag,
        "resolved_model_path": resolved_model,
        "loaded_model_path": loaded_path or "",
        "model_exists": model_exists,
        "resolved_rag_db_path": resolved_rag,
        "rag_db_exists": rag_exists,
    }


def find_model_path(progress_cb=None) -> str:
    # Faqat chala qolgan vaqtinchalik `.part` fayllarni tozalaymiz; foydalanuvchining
    # mavjud `.gguf` modellarini (jumladan `backend/model.gguf`) HECH QACHON o'chirmaymiz.
    for stale_part in (
        "model_q4_k_m.gguf.part",
        "model_qwen3_8b_q4_k_m.gguf.part",
    ):
        part_path = os.path.join(BACKEND_DIR, stale_part)
        if os.path.isfile(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass

    # 0. Sozlamalarda ko'rsatilgan lokal GGUF yo'li (agar mavjud bo'lsa)
    cfg_model = str(active_runtime_settings.get("model_path") or "").strip()
    if cfg_model:
        cfg_candidate = _resolve_runtime_candidate_path(cfg_model)
        if cfg_candidate and os.path.isfile(cfg_candidate) and os.path.getsize(cfg_candidate) > 0:
            return cfg_candidate

    # 1. Mavjud lokal/env/HF keshdagi modelni yagona helper orqali tekshiramiz
    existing = _find_existing_model_candidate()
    if existing:
        return existing

    target_path = os.path.join(BACKEND_DIR, LOCAL_MODEL_FILENAME)
    with _MODEL_DOWNLOAD_LOCK:
        # Parallel chaqiruv bo'lsa, lock ichida qayta tekshiramiz
        existing_locked = _find_existing_model_candidate()
        if existing_locked:
            return existing_locked

        part_path = target_path + ".part"
        resume_pos = os.path.getsize(part_path) if os.path.exists(part_path) else 0

        # Agar qisman yuklangan fayl aslida to'liq bo'lsa, darhol asosiy nomga o'tkazamiz
        if resume_pos > _COMPLETE_PART_BYTES:
            os.replace(part_path, target_path)
            return target_path

        headers = {"User-Agent": "Mozilla/5.0"}
        if resume_pos > 0:
            headers["Range"] = f"bytes={resume_pos}-"
            print(
                f"[Backend] Qwen3.5-2B Q5_K_M yuklab olish davom ettirilmoqda (Range: {resume_pos / (1024*1024):.1f} MB dan): {HF_GGUF_URL}",
                flush=True,
            )
        else:
            print(f"[Backend] Qwen3.5-2B Q5_K_M model topilmadi, HuggingFace'dan yuklab olinmoqda: {HF_GGUF_URL}", flush=True)

        req = urllib.request.Request(HF_GGUF_URL, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=240)
        except urllib.error.HTTPError as http_err:
            if http_err.code == 416 and os.path.exists(part_path):
                if os.path.getsize(part_path) > _MIN_GGUF_BYTES:
                    os.replace(part_path, target_path)
                    return target_path
                try:
                    os.remove(part_path)
                except OSError:
                    pass
                resume_pos = 0
                req = urllib.request.Request(HF_GGUF_URL, headers={"User-Agent": "Mozilla/5.0"})
                resp = urllib.request.urlopen(req, timeout=240)
            else:
                raise

        with resp:
            status_code = getattr(resp, "status", 200)
            content_len = int(resp.headers.get("Content-Length") or 0)
            if status_code == 206 and resume_pos > 0:
                file_mode = "ab"
                downloaded = resume_pos
                total_len = resume_pos + content_len if content_len > 0 else 0
            else:
                file_mode = "wb"
                downloaded = 0
                total_len = content_len

            if progress_cb and downloaded > 0:
                progress_cb(downloaded, total_len)

            with open(part_path, file_mode) as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total_len)

        final_part_size = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if final_part_size < _MIN_GGUF_BYTES:
            raise IOError(
                f"Yuklab olingan model fayli to'liq emas ({final_part_size / (1024*1024):.1f} MB). "
                "Tarmoq uzilgan bo'lishi mumkin — keyingi urinishda davom ettiriladi."
            )

        os.replace(part_path, target_path)
        return target_path


from llm_runtime import (
    LlamaCppRuntime,
    _LlamaEvalCancelled,
    configure_runtime_defaults,
)


def _set_model_ctx_size(value: int) -> None:
    global MODEL_CTX_SIZE
    MODEL_CTX_SIZE = int(value)


configure_runtime_defaults(
    backend_dir=BACKEND_DIR,
    ctx_size_fn=lambda: MODEL_CTX_SIZE,
    on_ctx_size_change=_set_model_ctx_size,
    default_system_prompt_fn=lambda: DEFAULT_SYSTEM_PROMPT,
    repeat_last_n_fn=lambda: GEN_REPEAT_LAST_N,
    prompt_lookup_ngram_min=PROMPT_LOOKUP_NGRAM_MIN,
    prompt_lookup_draft_tokens=PROMPT_LOOKUP_DRAFT_TOKENS,
    prompt_lookup_max_outputs=PROMPT_LOOKUP_MAX_OUTPUTS,
    find_model_path_fn=lambda progress_cb=None: find_model_path(progress_cb=progress_cb),
    llama_cls_fn=lambda: Llama,
)


init_db()
runtime = LlamaCppRuntime()
hybrid_rag = HybridUzbekRAGEngine()
chat_rate_limiter = RateLimitGuard(
    session_window_sec=15.0,
    session_max_requests=60,
    global_window_sec=15.0,
    global_max_requests=150,
    min_gap_sec=0.0,
)
terminal_rate_limiter = RateLimitGuard(
    session_window_sec=10.0,
    session_max_requests=180,
    global_window_sec=10.0,
    global_max_requests=400,
    min_gap_sec=0.0,
)

# Qwen3.5-4B uchun 100% statik 1-QATLAM (KV-cache / LlamaRAMCache prefix hit barqaror):
DEFAULT_SYSTEM_PROMPT = STATIC_LAYER1_SYSTEM_PROMPT

CONTINUATION_PROMPT_ADDON = (
    "\n\n[Davom ettirish]: Avvalgi javob to'xtab qolgan. Takrorlamasdan, aynan to'xtagan joydan davom ettirib yakunla."
)


def _sanitize_system_prompt(raw: Optional[str]) -> str:
    """1-BOSQICH: Bazada saqlangan '.' kabi buzuq/qisqa (<30 belgi) system_prompt qiymatlarini
    e'tiborsiz qoldirib, avtomatik DEFAULT_SYSTEM_PROMPT qaytaradi."""
    return sanitize_system_prompt(raw, default_prompt=DEFAULT_SYSTEM_PROMPT)


ocr_rate_limiter = RateLimitGuard(
    session_window_sec=60.0,
    session_max_requests=25,
    global_window_sec=60.0,
    global_max_requests=60,
    min_gap_sec=0.0,
)

from stream_filters import (
    _INTERNAL_CONTEXT_TAG_MAP,
    _LIVE_FENCE_LANG_TO_DEFAULT_FILE,
    _LiveStreamTagFilter,
    _LiveWorkspaceStreamTracker,
    _infer_live_fence_filename,
    _is_sentence_start_prefix,
    _sanitize_internal_prose_segment,
    sanitize_internal_system_mentions,
)


_raw_saved_sys_prompt = get_app_setting("system_prompt", DEFAULT_SYSTEM_PROMPT)
active_system_prompt: str = _sanitize_system_prompt(_raw_saved_sys_prompt)
if (_raw_saved_sys_prompt or "").strip() != active_system_prompt:
    try:
        set_app_setting("system_prompt", active_system_prompt)
    except Exception:
        pass

# 2-BOSQICH & 5.2: Fikrlash (Think) boshqaruvi, o'zbekcha BPE subwordlarni buzmaydigan
# yumshoq anti-takrorlanish (last_n_tokens_size=64) va fikrlash byudjeti
VALID_THINK_MODES = ("auto", "on", "off")
GEN_REPEAT_PENALTY: float = 1.04
GEN_CODE_REPEAT_PENALTY: float = 1.08
GEN_PROSE_REPEAT_PENALTY: float = 1.03
GEN_PROSE_PRESENCE_PENALTY: float = 0.02
GEN_PROSE_FREQUENCY_PENALTY: float = 0.0
GEN_REPEAT_LAST_N: int = 64
AGENT_STEP_THINK_CAP: int = 220
BRIEF_THINK_RULE: str = (
    "[Fikrlash byudjeti: ichki tahlil bosqichida qisqa va aniq 3-5 bandda reja tuz "
    "(~360 tokendan oshirmasdan), takrorlanmasdan darhol asosiy javobga o't.]"
)
_DEEP_ANALYSIS_MARKERS = (
    "tahlil",
    "taqqosla",
    "solishtir",
    "farqi",
    "farq",
    "nega",
    "sababi",
    "qanday ishlaydi",
    "afzallik",
    "kamchilik",
    "arxitektura",
    "strategiya",
    "chuqur",
    "isbotla",
    "hisobla",
    "reja tuz",
    " vs ",
    "qiyos",
)
_WORKSPACE_READ_DEEP_MARKERS = (
    "xato",
    "muammo",
    "bug",
    "nega",
    "sababi",
    "tahlil",
    "arxitektura",
    "tekshir",
)


from reply_artifacts import (
    _extract_plan_from_reply,
    _extract_project_files_from_reply,
    _is_staged_sequence_request,
    _user_requested_full_rewrite,
)
from token_budget import (
    CHAT_RUN_MODE_MAX_THINK_TOKENS,
    CHAT_RUN_MODE_MAX_TOKENS,
    MAX_THINK_TOKENS,
    VALID_CHAT_RUN_MODES,
    _has_explicit_brevity_constraint,
    _is_math_or_logic_query,
    _normalize_chat_run_mode,
    compute_adaptive_token_budget,
)


def build_chat_mode_inference_params(mode: Optional[str]) -> Dict[str, Any]:
    """
    `fast` / `standard` / `think` rejimlari uchun llama.cpp inferens parametrlarini qaytaradi:
    - `fast`: thinking o'chiq (`enable_thinking=False`), `max_tokens=2048`
    - `standard`: muvozanatli qisqa thinking (`enable_thinking=True`, byudjet <=280), `max_tokens=4096`
    - `think`: chuqur thinking (`enable_thinking=True`, byudjet <=640), `max_tokens=8192`
    """
    norm = _normalize_chat_run_mode(mode) or "standard"
    enable_thinking = norm != "fast"
    return {
        "mode": norm,
        "enable_thinking": enable_thinking,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "max_tokens": CHAT_RUN_MODE_MAX_TOKENS[norm],
        "max_think_tokens": CHAT_RUN_MODE_MAX_THINK_TOKENS[norm],
    }


def _normalize_think_mode(raw: Optional[str]) -> str:
    val = (raw or "").strip().lower()
    if val in VALID_THINK_MODES:
        return val
    return "auto"


def resolve_effective_thinking(
    *,
    think_mode: Optional[str],
    legacy_thinking_mode: Optional[bool],
    default_think_mode: str,
    route_mode: str,
    query: str,
    chat_run_mode: Optional[str] = None,
    knowledge_lane: str = "",
    is_continue_last: bool = False,
    is_tiny_greeting: bool = False,
    is_math_logic_query: bool = False,
    is_impl_task: bool = False,
    is_underspecified_clarify: bool = False,
    is_memory_recall_query: bool = False,
) -> tuple[str, bool]:
    """
    Composer rejimi (`fast` | `standard` | `think`) va 3 holatli Think rejimini (`auto` | `on` | `off`) aniqlaydi:
    - `fast`: fikrlashni (`<think>`) to'liq o'chiradi (`off`, False).
    - `think`: qisqa 1-3 so'zli salomlashish va `continue_last` dan tashqari to'liq fikrlashni yoqadi (`on`, True).
    - `standard` / `auto`: `live_news` (tayyor web/RSS faktlari), suhbat tarixini eslash (`is_memory_recall_query`),
      oddiy faktik savollar va `simple_chat` da O'CHIQ; loyiha tahriri, kod va chuqur tahlilda muvozanatli YOQIQ.
    """
    norm_run_mode = _normalize_chat_run_mode(chat_run_mode)
    if norm_run_mode == "fast":
        return "off", False

    if is_continue_last:
        return ("on" if norm_run_mode == "think" else _normalize_think_mode(think_mode or default_think_mode)), False

    if norm_run_mode == "think":
        return "on", not is_tiny_greeting

    # Standard rejimda tayyor jonli web/RSS/API faktlari bo'lgan `live_news` yoki
    # SQLite `<chat_memory>` dan aniq olinadigan suhbat tarixi eslash so'rovlarida
    # (hisob-kitob yoki kod bo'lmasa) og'ir `<think>` bosqichini o'tkazib yuboramiz -> tezkor javob!
    if (
        norm_run_mode == "standard"
        and (knowledge_lane == "live_news" or is_memory_recall_query)
        and not is_math_logic_query
        and not is_impl_task
    ):
        return "auto", False

    raw_tm = (think_mode or "").strip().lower()
    if raw_tm in VALID_THINK_MODES:
        resolved_mode = raw_tm
    elif legacy_thinking_mode is not None:
        resolved_mode = "on" if legacy_thinking_mode else "off"
    elif norm_run_mode == "standard":
        resolved_mode = "auto"
    else:
        resolved_mode = _normalize_think_mode(default_think_mode)

    if resolved_mode == "off":
        return resolved_mode, False
    if resolved_mode == "on":
        return resolved_mode, not is_tiny_greeting

    # resolved_mode == "auto"
    if is_tiny_greeting or is_underspecified_clarify:
        return resolved_mode, False
    if is_math_logic_query and not _has_explicit_brevity_constraint(query):
        return resolved_mode, True
    if route_mode == "simple_chat":
        return resolved_mode, False
    if route_mode == "workspace_edit":
        return resolved_mode, True

    q_clean = (query or "").strip()
    q_low = q_clean.lower()
    # Rasmiy xat/ariza/murojaatnoma va tarjimada ortiqcha <think> bosqichini o'chiramiz
    is_doc_or_tr, doc_tr_reason = is_formal_letter_or_translation_or_coding(q_clean)
    if is_doc_or_tr and doc_tr_reason in ("intent:formal_letter", "intent:translation"):
        return resolved_mode, False

    if route_mode == "knowledge_rag":
        if knowledge_lane == "live_news" and not is_math_logic_query and not is_impl_task:
            return resolved_mode, False
        matched_deep = [m for m in _DEEP_ANALYSIS_MARKERS if m in q_low]
        if is_math_logic_query or is_impl_task:
            return resolved_mode, True
        if matched_deep:
            # Qisqa ta'rif/farq savollarida ("Python da list va tuple farqi nimada?") Standard rejimda
            # uzoq <think> bosqichisiz tezkor va aniq javob beramiz.
            only_light_compare = set(matched_deep).issubset({"farqi", "farq", " vs "})
            if only_light_compare and len(q_low.split()) <= 10:
                return resolved_mode, False
            return resolved_mode, True
        return resolved_mode, False
    if route_mode == "workspace_read":
        return resolved_mode, any(m in q_low for m in _WORKSPACE_READ_DEEP_MARKERS)
    return resolved_mode, False


def _is_llama_decode_error(exc: BaseException) -> bool:
    """
    `llama_decode returned -1` yoki KV-kesh/decode bilan bog'liq tiklanuvchi xatoliklarni aniqlaydi.
    """
    if isinstance(exc, _LlamaEvalCancelled):
        return False
    msg = str(exc or "").lower()
    decode_markers = (
        "llama_decode",
        "decode returned",
        "kv_cache",
        "kv cache",
        "ggml_assert",
        "n_past",
        "failed to eval",
    )
    return any(m in msg for m in decode_markers)


def _recover_llm_kv_after_decode_error(llm_obj: Any) -> None:
    try:
        runtime.set_speculative_decoding(False)
    except Exception:
        pass
    if llm_obj is not None and hasattr(llm_obj, "draft_model"):
        try:
            llm_obj.draft_model = None
        except Exception:
            pass
    if llm_obj is not None and hasattr(llm_obj, "reset"):
        try:
            llm_obj.reset()
        except Exception:
            pass
    try:
        runtime.last_slot_chat_id = None
        runtime.cache_dirty = False
        runtime.pending_kv_reset = False
    except Exception:
        pass


def _create_completion_safe(llm_obj: Any, **kwargs: Any):
    """
    5.1/5.2/11-BOSQICH:
    1) `n_ctx = 8192` oynasidan oshib ketmaslik uchun `prompt_tokens + max_tokens <= MODEL_CTX_SIZE` ni
       yakuniy darajada qat'iy kafolatlaydi (`Requested tokens exceed context window` aslo yuz bermaydi).
    2) Takrorlanishni oldini olish uchun `repeat_penalty=1.12` (GEN_REPEAT_PENALTY) sukut bo'yicha majburiy qo'llanadi.
    3) llama-cpp-python versiyalarida repeat_last_n qo'llab-quvvatlanmasa xavfsiz fallback qiladi.
    4) Non-streaming chaqiruvda `llama_decode returned -1` bo'lsa KV-keshni tozalab `draft_model=None` bilan 1 marta qayta urinadi.
    """
    rp = kwargs.get("repeat_penalty")
    if rp is None or float(rp) < 1.0:
        kwargs["repeat_penalty"] = GEN_REPEAT_PENALTY
    if kwargs.get("repeat_last_n") is None:
        kwargs["repeat_last_n"] = GEN_REPEAT_LAST_N

    prompt_str = kwargs.get("prompt")
    if isinstance(prompt_str, str) and prompt_str:
        p_toks = runtime.count_prompt_tokens(prompt_str)
        max_allowed_prompt = MODEL_CTX_SIZE - 512
        if p_toks > max_allowed_prompt:
            # 1-qatlam statik System Prompt (<|im_start|>system...<|im_end|>\n) ga aslo tegmasdan
            # keyingi qismni kontekst byudjetiga moslab zichlashtiramiz
            sys_end_marker = "<|im_end|>\n"
            first_end = prompt_str.find(sys_end_marker)
            if first_end != -1:
                sys_head = prompt_str[: first_end + len(sys_end_marker)]
                rest_tail = prompt_str[first_end + len(sys_end_marker) :]
                target_rest_chars = max(600, int((MODEL_CTX_SIZE - MIN_GENERATION_RESERVE_TOKENS) * 2.65) - len(sys_head))
                if len(rest_tail) > target_rest_chars:
                    keep_head = int(target_rest_chars * 0.55)
                    keep_tail = max(250, target_rest_chars - keep_head)
                    rest_tail = (
                        rest_tail[:keep_head].rstrip()
                        + f"\n...[uzun matn {MODEL_CTX_SIZE} kontekst byudjetiga moslab zichlashtirildi]...\n"
                        + rest_tail[-keep_tail:].lstrip()
                    )
                    prompt_str = sys_head + rest_tail
                    kwargs["prompt"] = prompt_str
                    p_toks = runtime.count_prompt_tokens(prompt_str)
        if p_toks > (MODEL_CTX_SIZE - 96) and len(prompt_str) > 800:
            target_chars = max(400, int((MODEL_CTX_SIZE - 160) * 2.4))
            if len(prompt_str) > target_chars:
                keep_h = int(target_chars * 0.45)
                keep_t = max(200, target_chars - keep_h)
                prompt_str = (
                    prompt_str[:keep_h].rstrip()
                    + "\n...[kontekst chegarasiga moslandi]...\n"
                    + prompt_str[-keep_t:].lstrip()
                )
                kwargs["prompt"] = prompt_str
                p_toks = runtime.count_prompt_tokens(prompt_str)
        req_max_tok = int(kwargs.get("max_tokens") or 512)
        room_left = max(1, MODEL_CTX_SIZE - p_toks - 8)
        min_floor = min(64, room_left)
        safe_max_tok = max(min_floor, min(req_max_tok, room_left))
        kwargs["max_tokens"] = safe_max_tok

    def _invoke_once(call_kwargs: Dict[str, Any]):
        active_kwargs = dict(call_kwargs)
        for _ in range(3):
            try:
                return llm_obj.create_completion(**active_kwargs)
            except TypeError as exc:
                err_msg = str(exc)
                removed = False
                for opt_key in ("repeat_last_n", "frequency_penalty", "presence_penalty"):
                    if opt_key in active_kwargs and opt_key in err_msg:
                        active_kwargs.pop(opt_key, None)
                        removed = True
                if removed:
                    continue
                raise
        return llm_obj.create_completion(**active_kwargs)

    try:
        return _invoke_once(kwargs)
    except Exception as exc:
        if (not kwargs.get("stream")) and _is_llama_decode_error(exc):
            print(f"[Backend][AutoRecovery] {exc} — KV-kesh tozalanib qayta urinilmoqda (1/1).", flush=True)
            _recover_llm_kv_after_decode_error(llm_obj)
            return _invoke_once(kwargs)
        raise


active_think_mode: str = _normalize_think_mode(get_app_setting("think_mode", "auto"))

DEFAULT_TEMPERATURE: float = 0.30
GEN_DEFAULT_TOP_P: float = 0.90
GEN_DEFAULT_MIN_P: float = 0.05
GEN_FAST_MIN_P: float = 0.08
MIN_TEMPERATURE: float = 0.10
MAX_TEMPERATURE: float = 1.00
SAMPLING_SCHEMA_VERSION: str = "v2_030"


def _normalize_temperature(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TEMPERATURE
    if val != val:  # NaN guard
        return DEFAULT_TEMPERATURE
    clamped = max(MIN_TEMPERATURE, min(MAX_TEMPERATURE, val))
    return round(clamped, 2)


def _load_initial_temperature() -> float:
    if get_app_setting("sampling_schema_version", "") != SAMPLING_SCHEMA_VERSION:
        set_app_setting("sampling_schema_version", SAMPLING_SCHEMA_VERSION)
        set_app_setting("temperature", f"{DEFAULT_TEMPERATURE:.2f}")
        return DEFAULT_TEMPERATURE
    return _normalize_temperature(get_app_setting("temperature", f"{DEFAULT_TEMPERATURE:.2f}"))


active_temperature: float = _load_initial_temperature()


def _schedule_system_prefix_prewarm() -> None:
    """System prompt o'zgarganda fonda (bloklamasdan) statik KV-kesh prefiksini qizdiradi."""
    if runtime.llm is None:
        return

    def _run():
        try:
            # 7-BOSQICH: Oddiy suhbat tizim prefiksini (`include_studio_rule=False`) KV-keshga qizdiramiz —
            # bu oddiy suhbatda 100% prefix hit, faol loyihada esa umumiy baza prefiksi hit beradi.
            warm_sys = ensure_studio_awareness_in_system_prompt(active_system_prompt, include_studio_rule=False)
            runtime.prewarm_system_prefix(warm_sys)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


@app.on_event("startup")
def warmup_background():
    def _load():
        time.sleep(0.5)
        try:
            runtime.ensure_loaded()
            print("[Backend] Qwen3.5-2B (GGUF Q5_K_M) modeli tayyor!", flush=True)
            warm_sys = ensure_studio_awareness_in_system_prompt(active_system_prompt, include_studio_rule=False)
            if runtime.prewarm_system_prefix(warm_sys):
                print("[Backend] Oddiy suhbat system prompt KV-keshi oldindan qizdirildi.", flush=True)
        except Exception as e:
            print("[Backend] Model yuklashda xatolik:", e)

    def _auto_cache_cleaner():
        from system_monitor import get_realtime_diagnostics
        while True:
            time.sleep(60)
            try:
                if (
                    runtime.llm is not None
                    and runtime.cache_dirty
                    and (time.time() - runtime.last_activity_ts) >= runtime.cache_ttl_seconds
                ):
                    diag = get_realtime_diagnostics(BACKEND_DIR, fast=True)
                    ram_pct = float((diag.get("ram") or {}).get("percent") or 0.0)
                    if ram_pct >= 92.0:
                        runtime.clear_kv_cache_safe()
            except Exception:
                pass

    threading.Thread(target=_load, daemon=True).start()
    threading.Thread(target=_auto_cache_cleaner, daemon=True).start()


class ChatMessageItem(BaseModel):
    role: str
    content: str


class ChatImageAttachment(BaseModel):
    image_base64: str
    filename: Optional[str] = None
    mode: str = "auto"


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_session"
    history: List[ChatMessageItem] = []
    mode: str = "general"
    project_id: Optional[int] = None
    workspace_open: bool = False
    project_title: Optional[str] = None
    workspace_files: Optional[Dict[str, str]] = None
    active_file: Optional[str] = None
    terminal_context: Optional[str] = None
    terminal_errors: Optional[List[str]] = None
    preview_errors: Optional[List[str]] = None
    preview_dom_report: Optional[str] = None
    code_target: Optional[str] = None
    verify_mode: str = "manual"
    continue_last: bool = False
    regenerate: bool = False
    use_rag: bool = False
    ephemeral_search: bool = False
    ephemeral_mode: bool = False
    think_mode: Optional[str] = None
    thinking_mode: Optional[bool] = None
    temperature: Optional[float] = None
    custom_prompt: Optional[str] = None
    client_request_id: Optional[str] = None
    images: Optional[List[ChatImageAttachment]] = None
    image_base64: Optional[str] = None
    tool_scope: Optional[str] = None


class PermissionDecisionRequest(BaseModel):
    approval_id: str
    session_id: str
    decision: str
    grant_scope: str = "session"


class PermissionRevokeRequest(BaseModel):
    session_id: str
    grant_id: Optional[str] = None


class DeleteChatMessageRequest(BaseModel):
    session_id: str = "default_session"
    message_id: Optional[int] = None
    role: Optional[str] = None
    content: Optional[str] = None
    truncate_after: bool = False


class SystemPromptUpdateRequest(BaseModel):
    prompt: str


class ThinkModeUpdateRequest(BaseModel):
    think_mode: str


class TemperatureUpdateRequest(BaseModel):
    temperature: float


class RuntimeSettingsUpdateRequest(BaseModel):
    web_search_enabled: Optional[bool] = None
    web_search_timeout_sec: Optional[float] = None
    model_path: Optional[str] = None
    rag_db_path: Optional[str] = None


class WebSearchTestRequest(BaseModel):
    timeout_sec: Optional[float] = None


class ProjectSaveRequest(BaseModel):
    id: Optional[int] = None
    title: str = "Yangi Loyiha"
    category: str = "web_app"
    code_content: str = ""
    files: Optional[Dict[str, str]] = None
    plan_markdown: Optional[str] = None
    description: Optional[str] = None
    session_id: Optional[str] = None
    auto_repair: bool = False
    skip_verify: bool = False


class ProjectRenameRequest(BaseModel):
    id: int
    title: str


class ProjectUploadItem(BaseModel):
    path: str
    content: Optional[str] = None
    content_base64: Optional[str] = None
    is_zip: bool = False


class ProjectUploadRequest(BaseModel):
    project_id: Optional[int] = None
    title: str = "Yuklangan Loyiha"
    session_id: Optional[str] = None
    target_dir: str = ""
    items: List[ProjectUploadItem] = []


class CodeRunRequest(BaseModel):
    language: str = "javascript"
    code: str


class TerminalExecRequest(BaseModel):
    command: str
    files: Dict[str, str] = {}
    active_file: Optional[str] = None
    project_id: Optional[int] = None


@app.post("/api/code/run")
def api_run_code_snippet(req: CodeRunRequest):
    """
    Chat yoki IDE ichidagi JavaScript (Node.js V8), TypeScript (esbuild + V8) yoki Python kodini
    xavfsiz sandboxda ishga tushirib natijasini qaytaradi.
    """
    code_str = req.code or ""
    if len(code_str.encode("utf-8", errors="ignore")) > 131_072:
        raise HTTPException(status_code=413, detail="Kod hajmi 128 KB limitidan oshdi.")
    allowed, retry_after = terminal_rate_limiter.check("code_run")
    if not allowed and retry_after <= 0.6:
        time.sleep(min(retry_after, 0.25))
        allowed, retry_after = terminal_rate_limiter.check("code_run")
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Kod ishga tushirish so'rovlari juda tez yuborildi. {retry_after:.1f} soniyadan so'ng qayta urining.",
            headers={"Retry-After": str(max(1, int(retry_after + 0.99)))},
        )
    return run_code_snippet(req.language, code_str)


@app.post("/api/terminal/exec")
def api_terminal_exec(req: TerminalExecRequest):
    """
    Yagona Studio Terminali buyruqlarini qat'iy izolyatsiyalangan WorkspaceSandbox ichida bajaradi.
    Host IDE fayllari, package.json/node_modules va tizim muhitiga aslo tegmaydi.
    """
    raw_cmd = (req.command or "").strip()
    if not raw_cmd:
        return {"ok": True, "output": "", "diagnostics": [], "elapsed_ms": 0}

    ws_key = f"proj_{req.project_id}" if req.project_id else "terminal_scratch"
    allowed, retry_after = terminal_rate_limiter.check(ws_key)
    if not allowed and retry_after <= 0.6:
        time.sleep(min(retry_after, 0.25))
        allowed, retry_after = terminal_rate_limiter.check(ws_key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Terminal so'rovlari juda tez yuborildi. {retry_after:.1f} soniyadan so'ng qayta urining.",
            headers={"Retry-After": str(max(1, int(retry_after + 0.99)))},
        )

    sandbox = WorkspaceSandbox(ws_key, initial_files=req.files or {})
    return sandbox.run_command(raw_cmd, active_file=req.active_file)


@app.post("/api/projects/rename")
def api_rename_project(req: ProjectRenameRequest):
    renamed = rename_project(req.id, req.title)
    if not renamed:
        raise HTTPException(status_code=404, detail="Loyiha topilmadi")
    return {"ok": True, "project": renamed}


@app.get("/api/status")
def get_status():
    from system_monitor import get_cpu_isa_label
    total_cpus = os.cpu_count() or 4
    active_threads = runtime.worker_threads
    isa_label = get_cpu_isa_label()
    rag_stats = None
    try:
        from offline_rag_db import get_offline_rag_stats
        rag_stats = get_offline_rag_stats()
    except Exception:
        rag_stats = None
    return {
        "status": runtime.status,
        "model_name": MODEL_NAME,
        "search_engine": "Alohida Oflayn RAG (offline_rag.db FTS5 + TF-IDF)",
        "parameters": "2.0 Billion (GGUF Q5_K_M)",
        "acceleration": f"{isa_label} ({active_threads}/{total_cpus} CPU Threads, batch={runtime.active_batch_size}, ctx={MODEL_CTX_SIZE})",
        "system_prompt": resolve_system_prompt_placeholders(active_system_prompt),
        "think_mode": active_think_mode,
        "temperature": active_temperature,
        "is_downloading": runtime.is_downloading,
        "download_percent": runtime.download_percent,
        "download_mb_done": runtime.download_mb_done,
        "download_mb_total": runtime.download_mb_total,
        "rag_stats": rag_stats,
        "ocr": is_ocr_available(),
        "ide_capabilities": ["search", "replace", "symbols", "diff", "file-op", "ocr"],
        "error": runtime.error_msg,
    }


class StopGenerationRequest(BaseModel):
    client_request_id: Optional[str] = None
    session_id: Optional[str] = None


@app.post("/api/chat/stop")
async def api_stop_chat_generation(raw_request: Request):
    """
    Joriy davom etayotgan model generatsiyasini darhol to'xtatadi va lock'ni bo'shatadi.
    application/json hamda brauzer tab yopilganda navigator.sendBeacon yuboradigan text/plain
    so'rovlarini ham xatosiz qabul qiladi. Eski client_request_id yangi so'rovni bekor qilmaydi.
    """
    target_req_id: Optional[str] = None
    target_session_id: Optional[str] = None
    try:
        raw_body = await raw_request.body()
        if raw_body:
            parsed = json.loads(raw_body.decode("utf-8", errors="ignore"))
            if isinstance(parsed, dict):
                raw_cid = parsed.get("client_request_id")
                raw_sid = parsed.get("session_id")
                target_req_id = str(raw_cid).strip() if raw_cid else None
                target_session_id = str(raw_sid).strip() if raw_sid else None
    except Exception:
        pass
    if not target_req_id:
        hdr_cid = (raw_request.headers.get("x-stream-request-id") or "").strip()
        if hdr_cid:
            target_req_id = hdr_cid
    new_id, did_cancel = runtime.cancel_current(
        client_request_id=target_req_id,
        session_id=target_session_id,
    )
    if did_cancel and target_session_id:
        chat_rate_limiter.refund(target_session_id)
    return {
        "ok": True,
        "cancelled": did_cancel,
        "active_request_id": new_id,
        "lock_busy": runtime.inference_lock.locked(),
    }


from stream_jobs import _StreamJob, configure_stream_job_defaults

configure_stream_job_defaults(
    keepalive_sec_fn=lambda: globals().get("AGENT_SSE_KEEPALIVE_SEC", 4.0),
)


_STREAM_JOBS_LOCK = threading.Lock()
_STREAM_JOBS: Dict[str, _StreamJob] = {}
_STREAM_JOB_TTL_SEC = 600.0
_MAX_FINISHED_STREAM_JOBS = 16


def _prune_stream_jobs_locked(now_m: float) -> None:
    expired = [
        jid for jid, job in _STREAM_JOBS.items()
        if job.done and job.finished_at > 0.0 and (now_m - job.finished_at) > _STREAM_JOB_TTL_SEC
    ]
    for jid in expired:
        _STREAM_JOBS.pop(jid, None)
    finished = sorted(
        [(job.finished_at, jid) for jid, job in _STREAM_JOBS.items() if job.done],
        key=lambda x: x[0],
    )
    while len(finished) > _MAX_FINISHED_STREAM_JOBS:
        _, oldest_jid = finished.pop(0)
        _STREAM_JOBS.pop(oldest_jid, None)


def _start_detached_stream_job(job_id: str, session_id: str, event_iter) -> _StreamJob:
    job = _StreamJob(job_id=job_id, session_id=session_id)
    with _STREAM_JOBS_LOCK:
        _prune_stream_jobs_locked(time.monotonic())
        _STREAM_JOBS[job_id] = job

    def _run_detached_worker() -> None:
        try:
            for chunk in event_iter:
                job.publish(chunk)
        except Exception as exc:
            print(f"[StreamJob][WorkerError] {exc}", flush=True)
            try:
                job.publish(
                    f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': 'error'})}\n\n"
                )
            except Exception:
                pass
        finally:
            job.mark_done()

    worker = threading.Thread(target=_run_detached_worker, daemon=True)
    worker.start()
    return job


def _find_stream_job(
    client_request_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[_StreamJob]:
    cid = (client_request_id or "").strip()
    sid = (session_id or "").strip()
    with _STREAM_JOBS_LOCK:
        _prune_stream_jobs_locked(time.monotonic())
        if cid and cid in _STREAM_JOBS:
            return _STREAM_JOBS[cid]
        if sid:
            matches = [j for j in _STREAM_JOBS.values() if sid in j.linked_session_ids]
            active_matches = [j for j in matches if not j.done]
            if active_matches:
                active_matches.sort(key=lambda j: j.created_at, reverse=True)
                return active_matches[0]
            if matches:
                matches.sort(key=lambda j: j.created_at, reverse=True)
                return matches[0]
    return None


def _purge_session_stream_jobs(session_id: str) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    with _STREAM_JOBS_LOCK:
        to_del = [jid for jid, job in _STREAM_JOBS.items() if sid in job.linked_session_ids]
        for jid in to_del:
            _STREAM_JOBS.pop(jid, None)


@app.get("/api/chat/stream/status")
def api_chat_stream_status(
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
):
    job = _find_stream_job(client_request_id=client_request_id, session_id=session_id)
    if not job:
        return {
            "active": False,
            "done": True,
            "client_request_id": None,
            "session_id": session_id,
            "last_seq": 0,
        }
    return {
        "active": not job.done,
        "done": job.done,
        "client_request_id": job.job_id,
        "session_id": job.session_id,
        "last_seq": job.last_seq(),
    }


@app.get("/api/chat/stream/resume")
def api_chat_stream_resume(
    client_request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    after_seq: int = 0,
):
    job = _find_stream_job(client_request_id=client_request_id, session_id=session_id)
    if not job:
        raise HTTPException(status_code=404, detail="Faol yoki yaqinda tugagan oqim topilmadi.")
    return StreamingResponse(
        job.iter_events(after_seq=max(0, after_seq)),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


class CacheClearRequest(BaseModel):
    session_id: Optional[str] = None


def _enrich_sse_event_with_ui_status(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    5.1-PATCH: Har bir `agent_step` va `phase` SSE xabariga 5 ta sodda UI holat nomidan
    birini (`Reading`, `Editing`, `Checking`, `Deleting`, `Error`) va xato bo'lsa 1 qatorlik
    qisqa `error_message` ni qo'shadi (ichki `tool` nomini buzmasdan).
    """
    out = dict(payload)
    ev_type = str(out.get("type") or "")
    if ev_type == "agent_step":
        ui_info = map_tool_or_event_to_ui_status(
            str(out.get("tool") or ""),
            status=str(out.get("status") or "running"),
            ok=bool(out.get("ok", True)),
            args_preview=str(out.get("args_preview") or ""),
            error_text=str(out.get("error_message") or (out.get("output") if not out.get("ok", True) else "") or ""),
        )
        out["ui_status"] = ui_info["ui_status"]
        out["ui_label"] = ui_info["ui_label"]
        if ui_info.get("error_message"):
            out["error_message"] = ui_info["error_message"]
    elif ev_type == "phase":
        raw_ph = str(out.get("phase") or "")
        if raw_ph and raw_ph != "done":
            ui_info = map_tool_or_event_to_ui_status(raw_ph)
            out["ui_status"] = ui_info["ui_status"]
            out["ui_label"] = ui_info["ui_label"]
    return out


def delete_chat_session_completely(session_id: str) -> Dict[str, Any]:
    """
    5.1-PATCH (0 Qoldiq Kafolati + `Deleting` UI holati + Loyiha fayllari mustaqilligi):
    1) Atomar SQLite tranzaksiyada chat_history, chat_history_fts (FTS5 'optimize' bilan) va
       session_memories jadvallaridan `session_id` ga tegishli barcha ma'lumotlarni o'chiradi
       (WEB LOYIHALAR / `saved_projects` fayllariga aslo tegilmaydi);
    2) Python xotirasidagi rate-limiter va runtime session buferlarini tozalaydi;
    3) `last_slot_chat_id` va llama.cpp KV-Cache slotining `System Prompt` dan keyingi qismini tozalaydi.
    """
    sid = (session_id or "default_session").strip() or "default_session"
    db_res = clear_chat_history(sid)
    try:
        with chat_rate_limiter._lock:
            chat_rate_limiter._session_hits.pop(sid, None)
    except Exception:
        pass
    try:
        with terminal_rate_limiter._lock:
            terminal_rate_limiter._session_hits.pop(f"sess_{sid}", None)
            terminal_rate_limiter._session_hits.pop(sid, None)
    except Exception:
        pass
    try:
        _purge_session_stream_jobs(sid)
    except Exception:
        pass
    try:
        delete_session_web_cache(sid)
    except Exception:
        pass
    rt_res = runtime.purge_session_state_and_kv_cache(
        sid,
        system_prompt_text=ensure_studio_awareness_in_system_prompt(
            active_system_prompt,
            include_studio_rule=sid.startswith("project_"),
        ),
    )
    return {
        "ok": True,
        "session_id": sid,
        "ui_status": "Deleting",
        "ui_label": "Deleting",
        **db_res,
        **rt_res,
    }


@app.post("/api/cache/clear")
def api_clear_runtime_cache(req: Optional[CacheClearRequest] = None):
    """
    Modelning KV-cache xotirasini, osilib qolgan so'rovlarni va ko'rsatilgan suhbat keshini xavfsiz tozalaydi.
    """
    new_id, _ = runtime.cancel_current()
    if req and req.session_id:
        del_res = delete_chat_session_completely(req.session_id)
        cleared_now = bool(del_res.get("kv_cache_reset"))
    else:
        cleared_now = runtime.clear_kv_cache_safe(force=True)
    return {"ok": True, "cleared": cleared_now, "pending_reset": runtime.pending_kv_reset, "active_request_id": new_id}


@app.get("/api/settings/prompt")
def get_system_prompt():
    return {
        "prompt": active_system_prompt,
        "default_prompt": DEFAULT_SYSTEM_PROMPT,
    }


@app.post("/api/settings/prompt")
def update_system_prompt(req: SystemPromptUpdateRequest):
    global active_system_prompt
    active_system_prompt = _sanitize_system_prompt(req.prompt)
    set_app_setting("system_prompt", active_system_prompt)
    # Yangi system prompt darhol kuchga kirishi uchun KV-keshni xavfsiz yangilab fonda qizdiramiz
    runtime.clear_kv_cache_safe(force=True)
    _schedule_system_prefix_prewarm()
    return {"ok": True, "prompt": active_system_prompt, "persisted": True}


@app.get("/api/settings/think-mode")
def get_think_mode_setting():
    return {
        "think_mode": active_think_mode,
        "allowed": list(VALID_THINK_MODES),
    }


@app.post("/api/settings/think-mode")
def update_think_mode_setting(req: ThinkModeUpdateRequest):
    global active_think_mode
    active_think_mode = _normalize_think_mode(req.think_mode)
    set_app_setting("think_mode", active_think_mode)
    return {"ok": True, "think_mode": active_think_mode, "persisted": True}


@app.get("/api/settings/temperature")
def get_temperature_setting():
    return {
        "temperature": active_temperature,
        "default": DEFAULT_TEMPERATURE,
        "min": MIN_TEMPERATURE,
        "max": MAX_TEMPERATURE,
    }


@app.post("/api/settings/temperature")
def update_temperature_setting(req: TemperatureUpdateRequest):
    global active_temperature
    active_temperature = _normalize_temperature(req.temperature)
    set_app_setting("temperature", f"{active_temperature:.2f}")
    return {
        "ok": True,
        "temperature": active_temperature,
        "persisted": True,
    }


@app.get("/api/settings")
def get_runtime_settings():
    global active_runtime_settings
    active_runtime_settings = load_runtime_settings()
    return _build_runtime_settings_response(active_runtime_settings)


@app.post("/api/settings")
def update_runtime_settings(req: RuntimeSettingsUpdateRequest):
    global active_runtime_settings
    current = load_runtime_settings()
    prev_resolved_model, _ = _detect_existing_model_path()
    next_settings = dict(current)
    if req.web_search_enabled is not None:
        next_settings["web_search_enabled"] = bool(req.web_search_enabled)
    if req.web_search_timeout_sec is not None:
        next_settings["web_search_timeout_sec"] = normalize_web_timeout_sec(req.web_search_timeout_sec)
    if req.model_path is not None:
        next_settings["model_path"] = _validate_runtime_file_path(
            req.model_path,
            allowed_exts=(".gguf",),
            field_name="Model fayl yo'li",
        )
    if req.rag_db_path is not None:
        next_settings["rag_db_path"] = _validate_runtime_file_path(
            req.rag_db_path,
            allowed_exts=(".db", ".sqlite", ".sqlite3"),
            field_name="RAG baza yo'li",
        )
    saved = save_runtime_settings(next_settings)
    active_runtime_settings = saved
    resp = _build_runtime_settings_response(saved)

    warnings: List[str] = []
    if saved.get("model_path") and not resp.get("model_exists"):
        warnings.append("Ko'rsatilgan GGUF model fayli topilmadi — amaldagi model saqlab qolindi.")
    if saved.get("rag_db_path") and not resp.get("rag_db_exists"):
        warnings.append("Ko'rsatilgan RAG baza fayli topilmadi — standart oflayn baza faol qoladi.")

    new_resolved_model = str(resp.get("resolved_model_path") or "")
    model_path_changed = bool(
        req.model_path is not None
        and os.path.normpath(new_resolved_model) != os.path.normpath(prev_resolved_model or "")
    )
    model_reload_triggered = False
    if (
        model_path_changed
        and resp.get("model_exists")
        and runtime.llm is not None
        and runtime.loaded_model_path is not None
        and os.path.normpath(runtime.loaded_model_path) != os.path.normpath(new_resolved_model)
    ):
        model_reload_triggered = runtime.reload_model_background()

    return {
        "ok": True,
        "persisted": True,
        "warnings": warnings,
        "model_reload_triggered": model_reload_triggered,
        **resp,
    }


@app.post("/api/settings/reload-model")
def api_reload_model():
    resolved_model, model_exists = _detect_existing_model_path()
    if not model_exists:
        raise HTTPException(
            status_code=404,
            detail=f"Qayta yuklash uchun GGUF model fayli topilmadi: {resolved_model}",
        )
    triggered = runtime.reload_model_background()
    return {
        "ok": True,
        "model_reload_triggered": triggered,
        "resolved_model_path": resolved_model,
    }


@app.post("/api/settings/test-web")
def api_test_web_connectivity(req: Optional[WebSearchTestRequest] = None):
    timeout_sec = normalize_web_timeout_sec(
        req.timeout_sec
        if (req is not None and req.timeout_sec is not None)
        else active_runtime_settings.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC)
    )
    return test_web_search_connectivity(timeout_sec=timeout_sec)


@app.get("/api/search/ephemeral")
def api_ephemeral_search(q: str = "", limit: int = 3):
    """
    Bazaga va diskka HECH QACHON yozmaydigan (zero-persist), RAM-only yagona jonli qidiruv.
    """
    if not bool(active_runtime_settings.get("web_search_enabled", True)):
        return {
            "ok": False,
            "query": (q or "").strip(),
            "cached": False,
            "persisted": False,
            "disabled": True,
            "warning": "Internet qidiruvi sozlamalarda o'chirilgan.",
            "results": [],
            "web_context": "",
        }
    max_res = max(1, min(int(limit or 3), 5))
    timeout_cfg = normalize_web_timeout_sec(
        active_runtime_settings.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC)
    )
    try:
        sig_params = inspect.signature(live_web_search).parameters
    except Exception:
        sig_params = {}
    if "timeout" in sig_params:
        res = live_web_search(q, max_results=max_res, timeout=timeout_cfg)
    else:
        res = live_web_search(q, max_results=max_res)
    return {
        **res,
        "persisted": False,
    }


@app.get("/api/chat/sessions")
def api_list_chat_sessions(q: str = ""):
    return {"sessions": list_chat_sessions(search_query=q)}


@app.get("/api/chat/history")
def api_get_chat_history(session_id: str = "default_session"):
    return {"messages": get_chat_history(session_id, limit=120)}


@app.delete("/api/chat/message")
def api_delete_chat_message(req: DeleteChatMessageRequest):
    """
    8-BOSQICH CHAT TARIXI GIGIYENASI:
    Yomon/xato assistant (yoki user) xabarini SQLite `chat_history`, `chat_history_fts`
    va `session_memories` dan atomar o'chiradi hamda `llama.cpp` KV-keshini tozalaydi.
    """
    sid = (req.session_id or "default_session").strip() or "default_session"
    res = delete_chat_message_and_sync_memory(
        sid,
        message_id=req.message_id,
        role=req.role,
        content_match=req.content,
        truncate_after=bool(req.truncate_after),
    )
    kv_reset = False
    if res.get("deleted_count", 0) > 0:
        kv_reset = runtime.reset_kv_slot_after_system_prompt(
            ensure_studio_awareness_in_system_prompt(
                active_system_prompt,
                include_studio_rule=sid.startswith("project_"),
            )
        )
    return {
        **res,
        "kv_cache_reset": kv_reset,
    }


@app.delete("/api/chat/history")
def api_clear_chat_history(session_id: str = "default_session"):
    return delete_chat_session_completely(session_id)


@app.delete("/api/chat/session/{session_id}")
def api_delete_chat_session(session_id: str):
    return delete_chat_session_completely(session_id)


@app.get("/api/system/diagnostics")
def api_get_system_diagnostics(deep: bool = False):
    from system_monitor import get_realtime_diagnostics
    return get_realtime_diagnostics(
        BACKEND_DIR,
        fast=not deep,
        active_threads=runtime.worker_threads,
        ctx_size=MODEL_CTX_SIZE,
    )


@app.get("/api/projects")
def api_get_projects():
    return {"projects": get_all_projects()}


@app.post("/api/projects")
def api_save_project(req: ProjectSaveRequest):
    safe_files = req.files
    if isinstance(req.files, dict):
        if len(req.files) > MAX_IDE_WORKSPACE_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"Loyihadagi fayllar soni limitdan ({MAX_IDE_WORKSPACE_FILES}) oshdi.",
            )
        total_proj_bytes = sum(len(str(v or "").encode("utf-8", errors="replace")) for v in req.files.values())
        if total_proj_bytes > MAX_IDE_WORKSPACE_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="Loyiha umumiy hajmi 6 MB limitidan oshdi.")
        cleaned_map, rejected_paths = sanitize_workspace_files_map(req.files)
        if rejected_paths:
            raise HTTPException(
                status_code=400,
                detail=f"Xavfsiz bo'lmagan fayl yo'li yoki hajm chegarasi buzildi: {rejected_paths[0][:80]}",
            )
        safe_files = cleaned_map
    saved_proj = save_project(
        title=req.title,
        code_content=req.code_content,
        category=req.category,
        proj_id=req.id,
        files=safe_files,
        plan_markdown=req.plan_markdown,
        description=req.description,
        session_id=req.session_id,
        skip_verify=req.skip_verify,
    )
    return {
        "ok": True,
        "id": saved_proj["id"],
        "project": saved_proj,
        "verification": saved_proj.get("verification"),
    }


@app.post("/api/projects/verify")
def api_verify_project(req: ProjectSaveRequest):
    target_files = req.files or {}
    if req.id and not target_files:
        existing = get_project_by_id(req.id)
        if existing:
            target_files = existing.get("files") or {}

    if req.auto_repair:
        repaired_files, report = verify_and_repair_project_files(target_files, project_title=req.title)
        saved_proj = None
        if req.id:
            existing = get_project_by_id(req.id)
            title_to_use = existing["title"] if existing else req.title
            cat_to_use = existing.get("category", "web_app") if existing else req.category
            saved_proj = save_project(
                title=title_to_use,
                category=cat_to_use,
                proj_id=req.id,
                files=repaired_files,
            )
        return {
            "ok": True,
            "files": repaired_files,
            "verification": report,
            "diagnostics": report.get("diagnostics", []),
            "project": saved_proj,
        }

    # VS Code uslubida kodni buzmasdan faqat aniq diagnostika qaytarish
    diagnostics = diagnose_project_files(target_files)
    missing_ids = [
        d["message"].split(" ", 1)[0].lstrip("#")
        for d in diagnostics
        if d.get("source") == "DOM"
    ]
    has_error = any(d.get("severity") == "error" for d in diagnostics)
    report = {
        "ok": not has_error and len(missing_ids) == 0,
        "checks": [f"{len(target_files)} ta fayl diagnostikadan o'tkazildi"],
        "auto_fixes": [f"{d['file']}:{d['line']} — {d['message']}" for d in diagnostics],
        "missing_dom_ids": missing_ids,
        "files_verified": list(target_files.keys()),
        "diagnostics": diagnostics,
    }
    return {
        "ok": True,
        "files": target_files,
        "verification": report,
        "diagnostics": diagnostics,
        "project": None,
    }


class ProjectRestoreRequest(BaseModel):
    project_id: int
    snapshot_id: Optional[int] = None


class ProjectSnapshotCreateRequest(BaseModel):
    project_id: int
    files: Dict[str, str]
    label: Optional[str] = None


@app.get("/api/projects/snapshots")
def api_get_project_snapshots(project_id: int, include_files: bool = False):
    return {"snapshots": get_project_snapshots(project_id, include_files=include_files)}


@app.post("/api/projects/snapshot")
def api_create_project_snapshot(req: ProjectSnapshotCreateRequest):
    snap = create_manual_snapshot(req.project_id, req.files, label=req.label)
    return {"ok": True, "snapshot": snap}


@app.post("/api/projects/restore")
def api_restore_project_snapshot(req: ProjectRestoreRequest):
    restored = restore_project_snapshot(req.project_id, req.snapshot_id)
    if not restored:
        raise HTTPException(status_code=404, detail="Qaytarish uchun versiya topilmadi")
    return {"ok": True, "project": restored}


class ProjectMemoryUpdateRequest(BaseModel):
    architecture: List[str] = []
    completed_steps: List[str] = []
    decisions: List[str] = []
    open_issues: List[str] = []
    next_tasks: List[str] = []
    user_instructions: List[str] = []


@app.get("/api/projects/{project_id}/memory")
def api_get_project_memory(project_id: int):
    proj = get_project_by_id(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Loyiha topilmadi")
    rec = get_project_memory(project_id)
    return {
        "ok": True,
        "project_id": int(project_id),
        "project_title": str(proj.get("title") or ""),
        "memory": rec.get("memory") or {},
        "updated_at": rec.get("updated_at") or "",
    }


@app.put("/api/projects/{project_id}/memory")
def api_put_project_memory(project_id: int, req: ProjectMemoryUpdateRequest):
    proj = get_project_by_id(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Loyiha topilmadi")
    saved = save_project_memory(project_id, req.model_dump())
    return {
        "ok": True,
        "project_id": int(project_id),
        "project_title": str(proj.get("title") or ""),
        "memory": saved.get("memory") or {},
        "updated_at": saved.get("updated_at") or "",
    }


@app.delete("/api/projects")
def api_delete_project(id: int):
    purged_sessions = delete_project(id)
    seen: set[str] = set()
    for sid in (list(purged_sessions) if isinstance(purged_sessions, (list, tuple, set)) else [f"project_{id}"]):
        clean_sid = (sid or "").strip()
        if clean_sid and clean_sid not in seen:
            seen.add(clean_sid)
            delete_chat_session_completely(clean_sid)
    return {"ok": True, "purged_sessions": sorted(seen)}


@app.get("/api/projects/zip")
def api_download_project_zip(id: int):
    res = build_project_zip_bytes(id)
    if not res:
        raise HTTPException(status_code=404, detail="Loyiha topilmadi")
    zip_filename, zip_bytes = res
    safe_zip_name = re.sub(r"[^a-zA-Z0-9_.\-]+", "_", str(zip_filename or f"loyiha_{id}.zip")).strip("._") or f"loyiha_{id}.zip"
    if not safe_zip_name.lower().endswith(".zip"):
        safe_zip_name += ".zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_zip_name}"',
            "Content-Length": str(len(zip_bytes)),
            "X-Content-Type-Options": "nosniff",
            "Connection": "close",
        },
    )


@app.post("/api/projects/upload")
def api_upload_project_files(req: ProjectUploadRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="Yuklash uchun kamida bitta fayl yuboring.")
    if len(req.items) > 100:
        raise HTTPException(status_code=413, detail="Bir martada ko'pi bilan 100 ta fayl yuklash mumkin.")
    raw_items = [
        (it.model_dump() if hasattr(it, "model_dump") else it.dict())
        for it in req.items
    ]
    res = import_workspace_items_to_project(
        raw_items,
        proj_id=req.project_id,
        title=req.title,
        session_id=req.session_id,
        target_dir=req.target_dir,
    )
    if not res.get("ok"):
        raise HTTPException(
            status_code=400,
            detail=res.get("error") or "Yuklangan fayllar import qilinmadi.",
        )
    return res


# `_is_explicit_webapp_request` yagona manba sifatida `pipeline_router.is_explicit_webapp_request` dan import qilinadi.


from knowledge_retrieval import (
    _build_smart_chat_history,
    _compact_older_project_turns_in_history,
    _detect_response_format_cue,
    configure_knowledge_retrieval,
    execute_fused_knowledge_search,
    retrieve_hybrid_knowledge,
)

configure_knowledge_retrieval(
    search_fts5_fn=lambda *a, **kw: search_fts5_knowledge(*a, **kw),
    hybrid_rag_fn=lambda: hybrid_rag,
    is_uzbek_lang_query_fn=lambda q: _offline_rag_db.is_uzbek_lang_query(q),
    max_rag_docs=lambda: MAX_RAG_DOCS,
    max_tech_rag_docs=lambda: MAX_TECH_RAG_DOCS,
    max_tech_rag_chars=lambda: MAX_TECH_RAG_CHARS,
)


@app.post("/api/chat/stream")
def chat_stream_completion(req: ChatRequest, raw_request: Request):
    """
    Haqiqiy Qwen3.5-4B (GGUF Q5_K_M) modelidan kechikishsiz Server-Sent Events (SSE) oqimi.
    Chat o'chirilguncha barcha xabarlar SQLite doimiy xotirasida saqlanadi va to'liq zanjir sifatida uzatiladi.
    """
    query = req.message.strip()
    if not query and not req.continue_last:
        raise HTTPException(status_code=400, detail="Xabar bo'sh bo'lishi mumkin emas.")

    session_id = req.session_id or "default_session"
    effective_client_req_id = (
        (req.client_request_id or "").strip()
        or ((raw_request.headers.get("x-stream-request-id") if raw_request is not None else "") or "").strip()
        or None
    )
    allowed, retry_after = chat_rate_limiter.check(session_id)
    if not allowed and retry_after <= 0.65:
        time.sleep(min(retry_after, 0.35))
        allowed, retry_after = chat_rate_limiter.check(session_id)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Juda ko'p ketma-ket so'rov yuborildi. Iltimos {retry_after:.1f} soniya kuting.",
            headers={"Retry-After": str(max(1, int(retry_after + 0.99)))},
        )

    my_session_req_id, my_stop_epoch = runtime.start_session_request(
        session_id,
        client_request_id=effective_client_req_id,
    )

    # Agar Stop/disconnect bu so'rov yetib kelishidan OLDIN kelgan bo'lsa (tombstone),
    # DB/RAG/web-qidiruv/lock'ga kirmasdan darhol bekor qilingan oqimni yopamiz.
    if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
        chat_rate_limiter.refund(session_id)

        def _already_cancelled_stream():
            yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': 'cancelled'})}\n\n"

        return StreamingResponse(
            _already_cancelled_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "close",
                "X-Accel-Buffering": "no",
            },
        )

    # Agar model hali yuklab olinayotgan bo'lsa yoki yuklashda xato chiqqan bo'lsa, HTTP so'rovni osiltirib qo'ymay darhol SSE javob qaytaramiz
    if runtime.llm is None and (runtime.is_downloading or runtime.status == "error"):
        def _early_status_stream():
            if runtime.status == "error":
                msg = f"Modelni yuklashda xatolik yuz berdi: {runtime.error_msg or 'noma' + chr(39) + 'lum xato'}"
                reason = "error"
            else:
                pct = f" ({runtime.download_percent:.0f}% — {runtime.download_mb_done:.0f}/{runtime.download_mb_total:.0f} MB)" if runtime.download_percent is not None else ""
                msg = f"⏳ Qwen3.5-2B modeli yuklab olinmoqda{pct}. Yuklanish tugashi bilan bemalol javob beraman, iltimos bir oz kuting..."
                reason = "loading"
            yield f"data: {json.dumps({'type': 'token', 'text': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': reason})}\n\n"

        return StreamingResponse(
            _early_status_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "close",
                "X-Accel-Buffering": "no",
            },
        )

    t_start = time.time()

    # 8-BOSQICH CHAT TARIXI GIGIYENASI (Qayta urinish / Regenerate):
    # Eski yomon/noto'liq assistant javobini SQLite, FTS5, session_memories va KV-keshdan o'chiramiz.
    if req.regenerate and not req.ephemeral_mode:
        try:
            pop_res = pop_last_assistant_message(session_id)
            if pop_res.get("deleted_count", 0) > 0:
                runtime.pending_kv_reset = True
        except Exception:
            pass

    db_history = get_chat_history(session_id, limit=200)
    all_turns = db_history if db_history else [{"role": h.role, "content": h.content} for h in req.history]

    last_assistant_turn = None
    last_user_turn = ""
    last_substantive_user_turn = ""
    for turn in reversed(all_turns):
        if last_assistant_turn is None and turn.get("role") == "assistant" and turn.get("content", "").strip():
            raw_last_a = turn.get("content", "").strip()
            raw_last_a = re.sub(r"\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*\s*$", "", raw_last_a).strip()
            if raw_last_a.count("```") % 2 == 1 and re.search(r"```[a-zA-Z0-9_+-]*\s*$", raw_last_a):
                raw_last_a = re.sub(r"\n?```[a-zA-Z0-9_+-]*\s*$", "", raw_last_a).strip()
            elif raw_last_a.count("```") >= 2 and raw_last_a.rstrip().endswith("```"):
                trimmed_a = raw_last_a.rstrip()
                if trimmed_a.endswith("\n```"):
                    raw_last_a = trimmed_a[:-4]
                elif trimmed_a.endswith("```"):
                    raw_last_a = trimmed_a[:-3]
            last_assistant_turn = raw_last_a
        if turn.get("role") == "user" and turn.get("content", "").strip():
            u_cand = turn.get("content", "").strip()
            if not last_user_turn:
                last_user_turn = u_cand
            if not last_substantive_user_turn and not is_explicit_continue_prompt(u_cand):
                last_substantive_user_turn = u_cand
        if last_assistant_turn and last_user_turn and last_substantive_user_turn:
            break
    if not last_substantive_user_turn:
        last_substantive_user_turn = last_user_turn

    is_ephemeral_session = bool(req.ephemeral_mode)
    should_save_user_msg = False
    user_persisted_early = False
    persisted_user_sessions: set[str] = set()
    user_msg_ids: Dict[str, int] = {}
    if req.continue_last:
        query_for_model = last_user_turn or "To'xtagan joyingdan davom ettir."
    else:
        should_save_user_msg = (
            not is_ephemeral_session
            and not (
                db_history
                and db_history[-1].get("role") == "user"
                and (db_history[-1].get("content") or "").strip() == query
            )
        )
        if not should_save_user_msg and not is_ephemeral_session:
            persisted_user_sessions.add(session_id)
            if db_history:
                for _hrow in reversed(db_history):
                    if _hrow.get("role") == "user" and isinstance(_hrow.get("id"), int):
                        user_msg_ids[session_id] = int(_hrow["id"])
                        break
        query_for_model = query
        # Foydalanuvchi xabarini model tayyor bo'lganda generatsiya boshlanishidan OLDIN DARHOL
        # SQLite bazaga saqlaymiz (model hali yuklanayotgan bo'lsa loading/error qaytishida yetim xabar qolmasligi uchun
        # generator ichida `llm is not None` tasdiqlangach saqlanadi).
        if should_save_user_msg and runtime.llm is not None:
            try:
                _uid_early = create_chat_message_returning_id(session_id, "user", query)
                if _uid_early > 0:
                    user_msg_ids[session_id] = _uid_early
                user_persisted_early = True
                persisted_user_sessions.add(session_id)
            except Exception:
                user_persisted_early = False

    q_low = query_for_model.lower()
    nlp = analyze_uzbek_query(query_for_model)

    is_webapp_req = _is_explicit_webapp_request(q_low)
    is_staged_req = _is_staged_sequence_request(q_low) if not req.continue_last else False
    mentions_explicit_web_files = any(
        w in q_low for w in ("index.html", "style.css", "app.js", "html css", "web ilova", "veb ilova", "sayt yarat")
    )
    is_impl_task = is_implementation_task_prompt(query_for_model) if not req.continue_last else False
    extracted_test_harness = extract_test_harness_from_prompt(query_for_model) if not req.continue_last else None

    prior_turns_raw = (
        [{"role": h.role, "content": h.content} for h in req.history]
        if is_ephemeral_session
        else (db_history if db_history else [{"role": h.role, "content": h.content} for h in req.history])
    )
    # Regenerate / qayta urinish holatida joriy user xabari allaqachon db_history[-1] da bo'lsa,
    # uni prior_turns dan chiqarib tashlaymiz (ikki marta sanalmasligi uchun).
    prior_turns = list(prior_turns_raw)
    if (
        not req.continue_last
        and prior_turns
        and prior_turns[-1].get("role") == "user"
        and (prior_turns[-1].get("content") or "").strip() == query_for_model.strip()
    ):
        prior_turns = prior_turns[:-1]

    turn_signals = analyze_turn_signals(
        query_for_model,
        memory_recall_fn=_is_memory_recall_query,
    )
    is_memory_recall_query = turn_signals.is_memory_recall
    strong_followup_edit_markers = (
        "shu kod", "xatosini", "xatoni tuzat",
        "tuzatib ber", "o'zgartir", "ozgartir", "qo'shib ber",
        "fix the", "above code", "update the", "modify the",
    )
    context_followup_edit_markers = ("oldingi", "yuqoridagi", "avvalgi", "previous")
    has_qosh_edit_verb = bool(
        re.search(r"\bqo['’`]?sh(?:ib|ish|ing|gin|aylik|sak)?\b", q_low)
    )
    has_code_or_ui_edit_noun = bool(
        nlp.get("has_coding")
        or has_explicit_workspace_cue_words(query_for_model)
        or re.search(
            r"\b(?:kod\w*|fayl\w*|tugma\w*|button\w*|sarlavha\w*|header|footer|css|html|js|style|rang\w*|xato\w*)\b",
            q_low,
        )
    )
    is_followup_edit = bool(
        any(m in q_low for m in strong_followup_edit_markers)
        or has_qosh_edit_verb
        or (
            not is_memory_recall_query
            and has_code_or_ui_edit_noun
            and any(m in q_low for m in context_followup_edit_markers)
        )
    )
    is_fresh_standalone_impl = bool(
        is_impl_task and not req.continue_last and not is_followup_edit and len(query_for_model) >= 140
    )

    # 4096 token kontekst oynasida tez prefill (10-20s) va KV-cache barqarorligi uchun
    # suhbat tarixi byudjeti maksimal 3600 belgi qilib cheklanadi (hech qachon 0 qilinmaydi).
    if is_fresh_standalone_impl:
        history_char_budget = 2400
    elif len(query_for_model) > 1500 or req.workspace_open or req.project_id:
        history_char_budget = 2800
    else:
        history_char_budget = 3600

    selected_history = _build_smart_chat_history(
        prior_turns,
        current_user_query=query_for_model,
        max_history_chars=history_char_budget,
        is_continue_mode=req.continue_last,
    )

    # 5.1 & 5.4 AKTIV OYNA: 1-xabar FAQAT loyihaga bog'langan chatda yoki mavzuga aloqador bo'lsa pin qilinadi
    is_project_linked_chat_early = bool(req.project_id is not None or session_id.startswith("project_"))
    if req.continue_last:
        active_history: List[Dict[str, str]] = select_active_history_window(
            selected_history,
            tail_count=MAX_ACTIVE_HISTORY_TAIL,
            include_first=True,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat_early,
        )
    else:
        raw_window = select_active_history_window(
            prior_turns,
            tail_count=MAX_ACTIVE_HISTORY_TAIL,
            include_first=True,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat_early,
        )
        if len(raw_window) > MAX_ACTIVE_HISTORY_TAIL and selected_history:
            first_plan_msg = {
                "role": str(raw_window[0].get("role") or "user"),
                "content": _scrub_sycophantic_opener(str(raw_window[0].get("content") or ""))[:1400],
            }
            tail_three = list(selected_history[-MAX_ACTIVE_HISTORY_TAIL:])
            if tail_three and tail_three[0].get("content") == first_plan_msg.get("content"):
                active_history = tail_three
            else:
                active_history = [first_plan_msg, *tail_three]
        else:
            active_history = select_active_history_window(
                selected_history,
                tail_count=MAX_ACTIVE_HISTORY_TAIL,
                include_first=False,
            )
    has_older_evicted_history = len(prior_turns) > len(active_history)

    # 1. YAXLIT FOYDALANUVCHI PROFILI + TUZILMALI XOTIRA TAYYORLASH
    # (Kontekstga qo'shish 1-bosqich `route_decision` aniqlangach amalga oshiriladi, shunda
    #  tarixiy/umumiy faktik savollarga eski texnik chat xotirasi aslo aralashmaydi.)
    combined_sources: List[Dict[str, str]] = []
    dynamic_grounding_suffix = ""

    # Barcha suhbat va loyihalar bo'ylab amal qiluvchi Yaxlit Foydalanuvchi Profilini jonli yangilash
    if req.continue_last:
        active_user_profile = get_user_profile()
        profile_changed = False
    else:
        active_user_profile, profile_changed = update_user_profile_from_message(
            query_for_model,
            persist=not is_ephemeral_session,
        )
    user_profile_block = format_profile_for_prompt(active_user_profile)

    structured_mem: Dict[str, Any] = {}
    if not is_ephemeral_session:
        structured_mem = update_and_get_session_memory_structured(
            session_id,
            prior_turns,
            active_window_count=len(active_history),
        )
    chat_fts_memory_block = ""

    code_trace_note = (
        analyze_and_verify_code_in_prompt(query_for_model, prior_turns=prior_turns)
        if (not req.continue_last and not is_impl_task)
        else None
    )
    # 1.5. ISH MUHITI VA LOYIHA HOLATINI OLDINDAN ANIQLASH
    # (RAG dublikatini oldini olish va ochiq loyiha / web-sahifa tahririda prefillni tezlashtirish uchun)
    active_proj: Optional[Dict[str, Any]] = None
    is_short_snippet_req = any(p in q_low for p in ("10 qator", "o'n qator", "qisqa kod", "5 qator"))

    resolved_project_id = req.project_id
    if not resolved_project_id and session_id.startswith("project_"):
        try:
            resolved_project_id = int(session_id.split("_", 1)[1])
        except ValueError:
            resolved_project_id = None

    if resolved_project_id:
        active_proj = get_project_by_id(resolved_project_id)
    elif not is_ephemeral_session and session_id:
        # 1 Loyiha = 1 Chat bog'lanishi: chat_id orqali unga biriktirilgan yagona loyihani topamiz
        active_proj = get_project_by_chat_id(session_id)

    combined_runtime_errors: List[str] = []
    _seen_rt_err: set[str] = set()
    for _raw_err in list(req.terminal_errors or []) + list(req.preview_errors or []):
        _clean_err = re.sub(r"\s+", " ", str(_raw_err or "")).strip()
        if not _clean_err:
            continue
        _err_key = _clean_err.lower()
        if _err_key in _seen_rt_err:
            continue
        _seen_rt_err.add(_err_key)
        combined_runtime_errors.append(_clean_err[:260])
        if len(combined_runtime_errors) >= 10:
            break

    preview_dom_report_clean = str(req.preview_dom_report or "").strip()[:850]
    requested_code_target = str(req.code_target or "auto").strip().lower()
    if requested_code_target not in ("chat", "workspace", "auto"):
        requested_code_target = "auto"

    has_preview_diagnostics = bool(combined_runtime_errors or preview_dom_report_clean)
    has_live_workspace = bool(
        requested_code_target == "workspace"
        or req.workspace_open
        or active_proj is not None
        or (req.workspace_files and any(v.strip() for v in req.workspace_files.values() if isinstance(v, str)))
    )
    mentions_explicit_workspace_cue = has_explicit_workspace_cue_words(query_for_model)
    explicit_standalone_tokens = any(
        tok in q_low
        for tok in (
            "node.js", "nodejs", "commonjs", "module.exports", "javascript", "javascripot",
            "typescript", "python", "algoritm", "ekranga nima chiqaradi", "natija nima",
        )
    )
    looks_like_standalone_code_topic = (
        explicit_standalone_tokens
        or (
            bool(nlp.get("has_coding"))
            and not has_live_workspace
            and active_proj is None
            and not mentions_explicit_workspace_cue
        )
    )
    if (
        requested_code_target == "chat"
        and active_proj is None
        and not has_preview_diagnostics
        and not is_webapp_req
        and not mentions_explicit_workspace_cue
    ):
        has_live_workspace = False

    is_standalone_js_problem = (
        bool(code_trace_note)
        or is_impl_task
        or bool(extracted_test_harness)
        or looks_like_standalone_code_topic
        or "output format" in q_low
        or "step 1:" in q_low
    ) and not mentions_explicit_web_files and not is_webapp_req and not is_staged_req and not (
        requested_code_target == "workspace"
    ) and not (
        (has_live_workspace or active_proj is not None)
        and (mentions_explicit_workspace_cue or has_preview_diagnostics or is_followup_edit)
    )

    _live_ws_check_map: Dict[str, str] = dict((active_proj.get("files") if active_proj else None) or {})
    if req.workspace_files:
        for _fk, _fv in req.workspace_files.items():
            if isinstance(_fv, str) and _fv.strip():
                _live_ws_check_map[_fk] = _fv
    has_nonempty_workspace_files = any(
        isinstance(_fv, str)
        and _fv.strip()
        and '<main id="app"></main>' not in _fv
        and "Loyiha karkasi tayyor" not in _fv
        and "interaktiv mantiqiy qismi" not in _fv
        for _fv in _live_ws_check_map.values()
    )

    is_davom_et_msg = (not req.continue_last) and is_explicit_continue_prompt(query_for_model)
    prior_user_webapp_or_ws = any(
        _t.get("role") == "user"
        and (
            _is_explicit_webapp_request(str(_t.get("content") or "").lower())
            or any(
                _fn in str(_t.get("content") or "").lower()
                for _fn in ("index.html", "style.css", "app.js", "loyiha", "fayl", "sayt", "portfel", "portfolio", ".py", ".ts", ".jsx", ".tsx")
            )
        )
        for _t in prior_turns[-8:]
    )
    is_workspace_continue = bool(
        (req.continue_last or is_davom_et_msg)
        and not is_standalone_js_problem
        and (
            active_proj is not None
            or req.workspace_open
            or requested_code_target == "workspace"
            or session_id.startswith("project_")
        )
    )
    is_underspecified_clarify = bool(
        is_underspecified_creation_request(
            query_for_model,
            has_nonempty_files=has_nonempty_workspace_files,
        )
        and not is_standalone_js_problem
        and not is_workspace_continue
        and not has_preview_diagnostics
        and not (req.terminal_context or "").strip()
    )
    if is_underspecified_clarify:
        is_webapp_req = False
    elif (
        requested_code_target == "workspace"
        and active_proj is not None
        and not has_nonempty_workspace_files
        and not is_standalone_js_problem
        and not is_short_snippet_req
        and prior_turns
        and prior_turns[-1].get("role") == "assistant"
        and "?" in str(prior_turns[-1].get("content") or "")
        and "?" not in query_for_model
    ):
        is_webapp_req = True

    requested_tool_scope = (req.tool_scope or "").strip().lower()
    if requested_tool_scope not in ("", "auto", TOOL_SCOPE_VIRTUAL, TOOL_SCOPE_HOST_REPO):
        requested_tool_scope = "auto"
    is_host_repo_cue = is_host_repo_inspection_query(query_for_model)

    preview_errors_for_router = list(combined_runtime_errors)
    if preview_dom_report_clean:
        preview_errors_for_router.append(preview_dom_report_clean[:200])

    workspace_relevant = (
        True
        if is_workspace_continue
        else (
            False
            if is_underspecified_clarify
            else is_query_relevant_to_workspace(
                query_for_model,
                session_id=session_id,
                active_proj=active_proj,
                workspace_files=req.workspace_files,
                terminal_context=req.terminal_context or "",
                preview_errors=preview_errors_for_router,
                is_webapp_req=is_webapp_req,
                is_continue_last=req.continue_last,
                is_followup_edit=is_followup_edit,
                is_standalone_code_problem=is_standalone_js_problem,
                has_live_workspace=has_live_workspace,
                is_memory_recall=is_memory_recall_query,
            )
        )
    )
    effective_workspace_active = bool(
        not is_underspecified_clarify
        and (is_workspace_continue or ((active_proj or has_live_workspace) and workspace_relevant))
    )
    is_host_repo_req_early = bool(
        not req.continue_last
        and not is_davom_et_msg
        and (
            requested_tool_scope == TOOL_SCOPE_HOST_REPO
            or (not effective_workspace_active and is_host_repo_cue)
        )
    )

    # 1-BOSQICH AQLLI PYTHON ROUTER: har bir so'rovni 4 ta qat'iy rejimdan biriga ajratadi
    # (`simple_chat`, `knowledge_rag`, `workspace_read`, `workspace_edit`)
    allow_webapp_workspace_route = bool(
        (is_webapp_req and requested_code_target != "chat")
        or (requested_code_target == "workspace" and effective_workspace_active and bool(nlp.get("has_coding")))
        or (active_proj is not None and workspace_relevant and is_webapp_req)
    )
    route_decision = route_user_request(
        query_for_model,
        has_workspace=effective_workspace_active,
        has_project=bool(active_proj is not None and workspace_relevant),
        has_nonempty_files=has_nonempty_workspace_files,
        explicit_use_rag=bool(req.use_rag),
        is_webapp_request=allow_webapp_workspace_route,
        is_continue_last=bool(req.continue_last),
        is_standalone_code_problem=bool(is_standalone_js_problem),
        is_memory_recall=is_memory_recall_query,
        is_host_repo=is_host_repo_req_early,
    )

    # Follow-up search / faktik e'tiroz qarori yagona `turn_planner.resolve_followup_search` orqali hal qilinadi.
    followup_res = resolve_followup_search(
        turn_signals,
        prior_turns=prior_turns,
        route_decision=route_decision,
        effective_workspace_active=effective_workspace_active,
        resolve_contextual_fn=resolve_contextual_search_query,
        is_disagreement_fn=_web_search_mod.is_factual_disagreement_followup,
        is_followup_cmd_fn=is_followup_search_command,
        route_fn=route_user_request,
    )
    effective_web_search_query = followup_res.effective_query
    is_followup_search_req = followup_res.is_followup_search
    route_decision = followup_res.route_decision

    is_meta_self_q = turn_signals.is_meta_self
    meta_self_reason = turn_signals.meta_self_reason
    is_direct_conv_q = turn_signals.is_direct_conv
    _direct_conv_reason = turn_signals.direct_conv_reason
    is_assistant_self_q = turn_signals.is_assistant_self

    # 8-BOSQICH XOTIRA VA RAG IZOLYATSIYASI:
    # Tarixiy / adabiy / umumiy faktik savollarda oldingi texnik suhbat xotirasi (`SQLite`, `LRU`, kodlar)
    # na `<conversation_memory>`, na `<chat_memory>` orqali kontekstga aralashmaydi.
    # Shuningdek "sen kimsan?" kabi assistent identifikatsiyasi savollarida eski suhbat xotirasi chalkashtirmaydi.
    is_factual_non_tech_query = bool(
        route_decision.mode == "knowledge_rag"
        and not is_memory_recall_query
        and not is_technical_or_coding_query(query_for_model)
        and not effective_workspace_active
    )
    active_project_id: Optional[int] = (
        int(active_proj["id"])
        if (active_proj is not None and active_proj.get("id"))
        else (int(req.project_id) if (req.project_id is not None and int(req.project_id) > 0) else None)
    )
    authorized_history_sids: List[str] = [session_id]
    if not is_ephemeral_session:
        try:
            authorized_history_sids, _auth_sid_meta = get_authorized_session_ids(
                session_id,
                project_id=active_project_id,
                include_related_sessions=bool(active_project_id is not None),
            )
        except Exception:
            authorized_history_sids = [session_id]

    is_tiny_greeting_early = (
        route_decision.mode == "simple_chat"
        or (nlp.get("intent") == "greeting" and len(query_for_model.split()) <= 3)
    )
    is_ordinal_memory_recall = False
    chat_history_trace: Dict[str, Any] = {
        "hits_count": 0,
        "skipped": False,
        "skip_reason": "",
        "duration_ms": 0,
    }
    project_memory_trace: Dict[str, Any] = {
        "hits_count": 0,
        "skipped": True,
        "skip_reason": "no_active_project",
        "duration_ms": 0,
    }
    if (
        not is_ephemeral_session
        and not req.continue_last
        and not is_fresh_standalone_impl
        and not is_assistant_self_q
    ):
        unified_mem_block = build_unified_memory_block(
            structured_memory=structured_mem,
            recalled_matches=[],
            has_evicted_turns=bool(has_older_evicted_history and (is_memory_recall_query or not is_factual_non_tech_query)),
            explicit_recall=is_memory_recall_query,
            user_profile_block=user_profile_block,
            profile_in_system=False,
            include_technical_memory=not is_factual_non_tech_query,
        ).strip()
        if unified_mem_block:
            dynamic_grounding_suffix += "\n\n" + unified_mem_block
        t_mem_q = time.perf_counter()
        fts_mem_res = search_chat_fts5_memory(
            session_id,
            query_for_model,
            active_recent_messages=active_history,
            top_k=3 if is_memory_recall_query else 2,
            max_chars=MAX_CHAT_MEMORY_CHARS,
            exclude_technical_for_factual=is_factual_non_tech_query,
            allowed_session_ids=authorized_history_sids,
            fallback_rows=prior_turns,
        )
        chat_history_trace["duration_ms"] = max(0, int((time.perf_counter() - t_mem_q) * 1000))
        if fts_mem_res.get("triggered") and fts_mem_res.get("chat_memory_block"):
            is_ordinal_memory_recall = fts_mem_res.get("reason") == "ordinal_lookup"
            chat_fts_memory_block = str(fts_mem_res["chat_memory_block"]).strip()
            dynamic_grounding_suffix += "\n\n" + chat_fts_memory_block
            chat_history_trace["hits_count"] = int(fts_mem_res.get("matched_count") or len(fts_mem_res.get("matches") or []) or 1)
        else:
            chat_history_trace["hits_count"] = 0
            chat_history_trace["skip_reason"] = str(fts_mem_res.get("reason") or "")

        # Phase 3.1 + 3.2: Loyiha bo'yicha doimiy `<project_memory>` faqat loyiha/texnik/recall kontekstida qo'shiladi;
        # oddiy suhbat/salomlashuv (`simple_chat`) da loyiha xotirasi kontekstga kiritilmaydi.
        skip_proj_mem_for_casual = bool(
            is_tiny_greeting_early and not is_memory_recall_query and not effective_workspace_active
        )
        if active_project_id is not None and not is_factual_non_tech_query and not skip_proj_mem_for_casual:
            t_pm = time.perf_counter()
            try:
                proj_mem_rec = get_project_memory(active_project_id)
                proj_mem_block = format_project_memory_for_prompt(
                    proj_mem_rec.get("memory"),
                    project_title=str((active_proj or {}).get("title") or ""),
                    project_id=active_project_id,
                ).strip()
                if proj_mem_block:
                    dynamic_grounding_suffix += "\n\n" + proj_mem_block
                    project_memory_trace = {
                        "hits_count": 1,
                        "skipped": False,
                        "skip_reason": "",
                        "duration_ms": max(0, int((time.perf_counter() - t_pm) * 1000)),
                    }
                else:
                    project_memory_trace = {
                        "hits_count": 0,
                        "skipped": False,
                        "skip_reason": "empty_project_memory",
                        "duration_ms": max(0, int((time.perf_counter() - t_pm) * 1000)),
                    }
            except Exception:
                pass
        elif active_project_id is not None:
            project_memory_trace = {
                "hits_count": 0,
                "skipped": True,
                "skip_reason": "simple_chat" if skip_proj_mem_for_casual else "factual_isolation",
                "duration_ms": 0,
            }
    else:
        chat_history_trace = {
            "hits_count": 0,
            "skipped": True,
            "skip_reason": (
                "ephemeral" if is_ephemeral_session else (
                    "continue_last" if req.continue_last else (
                        "standalone_impl" if is_fresh_standalone_impl else "assistant_self"
                    )
                )
            ),
            "duration_ms": 0,
        }

    is_code_exec_req = is_ephemeral_code_execution_request(query_for_model)
    is_pure_coding_puzzle = bool(is_code_exec_req or is_impl_task or code_trace_note)

    # 2-BOSQICH RAG SKIP QOIDASI:
    # `workspace_*`, `simple_chat`, <4 belgi va davomiy buyruqlarda ("1", "2", "davom et", "batafsil",
    # "qisqartir", "jadval qil") FTS5/RAG qidiruvi umuman ishlamaydi.
    # Kiberxavfsizlik / kod auditi so'rovlarida kod parchasi bo'lsa ham `tech_docs_fts` (`security`) faol qoladi.
    is_security_audit_rag = bool(
        route_decision.rag_target == "tech" and "security" in (route_decision.tech_categories or ())
    )

    should_query_rag = bool(
        route_decision.use_rag
        and not is_followup_search_req
        and not req.continue_last
        and not is_davom_et_msg
        and (not is_pure_coding_puzzle or is_security_audit_rag)
        and not is_memory_recall_query
        and not effective_workspace_active
        and not is_webapp_req
        and not is_host_repo_req_early
    )

    # 5. SYSTEM PROMPT (KV-cache prefiksini saqlash uchun o'zgarmas) VA REJIM ANIQLASH
    custom_sys = (req.custom_prompt or "").strip()
    raw_sys_prompt = custom_sys if len(custom_sys) >= MIN_VALID_SYSTEM_PROMPT_LEN else _sanitize_system_prompt(active_system_prompt)
    # 6-BOSQICH: Faol loyiha yoki aniq `workspace` rejimi tanlanmagan ("Suhbat") rejimida modelga
    # `<file>` qoidasi yuborilmaydi — oddiy savollar kalit so'z taxmini tufayli Ish muhitiga oqib ketmaydi.
    is_workspace_or_webapp_session = bool(
        effective_workspace_active
        or requested_code_target == "workspace"
        or is_workspace_continue
        or route_decision.mode in ("workspace_read", "workspace_edit")
    )
    sys_prompt = ensure_studio_awareness_in_system_prompt(
        raw_sys_prompt,
        include_studio_rule=is_workspace_or_webapp_session,
    )
    is_custom_sys_prompt = raw_sys_prompt.strip() != DEFAULT_SYSTEM_PROMPT.strip()
    effective_sys_prompt = resolve_system_prompt_placeholders(sys_prompt)

    is_tiny_greeting = nlp.get("intent") == "greeting" and len(query_for_model.split()) <= 3
    is_math_logic_query = _is_math_or_logic_query(
        query_for_model,
        nlp,
        is_impl_task=is_impl_task,
        has_test_harness=bool(extracted_test_harness),
        has_code_trace=bool(code_trace_note),
    )
    chat_run_mode = _normalize_chat_run_mode(req.mode)
    resolved_think_mode, effective_thinking = resolve_effective_thinking(
        think_mode=req.think_mode,
        legacy_thinking_mode=req.thinking_mode,
        default_think_mode=active_think_mode,
        route_mode=route_decision.mode,
        query=query_for_model,
        chat_run_mode=chat_run_mode,
        knowledge_lane=route_decision.knowledge_lane,
        is_continue_last=(req.continue_last or is_davom_et_msg),
        is_tiny_greeting=is_tiny_greeting,
        is_math_logic_query=is_math_logic_query,
        is_impl_task=is_impl_task,
        is_underspecified_clarify=is_underspecified_clarify,
        is_memory_recall_query=is_memory_recall_query,
    )
    ui_run_mode: str = chat_run_mode or ("think" if effective_thinking else "standard")
    wants_code_only = any(
        m in q_low
        for m in (
            "return only", "only code", "only the function", "provide only",
            "without explanation", "no explanation", "nothing else", "faqat kod",
        )
    )
    if req.continue_last:
        dynamic_grounding_suffix += CONTINUATION_PROMPT_ADDON

    first_user_msg_for_title = ""
    for _t in prior_turns:
        if _t.get("role") == "user" and (_t.get("content") or "").strip():
            first_user_msg_for_title = str(_t.get("content") or "").strip()
            break
    if not first_user_msg_for_title:
        first_user_msg_for_title = query_for_model

    def _derive_auto_project_title() -> str:
        explicit_t = (req.project_title or "").strip()
        if explicit_t and explicit_t != "Yangi Loyiha":
            return explicit_t[:48]
        src_title = (first_user_msg_for_title or query_for_model or "").strip()
        clean_q = re.sub(
            r"^(?:salom[\s,!.]*)?(?:menga|iltimos|yangi|shu|bitta)\s+",
            "",
            src_title,
            flags=re.IGNORECASE,
        )
        clean_q = re.sub(r"\s+", " ", clean_q).strip()
        return clean_q[:36].strip() or "Web Loyiha"

    combined_sources: List[Dict[str, Any]] = []

    def token_event_generator():
        nonlocal my_stop_epoch, user_persisted_early, active_history, dynamic_grounding_suffix
        yield ": connected\n\n"
        _trace_emitter = StreamTraceEmitter(
            trace_id=f"tr-{session_id}-{my_session_req_id}-{int(t_start * 1000)}",
            t_start=t_start,
            ui_run_mode=ui_run_mode,
        )
        _trace_ms = _trace_emitter.trace_ms
        _trace_sse = _trace_emitter.trace_sse
        _open_trace_stage = _trace_emitter.open_stage
        _close_trace_stage = _trace_emitter.close_stage
        _fail_trace_stage = _trace_emitter.fail_stage
        _make_status_stage = _trace_emitter.status_stage

        # Eng birinchi SSE event: session_id darhol bazaga yozilganini va frontend SUHBATLAR ro'yxatini
        # javob tugashini kutmasdan darhol yangilashi mumkinligini bildiradi.
        if should_save_user_msg and not user_persisted_early and not is_ephemeral_session and runtime.llm is not None:
            try:
                _uid_gen = create_chat_message_returning_id(session_id, "user", query)
                if _uid_gen > 0:
                    user_msg_ids[session_id] = _uid_gen
                user_persisted_early = True
                persisted_user_sessions.add(session_id)
            except Exception:
                pass
        yield f"data: {json.dumps({'type': 'session_ready', 'session_id': session_id, 'project_id': (active_proj['id'] if active_proj else None)})}\n\n"
        # Aniq SSE bosqichi 1: routing + jonli Reading status pill + Execution Trace
        yield _open_trace_stage(
            "routing",
            label="Yo'nalish tanlandi",
            detail=f"{route_decision.mode} · {route_decision.knowledge_lane}",
            trigger_source="pipeline_router",
        )
        yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'routing', 'mode': route_decision.mode}))}\n\n"
        yield _close_trace_stage(
            "routing",
            detail=f"Rejim: {route_decision.mode}, Yo'nalish: {route_decision.knowledge_lane}",
        )

        reading_detail = (
            "Loyiha fayllari o'qilmoqda..."
            if effective_workspace_active
            else ("Bilim bazasi tekshirilmoqda..." if should_query_rag else "So'rov tahlil qilinmoqda...")
        )
        yield _open_trace_stage(
            "reading",
            label="Kontekst tayyorlanmoqda",
            detail=reading_detail,
            trigger_source="context_builder",
        )
        yield _make_status_stage("reading", detail=reading_detail)
        yield _trace_sse(
            "agent_retrieval_started",
            source="chat_history",
            query=query_for_model[:120],
            skipped=bool(chat_history_trace.get("skipped")),
            skip_reason=chat_history_trace.get("skip_reason") or None,
        )
        yield _trace_sse(
            "agent_retrieval_completed",
            source="chat_history",
            hits_count=int(chat_history_trace.get("hits_count") or 0),
            duration_ms=int(chat_history_trace.get("duration_ms") or 0),
            skipped=bool(chat_history_trace.get("skipped")),
            skip_reason=chat_history_trace.get("skip_reason") or None,
        )
        if active_project_id is not None or not project_memory_trace.get("skipped"):
            yield _trace_sse(
                "agent_retrieval_started",
                source="project_memory",
                query=query_for_model[:120],
                skipped=bool(project_memory_trace.get("skipped")),
                skip_reason=project_memory_trace.get("skip_reason") or None,
            )
            yield _trace_sse(
                "agent_retrieval_completed",
                source="project_memory",
                hits_count=int(project_memory_trace.get("hits_count") or 0),
                duration_ms=int(project_memory_trace.get("duration_ms") or 0),
                skipped=bool(project_memory_trace.get("skipped")),
                skip_reason=project_memory_trace.get("skip_reason") or None,
            )
        if profile_changed:
            yield f"data: {json.dumps({'type': 'profile_updated', 'profile': active_user_profile}, ensure_ascii=False)}\n\n"

        if active_proj and effective_workspace_active:
            ws_keys = list((active_proj.get("files") or {}).keys())
            yield f"data: {json.dumps({'type': 'workspace_status', 'stage': 'reading', 'files': ws_keys})}\n\n"
            yield _trace_sse(
                "agent_retrieval_started",
                source="workspace",
                query=query_for_model[:120],
                skipped=False,
            )
            yield _trace_sse(
                "agent_retrieval_completed",
                source="workspace",
                hits_count=len(ws_keys),
                duration_ms=1,
                skipped=False,
                top_titles=ws_keys[:3],
            )
            if ws_keys:
                yield _make_status_stage("reading", detail=f"Loyiha fayllari ({len(ws_keys)} ta)")
        yield _close_trace_stage("reading", detail=reading_detail)

        _is_live_web_real = live_web_search is _web_search_mod.live_web_search
        grounding_res: GroundingRetrievalResult = yield from run_grounding_retrieval_stage(
            route_decision=route_decision,
            turn_signals=turn_signals,
            nlp=nlp,
            query_for_model=query_for_model,
            effective_web_search_query=effective_web_search_query,
            dynamic_grounding_suffix=dynamic_grounding_suffix,
            combined_sources=combined_sources,
            active_runtime_settings=active_runtime_settings,
            req_use_rag=bool(req.use_rag),
            req_ephemeral_search=bool(req.ephemeral_search),
            req_continue_last=bool(req.continue_last),
            should_query_rag=should_query_rag,
            is_followup_search_req=is_followup_search_req,
            is_davom_et_msg=is_davom_et_msg,
            is_tiny_greeting_early=is_tiny_greeting_early,
            is_pure_coding_puzzle=is_pure_coding_puzzle,
            effective_workspace_active=effective_workspace_active,
            is_webapp_req=is_webapp_req,
            is_host_repo_req_early=is_host_repo_req_early,
            is_memory_recall_query=is_memory_recall_query,
            is_meta_self_q=is_meta_self_q,
            chat_run_mode=chat_run_mode,
            session_id=session_id,
            runtime=runtime,
            my_session_req_id=my_session_req_id,
            my_stop_epoch=my_stop_epoch,
            fast_rag_max_docs=FAST_RAG_MAX_DOCS,
            fast_rag_max_chars=FAST_RAG_MAX_CHARS,
            max_tech_rag_docs=MAX_TECH_RAG_DOCS,
            max_rag_docs=MAX_RAG_DOCS,
            max_tech_rag_chars=MAX_TECH_RAG_CHARS,
            max_factual_rag_chars=MAX_FACTUAL_RAG_CHARS,
            max_rag_context_chars=MAX_RAG_CONTEXT_CHARS,
            default_web_timeout_sec=DEFAULT_WEB_TIMEOUT_SEC,
            fast_web_timeout_sec=FAST_WEB_TIMEOUT_SEC,
            empty_web_search_web_context=EMPTY_WEB_SEARCH_WEB_CONTEXT,
            trace_emitter=_trace_emitter,
            enrich_sse_event_fn=_enrich_sse_event_with_ui_status,
            retrieve_hybrid_knowledge_fn=retrieve_hybrid_knowledge,
            filter_and_pack_rag_results_fn=filter_and_pack_rag_results,
            plan_web_search_fn=plan_web_search,
            live_web_search_fn=live_web_search,
            ephemeral_deep_web_search_fn=_ephemeral_deep_web_search,
            verify_grounding_fn=verify_and_reconcile_grounding_sources,
            format_web_context_block_fn=format_web_context_block,
            search_orchestrator_cls=SearchOrchestrator,
            wikidata_provider=wikidata_search_provider,
            default_wikidata_provider=_default_wikidata_provider,
            openalex_provider=openalex_search_provider,
            default_openalex_provider=_default_openalex_provider,
            mdn_provider=mdn_docs_search_provider,
            default_mdn_provider=_default_mdn_provider,
            is_live_web_real=_is_live_web_real,
            get_session_topic_digests_fn=get_session_topic_digests,
            normalize_web_timeout_sec_fn=normalize_web_timeout_sec,
            needs_wiki_tables_fn=_web_search_mod._needs_wiki_tables,
            needs_deep_wiki_sections_fn=_web_search_mod._needs_deep_wiki_sections,
        )
        knowledge_lane = grounding_res.knowledge_lane
        is_live_news_lane = grounding_res.is_live_news_lane
        context_grounding_parts = grounding_res.context_grounding_parts
        ephemeral_search_hits = grounding_res.ephemeral_search_hits
        web_context_block = grounding_res.web_context_block
        web_search_is_enabled = grounding_res.web_search_is_enabled
        should_run_live_web = grounding_res.should_run_live_web
        source_verification = grounding_res.source_verification
        dynamic_grounding_suffix = grounding_res.dynamic_grounding_suffix
        search_orchestrator = grounding_res.search_orchestrator

        # Diskdagi Local RAG (foydalanuvchi import qilgan kod/hujjatlar + verified misollar)
        # Qat'iy threshold (min_score=0.30): mos kelmasa HECH NARSA qo'shilmaydi;
        # top-3 kesim va token byudjeti bilan `<retrieved_data>` (ma'lumot, ko'rsatma EMAS) sifatida ulanadi.
        if (
            not req.continue_last
            and not is_davom_et_msg
            and not is_live_news_lane
            and not is_memory_recall_query
            and not (nlp.get("intent") == "greeting" and len(query_for_model.split()) <= 3)
            and not is_ephemeral_session
        ):
            try:
                from local_rag import get_local_rag_store
                _lrag_store = get_local_rag_store()
                _lrag_stats = _lrag_store.get_stats()
                if (_lrag_stats.get("chunks_count") or 0) > 0:
                    _lrag_hits = _lrag_store.search(
                        query_for_model,
                        top_k=3,
                        max_tokens=650,
                        min_score=0.30,
                        expand_uzbek=True,
                    )
                    if _lrag_hits:
                        _lrag_block = _lrag_store.format_as_data_block(_lrag_hits)
                        if _lrag_block:
                            context_grounding_parts.append(_lrag_block)
                        for _lh in _lrag_hits:
                            combined_sources.append({
                                "title": f"{_lh['path']}:{_lh['symbol']}",
                                "source": "local_rag",
                                "path": _lh["path"],
                                "symbol": _lh["symbol"],
                                "score": _lh["score"],
                                "confidence": int(round(float(_lh["score"]) * 100)),
                                "snippet": str(_lh["content"] or "")[:240],
                            })
            except Exception as _lrag_exc:
                print(f"[LocalRAG][NonFatal] {_lrag_exc}", flush=True)

        chat_profile = classify_chat_profile(
            query_for_model,
            nlp,
            has_active_project=effective_workspace_active,
            is_webapp_req=is_webapp_req,
            is_impl_task=is_impl_task,
            has_test_harness=bool(extracted_test_harness),
            has_code_trace=bool(code_trace_note),
            is_standalone_js_problem=is_standalone_js_problem,
            is_continue_last=(req.continue_last or is_davom_et_msg),
            use_rag_doc=bool(combined_sources) or bool(web_context_block) or bool(should_run_live_web) or req.use_rag,
            route_mode=route_decision.mode,
        )

        preflight_res: PreflightGroundingResult = yield from build_preflight_and_workspace_grounding(
            dynamic_grounding_suffix=dynamic_grounding_suffix,
            req_continue_last=bool(req.continue_last),
            req_images=req.images,
            req_image_base64=req.image_base64,
            req_terminal_context=req.terminal_context,
            req_project_title=req.project_title,
            req_workspace_files=req.workspace_files,
            req_active_file=req.active_file,
            code_trace_note=code_trace_note,
            combined_runtime_errors=combined_runtime_errors,
            preview_dom_report_clean=preview_dom_report_clean,
            chat_profile=chat_profile,
            route_mode=route_decision.mode,
            effective_workspace_active=effective_workspace_active,
            is_short_snippet_req=is_short_snippet_req,
            is_standalone_js_problem=is_standalone_js_problem,
            is_davom_et_msg=is_davom_et_msg,
            active_proj=active_proj,
            q_low=q_low,
            query_for_model=query_for_model,
            nlp=nlp,
            context_grounding_parts=context_grounding_parts,
            max_ocr_chat_images=MAX_OCR_CHAT_IMAGES,
            extract_text_from_base64_fn=extract_text_from_base64,
            format_ocr_results_for_prompt_fn=format_ocr_results_for_prompt,
            validate_html_js_dom_sync_fn=validate_html_js_dom_sync,
            build_selective_workspace_context_fn=build_selective_workspace_context,
            classify_rag_domain_fn=classify_rag_domain,
            retrieve_hybrid_knowledge_fn=retrieve_hybrid_knowledge,
            filter_and_pack_rag_results_fn=filter_and_pack_rag_results,
        )
        dynamic_grounding_suffix = preflight_res.dynamic_grounding_suffix
        term_ctx = preflight_res.term_ctx
        preflight_live_ws_map = preflight_res.preflight_live_ws_map
        preview_err_list = preflight_res.preview_err_list
        will_run_rag = grounding_res.will_run_rag


        is_project_code_task = (
            chat_profile != "casual"
            and route_decision.mode != "workspace_read"
            and (effective_workspace_active or (is_webapp_req and not is_staged_req))
            and not is_short_snippet_req
            and not is_standalone_js_problem
            and not (is_staged_req and not term_ctx)
        )
        model_web_search_tool_enabled = compute_model_web_tool_enabled(
            turn_signals,
            web_search_enabled=web_search_is_enabled,
            chat_run_mode=chat_run_mode,
            knowledge_lane=knowledge_lane,
            effective_workspace_active=effective_workspace_active,
            is_webapp_req=is_webapp_req,
            is_project_code_task=is_project_code_task,
            is_continue_last=req.continue_last,
            is_davom_et_msg=is_davom_et_msg,
            is_tiny_greeting=is_tiny_greeting,
            is_pure_coding_puzzle=is_pure_coding_puzzle,
            is_followup_search_req=is_followup_search_req,
            has_offline_rag_hits=bool(combined_sources),
        )
        model_rag_search_tool_enabled = compute_model_rag_tool_enabled(
            turn_signals,
            chat_run_mode=chat_run_mode,
            is_webapp_req=is_webapp_req,
            is_project_code_task=is_project_code_task,
            is_continue_last=req.continue_last,
            is_davom_et_msg=is_davom_et_msg,
            is_tiny_greeting=is_tiny_greeting,
            is_followup_search_req=is_followup_search_req,
        )
        if (is_project_code_task or route_decision.mode == "workspace_read") and effective_workspace_active and not req.continue_last:
            active_history = _compact_older_project_turns_in_history(active_history)

        is_project_linked_chat = bool(active_proj is not None or session_id.startswith("project_"))
        effective_history_tail = (
            2
            if (
                chat_run_mode == "fast"
                and not is_project_linked_chat
                and not req.continue_last
                and not is_davom_et_msg
                and not is_memory_recall_query
            )
            else MAX_ACTIVE_HISTORY_TAIL
        )
        cleaned_history: List[Dict[str, str]] = select_active_history_window(
            active_history,
            tail_count=effective_history_tail,
            include_first=True,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat,
        )

        compact_rule_hints: List[str] = []
        if is_davom_et_msg:
            if is_workspace_continue and last_substantive_user_turn:
                compact_rule_hints.append(
                    f"[Davom ettirish: Oldingi vazifa — «{last_substantive_user_turn[:180]}». "
                    'Mavjud fayllar kontekstda berilgan; yangilangan to\'liq kodni darhol <file path="index.html">...</file> ichida yozib yakunla.]'
                )
            elif is_workspace_continue:
                compact_rule_hints.append(
                    '[Ish muhiti davomi: Mavjud fayllar kontekstda berilgan. Yangilangan yoki tugallanmagan to\'liq kodni darhol <file path="index.html">...</file> ichida yoz.]'
                )
            else:
                compact_rule_hints.append(DAVOM_ET_CONTINUE_HINT)
        if not req.continue_last:
            is_casual_greeting_turn = bool(
                (is_tiny_greeting or turn_signals.is_simple_greeting)
                and not is_davom_et_msg
                and not is_followup_search_req
                and not is_meta_self_q
                and not effective_workspace_active
                and not is_webapp_req
            )
            if is_casual_greeting_turn:
                _first_greet_word = re.sub(r"[^a-zа-яё']+", " ", q_low).strip().split()[:1]
                _is_explicit_salom = bool(
                    nlp.get("intent") == "greeting"
                    or (_first_greet_word and _first_greet_word[0] in ("salom", "assalom", "assalomu", "hello", "hi", "hey", "xayrli"))
                )
                if _is_explicit_salom:
                    compact_rule_hints.append(
                        "[Salomlashuv: samimiy va tabiiy 1 qisqa gapda alik ol (masalan «Salom! Qanday yordam bera olaman?» yoki «Vaalaykum assalom! Sizga qanday yordam bera olaman?»). Sanani, qoidalaringni yoki «savolingiz yo'q» degan gapni yozma.]"
                    )
                else:
                    compact_rule_hints.append(
                        "[Qisqa suhbat: tabiiy, samimiy va 1-2 qisqa gapda javob ber. Sanani, qoidalaringni yoki «savolingiz yo'q» degan gapni yozma.]"
                    )
            elif chat_run_mode == "fast" and not effective_workspace_active and not is_webapp_req:
                compact_rule_hints.append(
                    "[Fast rejim: shablon kirish ('Albatta!', 'Keling ko'rib chiqamiz') va savolni takrorlashsiz, jonli va tabiiy o'zbek tilida lo'nda, aniq javob ber.]"
                )
            if is_custom_sys_prompt:
                compact_rule_hints.append(CUSTOM_PROMPT_GROUNDING_GUARD)
            if is_assistant_self_q and not is_casual_greeting_turn:
                compact_rule_hints.append(
                    "[Imkoniyatlaring: 1) Chatga yuborilgan rasm/skrinshotdagi matn va kodni oflayn OCR orqali o'qib tahlil qilasan ('rasmni ko'ra olmayman' dema); 2) Ish muhitida (Kod, Jonli Preview va Terminal) loyiha yaratib tahrirlaysan; 3) Oflayn bilim bazasi va jonli web_search orqali faktlarni topasan. Oddiy va aniq javob ber.]"
                )
            if is_live_news_lane and web_context_block and not req.continue_last:
                compact_rule_hints.append(
                    "[Yangiliklar aniqligi: Har bir [1],[2],[3] band alohida mustaqil xabar — turli bandlardagi shaxs, klub, lavozim yoki sanani bir-biriga qo'shma; manbadagi aniq sanani o'zgartirma.]"
                )
            elif web_context_block and not req.continue_last and not is_casual_greeting_turn:
                compact_rule_hints.append(
                    "[Qidiruv asosida aniq javob: Avval savolga to'g'ridan-to'g'ri javob ber, so'ng <web_context> faktlarini sof o'zbek tilida (xatosiz imlo, kalkalarsiz) asosiy jihatlari bilan to'liq yorit. Turli shaxs/davlat/davrlarni aralashtirma; foydalanuvchi atama shartiga rioya qil.]"
                )
            if is_staged_req:
                compact_rule_hints.append(
                    "[Bosqichli tartib: Hozir FAQAT 1-bosqich kodini yoz, keyingilarini yozma va oxirida tasdiq so'ra.]"
                )
            if (
                not is_webapp_req
                and not is_project_code_task
                and not _has_explicit_brevity_constraint(query_for_model)
                and should_append_math_rule(
                    query_for_model,
                    is_math_logic_query=is_math_logic_query,
                    effective_thinking=effective_thinking,
                )
            ):
                compact_rule_hints.append(
                    "[Hisob: LaTeX $$ siz oddiy matnda x tenglama tuzib yech va javobni shartga qo'yib tekshir.]"
                )
            if should_append_format_cue(q_low) and not is_impl_task:
                fmt_cue = _detect_response_format_cue(q_low)
                if fmt_cue:
                    compact_rule_hints.append(fmt_cue)

            if chat_profile != "casual" and not is_impl_task:
                colloq_hint = build_uzbek_colloquial_hint(query_for_model)
                if colloq_hint:
                    compact_rule_hints.append(colloq_hint)
                if cleaned_history and len(query_for_model) <= 95:
                    prior_assistant_snippet = (last_assistant_turn or "")[:90].replace("\n", " ").strip()
                    intent_hint = build_uzbek_intent_hint(
                        query_for_model,
                        prior_user_topic=last_user_turn,
                        prior_assistant_topic=prior_assistant_snippet,
                    )
                    if intent_hint:
                        compact_rule_hints.append(intent_hint)

        is_standalone_exec_only = bool(
            is_code_exec_req
            and not effective_workspace_active
            and not is_webapp_req
        )
        if is_standalone_exec_only and not req.continue_last:
            compact_rule_hints.append(
                "[Sandbox: Yechimni ```javascript/```python/```sql blokida (`console.log`/`print` bilan) yoz; tizim uni avtomatik bajarib natijani qo'shadi.]"
            )

        if is_underspecified_clarify and not req.continue_last:
            compact_rule_hints.append(
                "[Tezkor aniqlashtirish: So'rov umumiy. Kod yozmay, foydalanuvchidan 2-3 ta qisqa savol "
                "(har savolda qavs ichida 2-4 ta qisqa variant bilan, masalan: (shaxsiy portfel, blog, do'kon, landing page)) so'rab aniqlashtir.]"
            )
        elif not req.continue_last and chat_profile != "casual":
            if requested_code_target == "workspace" and is_project_code_task:
                compact_rule_hints.append(
                    '[Ish muhiti: Faqat to\'liq kodni <file path="index.html">...</file> tegida yoz. Masalan:\n<file path="app.js">function add(a,b){return a+b;}</file>]'
                )
            elif (
                requested_code_target == "chat"
                and not effective_workspace_active
                and (bool(nlp.get("has_coding")) or is_standalone_js_problem)
            ):
                compact_rule_hints.append(
                    "[Chat kodi: Kodni faqat ```til blokida chatda yoz (<file> tegini ishlatma). Masalan: ```js\nfunction add(a,b){return a+b;}\n```]"
                )
            if (is_impl_task or is_project_code_task or chat_profile == "coding_or_project") and len(query_for_model) >= 160:
                compact_rule_hints.append(
                    "[Yirik vazifa: Kodni kichik, alohida funksiyalarga bo'lib yoz.]"
                )

        compact_hints_str = compact_grounding_hints(compact_rule_hints, max_chars=520)
        if compact_hints_str:
            dynamic_grounding_suffix += compact_hints_str
        has_strong_verified_web = bool(
            web_context_block
            and source_verification.get("verified")
            and len(ephemeral_search_hits) >= 2
            and not source_verification.get("missing_requested_names")
        )
        has_strong_rag_hits = bool(
            combined_sources
            and not is_live_news_lane
            and not is_followup_search_req
            and any(float(s.get("confidence") or 0) >= 85 for s in combined_sources)
        )
        model_search_tool_hint = (
            build_model_search_tool_hint(
                allow_web=model_web_search_tool_enabled,
                allow_rag=model_rag_search_tool_enabled,
                preturn_rag_ran=will_run_rag,
                has_rag_hits=bool(combined_sources),
                has_strong_verified_web=has_strong_verified_web,
                has_strong_rag_hits=has_strong_rag_hits,
            )
            if not req.continue_last
            else ""
        )
        if model_search_tool_hint:
            dynamic_grounding_suffix += "\n\n" + model_search_tool_hint

        # Agar jonli <web_context> mavjud bo'lsa yoki offline RAG natija bermagan bo'lsa,
        # takroriy LAYER2_KNOWLEDGE_RAG_RULE ni olib tashlab 2B model diqqatini toza saqlaymiz.
        skip_redundant_rag_layer2 = bool(
            route_decision.mode == "knowledge_rag"
            and (web_context_block or not combined_sources)
        )
        layer2_rule = "" if (req.continue_last or skip_redundant_rag_layer2) else get_layer2_mode_rule(route_decision.mode)
        layer2_prefix = f"\n\n[Rejim qoidasi: {layer2_rule}]" if layer2_rule else ""

        raw_messages: List[Dict[str, str]] = [{"role": "system", "content": effective_sys_prompt}]
        raw_messages.extend(cleaned_history)
        if not req.continue_last or not cleaned_history or cleaned_history[-1].get("role") != "user":
            _wants_year_hint = bool(
                not req.continue_last
                and not is_tiny_greeting_early
                and not is_direct_conv_q
                and not is_meta_self_q
                and not is_pure_historical_query(query_for_model)
                and (
                    is_live_news_lane
                    or bool(re.search(r"\b(?:202[4-9]|203\d|bu\s+yil|joriy\s+yil|shu\s+yil|hozirgi\s+(?:yil|vaqt|kunda))\b", q_low))
                    or (
                        is_workspace_or_webapp_session
                        and bool(re.search(r"\b(?:mualliflik|copyright|footer|yil\w*|year|sana\w*|date)\b", q_low))
                    )
                )
            )
            if should_attach_time_prefix(query_for_model):
                time_prefix_block = f"{format_tashkent_time_prefix()}\n"
            elif _wants_year_hint:
                time_prefix_block = f"{format_tashkent_year_hint()}\n"
            else:
                time_prefix_block = ""
            raw_messages.append(
                {
                    "role": "user",
                    "content": f"{time_prefix_block}{query_for_model}{layer2_prefix}{dynamic_grounding_suffix}",
                }
            )

        continue_prefix_full = (
            (last_assistant_turn if len(last_assistant_turn) <= 2400 else last_assistant_turn[-2400:])
            if (req.continue_last and last_assistant_turn)
            else ""
        )
        budget_info = enforce_4096_context_budget(
            raw_messages,
            count_tokens_fn=runtime.count_prompt_tokens,
            ctx_size=MODEL_CTX_SIZE,
            min_gen_reserve_tokens=MIN_GENERATION_RESERVE_TOKENS,
            max_active_history=MAX_ACTIVE_HISTORY_MESSAGES,
            assistant_prefix=continue_prefix_full,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat,
        )
        messages: List[Dict[str, str]] = budget_info["messages"]
        estimated_prompt_tokens = int(budget_info["prompt_tokens"])
        available_ctx_tokens = int(budget_info["available_generation_tokens"])

        from system_monitor import get_lightweight_governor_hint
        try:
            gov_hint = get_lightweight_governor_hint(ctx_size=MODEL_CTX_SIZE)
            gov_max_tokens = (
                int(gov_hint["max_tokens_allowed"])
                if gov_hint.get("governor_mode") == "eco_guard" and gov_hint.get("max_tokens_allowed")
                else None
            )
        except Exception:
            gov_max_tokens = None

        max_tokens_budget, adaptive_think_budget = compute_adaptive_token_budget(
            query_for_model,
            nlp,
            chat_profile,
            available_ctx_tokens=available_ctx_tokens,
            is_webapp_req=is_webapp_req,
            has_workspace=effective_workspace_active,
            is_impl_task=is_impl_task,
            has_test_harness=bool(extracted_test_harness),
            effective_thinking=effective_thinking,
            is_continue_last=(req.continue_last or is_davom_et_msg),
            is_math_logic=is_math_logic_query,
            is_staged_req=is_staged_req,
            is_underspecified_clarify=is_underspecified_clarify,
            governor_max_tokens=gov_max_tokens,
            chat_run_mode=chat_run_mode,
            knowledge_lane=knowledge_lane,
        )
        soft_stop_info = compute_soft_stop_4096_limit(
            estimated_prompt_tokens,
            max_tokens_budget,
            is_code_or_workspace=bool(
                is_project_code_task or is_webapp_req or effective_workspace_active or chat_profile == "coding_or_project"
            ),
            is_deep_or_long=bool(chat_profile == "advisor_arch" or is_impl_task or is_davom_et_msg),
            ctx_size=MODEL_CTX_SIZE,
        )
        if soft_stop_info["soft_stop_active"] and chat_run_mode != "think":
            max_tokens_budget = min(
                int(soft_stop_info["effective_max_tokens"]),
                max(128, MODEL_CTX_SIZE - estimated_prompt_tokens - UNCLOSED_CODE_GRACE_TOKENS - 32),
            )
            if chat_run_mode is not None:
                max_tokens_budget = min(max_tokens_budget, CHAT_RUN_MODE_MAX_TOKENS[chat_run_mode])
            if messages and messages[-1].get("role") == "user":
                last_u_content = str(messages[-1].get("content") or "")
                if SOFT_STOP_REMINDER_NOTE not in last_u_content:
                    messages[-1] = {
                        "role": "user",
                        "content": f"{last_u_content}\n\n{SOFT_STOP_REMINDER_NOTE}",
                    }
                    estimated_prompt_tokens += 36
        default_budget = max_tokens_budget

        # Agar model diskdan xotiraga endi yuklanayotgan bo'lsa, HTTP ulanishni uzmasdan kutamiz
        wait_loops = 0
        while runtime.llm is None and wait_loops < 60:
            if runtime.status == "error" or runtime.is_downloading or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                break
            time.sleep(0.5)
            wait_loops += 1
            if wait_loops % 3 == 0:
                yield ": keepalive\n\n"

        llm = runtime.llm
        if llm is None:
            if runtime.status == "error":
                msg = f"Modelni yuklashda xatolik: {runtime.error_msg or 'xato'}"
                reason = "error"
                yield _make_status_stage("error", detail="Model xatosi", error_message=msg)
            elif runtime.is_downloading:
                pct = f" ({runtime.download_percent:.0f}%)" if runtime.download_percent is not None else ""
                msg = f"⏳ Qwen3.5-2B modeli yuklab olinmoqda{pct}. Birozdan so'ng qayta yozing..."
                reason = "loading"
            else:
                msg = "⏳ Qwen3.5-2B modeli xotiraga yuklanmoqda, iltimos bir necha soniyadan so'ng qayta urinib ko'ring."
                reason = "loading"
            yield f"data: {json.dumps({'type': 'token', 'text': msg})}\n\n"
            yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'done'}))}\n\n"
            if reason != "error":
                yield _make_status_stage("done", detail="Tayyor")
            yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': reason})}\n\n"
            return

        if should_save_user_msg and not user_persisted_early:
            try:
                _uid_late = create_chat_message_returning_id(session_id, "user", query)
                if _uid_late > 0:
                    user_msg_ids[session_id] = _uid_late
                user_persisted_early = True
                persisted_user_sessions.add(session_id)
            except Exception:
                user_persisted_early = False

        accumulated_text: List[str] = []
        raw_accumulated_text: List[str] = []
        raw_debug_output: List[str] = []
        debug_final_prompts: List[Dict[str, str]] = []
        debug_sampling_info: Dict[str, Any] = {}
        total_completion_tokens = 0
        last_max_new_tokens = int(max_tokens_budget or 0)
        final_finish_reason = "stop"
        self_check_report: Optional[Dict[str, Any]] = None
        mutable_active_proj = active_proj
        actual_mutated_paths: List[str] = []

        _persister = StreamReplyPersister(
            session_id=session_id,
            query=query,
            should_save_user_msg=should_save_user_msg,
            is_ephemeral_session=is_ephemeral_session,
            continue_last=bool(req.continue_last),
            persisted_user_sessions=persisted_user_sessions,
            user_msg_ids=user_msg_ids,
            sanitize_internal_fn=sanitize_internal_system_mentions,
            strip_tool_calls_fn=strip_tool_call_tags,
            merge_continuation_fn=merge_continuation_text,
            format_error_fn=format_concise_error_message,
            get_chat_history_fn=get_chat_history,
            create_msg_returning_id_fn=create_chat_message_returning_id,
            update_msg_by_id_fn=update_chat_message_by_id,
            update_last_assistant_fn=update_last_assistant_message,
            delete_msg_by_id_fn=delete_chat_message_by_id,
            get_last_assistant_record_fn=get_last_assistant_message_record,
            sync_session_memory_fn=sync_session_chat_and_memory,
            update_session_memory_structured_fn=update_and_get_session_memory_structured,
            initial_active_proj=mutable_active_proj,
        )

        def _session_already_has_recent_user_msg(sid: str, user_text: str) -> bool:
            return _persister.session_already_has_recent_user_msg(sid, user_text)

        def _flush_assistant_draft(force: bool = False) -> None:
            _persister.flush_draft(
                accumulated_text,
                mutable_active_proj=mutable_active_proj,
                force=force,
            )

        def _clear_assistant_drafts() -> None:
            _persister.clear_drafts()

        def _persist_accumulated_reply(force_update: bool = False) -> None:
            _persister.persist_reply(
                accumulated_text,
                was_cancelled=(
                    final_finish_reason == "cancelled"
                    or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                ),
                mutable_active_proj=mutable_active_proj,
                force_update=force_update,
            )

        acquired = False
        try:
            # Lock band bo'lsa eski so'rovni darhol preempt_other_sessions bilan bekor qilib,
            # C++ abort callback yordamida maksimal 3 soniya (30 * 0.1s) ichida lock'ni olamiz.
            if runtime.inference_lock.acquire(blocking=False):
                acquired = True
            else:
                my_stop_epoch = runtime.preempt_other_sessions(session_id, my_session_req_id)
                for wait_i in range(30):
                    if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                        final_finish_reason = "cancelled"
                        yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': 'cancelled'})}\n\n"
                        return
                    if runtime.inference_lock.acquire(timeout=0.1):
                        acquired = True
                        break
                    if wait_i % 5 == 4:
                        my_stop_epoch = runtime.preempt_other_sessions(session_id, my_session_req_id)
                        yield ": keepalive\n\n"

            if acquired:
                runtime.set_lock_holder(session_id, my_session_req_id, my_stop_epoch)
                # 5.1-PATCH: Boshqa chat_id ga o'tilgan bo'lsa, llama.cpp KV-Cache slotining
                # System Prompt dan keyingi qismini darhol tozalaymiz (last_slot_chat_id himoyasi)
                runtime.ensure_chat_slot_isolation(
                    session_id,
                    system_prompt_text=effective_sys_prompt,
                    lock_already_held=True,
                )
                # Agar KV-kesh tozalash (masalan, system prompt o'zgarishi yoki C++ abort) navbatda turgan bo'lsa,
                # generatsiyadan OLDIN darhol tozalaymiz!
                if runtime.pending_kv_reset and runtime.llm is not None:
                    try:
                        if hasattr(runtime.llm, "reset"):
                            runtime.llm.reset()
                        runtime.cache_dirty = False
                        runtime.pending_kv_reset = False
                    except Exception:
                        pass

            if not acquired:
                final_finish_reason = "busy"
                busy_msg = "Tizim band, iltimos bir necha soniyadan so'ng qayta urinib ko'ring."
                yield _make_status_stage("error", detail="Tizim band", error_message=busy_msg)
                busy_payload = json.dumps({'type': 'token', 'text': busy_msg})
                yield f"data: {busy_payload}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': 'busy'})}\n\n"
                return

            if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                final_finish_reason = "cancelled"
                yield f"data: {json.dumps({'type': 'done', 'time_ms': 0, 'finish_reason': 'cancelled'})}\n\n"
                return

            # 7-BOSQICH: Prompt Lookup Decoding (`draft_model`) FAQAT faol loyiha faylini tahrirlashda
            # (`route_decision.mode == "workspace_edit"` va mavjud bo'sh bo'lmagan loyiha fayli bo'lganda) yoqiladi;
            # oddiy matnli suhbat, RAG, `workspace_read` va bo'sh loyihada O'CHIQ bo'ladi (repetition loop oldini oladi).
            ws_files_for_lookup = (active_proj.get("files") if active_proj else None) or req.workspace_files or {}
            has_existing_code_for_lookup = bool(
                route_decision.mode == "workspace_edit"
                and (active_proj is not None or has_live_workspace)
                and effective_workspace_active
                and any(isinstance(v, str) and v.strip() for v in ws_files_for_lookup.values())
            )
            runtime.set_speculative_decoding(has_existing_code_for_lookup)

            stop_sequences = [
                "<|im_end|>",
                "<|endoftext|>",
                "<|im_start|>",
                "\nInstruction Note",
                "\n[Instruction",
            ]
            cancel_criteria = StoppingCriteriaList(
                [lambda _ids, _logits: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)]
            )

            # Qwen3.5-4B (Q5_K_M) aniq o'zbek tili sampling parametrlari:
            # Standart: temperature=0.30 (Sozlamalardan 0.1–1.0 oralig'ida o'zgartiriladi;
            # faktik/web-qidiruv savolida default temperature <= 0.24 bilan cheklanadi),
            # top_p=0.90, min_p=0.05, last_n_tokens_size=96.
            # Fast/Standard matnda o'zbek qo'shimchalari va atoqli otlarni buzmaydigan
            # yumshoq anti-takrorlanish (repeat_penalty=1.10, presence=0.08, frequency=0.04) qo'llanadi;
            # kod/workspace rejimida esa repeat_penalty=1.12 saqlanadi.
            effective_temperature = (
                _normalize_temperature(req.temperature)
                if req.temperature is not None
                else active_temperature
            )
            is_coding_sampling = bool(
                effective_workspace_active
                or is_webapp_req
                or is_pure_coding_puzzle
                or chat_profile == "coding_or_project"
            )
            has_factual_grounding = bool(web_context_block or context_grounding_parts)
            is_web_grounded_prose = bool(
                web_context_block
                and not is_coding_sampling
                and not turn_signals.is_creative_or_editing
            )
            if req.temperature is None and is_coding_sampling:
                # Kichik 2B modelda kod/vosita aniqligi uchun past temperature (<= 0.15)
                gen_temp = min(effective_temperature, 0.15)
            elif (
                req.temperature is None
                and has_factual_grounding
                and not is_coding_sampling
                and not turn_signals.is_creative_or_editing
            ):
                gen_temp = min(effective_temperature, 0.18 if web_context_block else 0.22)
            else:
                gen_temp = effective_temperature
            gen_top_p = 0.85 if is_web_grounded_prose else GEN_DEFAULT_TOP_P
            gen_top_k = 20 if is_web_grounded_prose else 24
            gen_min_p = GEN_FAST_MIN_P if chat_run_mode == "fast" else GEN_DEFAULT_MIN_P
            if is_coding_sampling:
                gen_repeat = GEN_CODE_REPEAT_PENALTY
                gen_presence = 0.0
                gen_frequency = 0.0
            elif chat_run_mode in ("fast", "standard") or not effective_thinking:
                gen_repeat = GEN_PROSE_REPEAT_PENALTY
                gen_presence = GEN_PROSE_PRESENCE_PENALTY
                gen_frequency = GEN_PROSE_FREQUENCY_PENALTY
            else:
                gen_repeat = GEN_REPEAT_PENALTY
                gen_presence = GEN_PROSE_PRESENCE_PENALTY
                gen_frequency = GEN_PROSE_FREQUENCY_PENALTY

            def _make_raw_chatml(msgs: List[Dict[str, str]], assistant_pref: str) -> str:
                parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
                parts.append(f"<|im_start|>assistant\n{assistant_pref}")
                return "".join(parts)

            t_first_tok = None
            assistant_prefix = continue_prefix_full

            # Agar "Davom ettirish" oldingi yopilmagan <think> ichidan boshlansa, avval </think> ni yopib javob/kodga o'tamiz
            if req.continue_last and assistant_prefix:
                low_pref = assistant_prefix.lower()
                if "<think>" in low_pref and "</think>" not in low_pref:
                    close_bridge = "\n</think>\n\n"
                    assistant_prefix += close_bridge
                    accumulated_text.append(close_bridge)
                    yield f"data: {json.dumps({'type': 'token', 'text': close_bridge})}\n\n"

            def _run_stream_phase(
                phase_prompt: str,
                phase_max_tokens: int,
                phase_temp: float,
                phase_repeat: float,
                phase_stops: List[str],
                *,
                strip_think_tags: bool,
                in_think_phase: bool = False,
            ):
                nonlocal t_first_tok, final_finish_reason, total_completion_tokens, last_max_new_tokens
                last_max_new_tokens = int(phase_max_tokens or 0)
                _phase_label = "think" if in_think_phase else "answer"
                if phase_prompt:
                    debug_final_prompts.append({
                        "phase": _phase_label,
                        "prompt": phase_prompt[:24000],
                    })
                    if len(debug_final_prompts) > 4:
                        del debug_final_prompts[:-4]
                if not in_think_phase:
                    raw_debug_output.append("\n[--- ANSWER ---]\n")
                elif raw_debug_output:
                    raw_debug_output.append("\n[--- THINK ---]\n")
                else:
                    raw_debug_output.append("[--- THINK ---]\n")
                debug_sampling_info.update({
                    "mode": str(chat_run_mode or ui_run_mode or "standard"),
                    "temperature": float(phase_temp),
                    "top_p": float(gen_top_p),
                    "min_p": float(gen_min_p),
                    "top_k": int(gen_top_k),
                    "repeat_penalty": float(phase_repeat),
                    "repeat_last_n": int(GEN_REPEAT_LAST_N),
                    "max_tokens": int(phase_max_tokens),
                    "stop": list(phase_stops or []),
                    "thinking_enabled": bool(in_think_phase or effective_thinking),
                })
                _sp_state = StreamPhaseState(
                    first_token_ts=t_first_tok,
                    finish_reason=final_finish_reason,
                )
                yield from run_stream_phase_loop(
                    state=_sp_state,
                    phase_prompt=phase_prompt,
                    phase_max_tokens=phase_max_tokens,
                    phase_temp=phase_temp,
                    phase_repeat=phase_repeat,
                    phase_stops=phase_stops,
                    strip_think_tags=strip_think_tags,
                    in_think_phase=in_think_phase,
                    llm=llm,
                    runtime=runtime,
                    session_id=session_id,
                    my_session_req_id=my_session_req_id,
                    my_stop_epoch=my_stop_epoch,
                    t_start=t_start,
                    accumulated_text=accumulated_text,
                    raw_accumulated_text=raw_accumulated_text,
                    raw_debug_chunks=raw_debug_output,
                    chat_run_mode=chat_run_mode,
                    chat_run_mode_max_think_tokens=CHAT_RUN_MODE_MAX_THINK_TOKENS,
                    max_think_tokens=MAX_THINK_TOKENS,
                    gen_top_p=gen_top_p,
                    gen_min_p=gen_min_p,
                    gen_top_k=gen_top_k,
                    repeat_last_n=GEN_REPEAT_LAST_N,
                    gen_presence=gen_presence,
                    gen_frequency=gen_frequency,
                    cancel_criteria=cancel_criteria,
                    keepalive_poll_sec=float(globals().get("AGENT_SSE_KEEPALIVE_SEC", 4.0)),
                    requested_code_target=requested_code_target,
                    has_active_proj=(active_proj is not None),
                    has_live_workspace=has_live_workspace,
                    is_webapp_req=is_webapp_req,
                    is_workspace_continue=is_workspace_continue,
                    route_mode=route_decision.mode,
                    continue_last=bool(req.continue_last),
                    is_davom_et_msg=is_davom_et_msg,
                    ui_run_mode=ui_run_mode,
                    tag_filter_cls=_LiveStreamTagFilter,
                    workspace_tracker_cls=_LiveWorkspaceStreamTracker,
                    eval_cancelled_exc=_LlamaEvalCancelled,
                    create_completion_safe_fn=_create_completion_safe,
                    sanitize_uzbek_stream_token_fn=sanitize_uzbek_stream_token,
                    has_repetition_loop_window_fn=has_repetition_loop_window,
                    is_llama_decode_error_fn=_is_llama_decode_error,
                    recover_llm_kv_fn=_recover_llm_kv_after_decode_error,
                    enrich_sse_fn=_enrich_sse_event_with_ui_status,
                    make_status_stage_fn=_make_status_stage,
                    flush_assistant_draft_fn=_flush_assistant_draft,
                )
                t_first_tok = _sp_state.first_token_ts
                final_finish_reason = _sp_state.finish_reason
                total_completion_tokens += int(_sp_state.completion_tokens or 0)

            mutable_active_proj = active_proj
            # PHASE 3: Xavfsiz READ-ONLY Tool Execution Loop + Server-Enforced Permission System.
            # Backend majburiy qadam chegaralari: fast=0, standard=3, think=4.
            # Virtual workspace (`workspace_read`) va foydalanuvchi ruxsatiga bog'langan Host Repo (`host_repo`)
            # qat'iy ajratiladi; hech qanday fayl yozish/o'chirish/ijro avtomatik bajarilmaydi.
            phase3_mode_for_cap = chat_run_mode or ("think" if effective_thinking else "standard")
            phase3_step_cap = resolve_react_max_steps_for_mode(phase3_mode_for_cap)
            ran_phase3_tool_loop = False
            phase3_target_scope = resolve_phase3_target_scope(
                phase3_step_cap=phase3_step_cap,
                continue_last=bool(req.continue_last),
                is_davom_et_msg=bool(is_davom_et_msg),
                is_tiny_greeting=bool(is_tiny_greeting),
                is_underspecified_clarify=bool(is_underspecified_clarify),
                is_host_repo_req_early=bool(is_host_repo_req_early),
                effective_workspace_active=bool(effective_workspace_active),
                route_mode=route_decision.mode,
                has_nonempty_workspace_files=bool(has_nonempty_workspace_files),
                has_active_project=active_proj is not None,
                has_preview_errors=bool(preview_err_list),
                is_ephemeral_session=bool(is_ephemeral_session),
                is_webapp_req=bool(is_webapp_req),
                has_older_evicted_history=bool(has_older_evicted_history),
                is_memory_recall_query=bool(is_memory_recall_query),
                is_ordinal_memory_recall=bool(is_ordinal_memory_recall),
                scope_host_repo=TOOL_SCOPE_HOST_REPO,
                scope_virtual=TOOL_SCOPE_VIRTUAL,
                scope_chat_memory=TOOL_SCOPE_CHAT_MEMORY,
            )
            if phase3_target_scope is not None:
                _p3_state = Phase3LoopResult(
                    finish_reason=final_finish_reason,
                    first_token_ts=t_first_tok,
                )
                yield from run_phase3_readonly_tool_loop(
                    state=_p3_state,
                    target_scope=phase3_target_scope,
                    phase3_mode_for_cap=phase3_mode_for_cap,
                    phase3_step_cap=phase3_step_cap,
                    messages=messages,
                    accumulated_text=accumulated_text,
                    raw_accumulated_text=raw_accumulated_text,
                    session_id=session_id,
                    active_project_id=active_project_id,
                    my_session_req_id=my_session_req_id,
                    my_stop_epoch=my_stop_epoch,
                    t_start=t_start,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    available_ctx_tokens=available_ctx_tokens,
                    budget_info=budget_info,
                    query_for_model=query_for_model,
                    is_project_linked_chat=is_project_linked_chat,
                    ctx_size=MODEL_CTX_SIZE,
                    min_gen_reserve_tokens=MIN_GENERATION_RESERVE_TOKENS,
                    max_active_history=MAX_ACTIVE_HISTORY_MESSAGES,
                    max_tokens_budget=max_tokens_budget,
                    model_name=MODEL_NAME,
                    llm=llm,
                    runtime=runtime,
                    gen_temp=gen_temp,
                    gen_top_p=gen_top_p,
                    gen_min_p=gen_min_p,
                    gen_top_k=gen_top_k,
                    gen_repeat=gen_repeat,
                    repeat_last_n=GEN_REPEAT_LAST_N,
                    gen_presence=gen_presence,
                    gen_frequency=gen_frequency,
                    stop_sequences=stop_sequences,
                    cancel_criteria=cancel_criteria,
                    qwen3_no_think_prefix=QWEN3_NO_THINK_PREFIX,
                    preflight_live_ws_map=preflight_live_ws_map,
                    active_proj=active_proj,
                    req_workspace_files=req.workspace_files,
                    preview_err_list=preview_err_list,
                    permission_manager=permission_manager,
                    scope_host_repo=TOOL_SCOPE_HOST_REPO,
                    scope_virtual=TOOL_SCOPE_VIRTUAL,
                    scope_chat_memory=TOOL_SCOPE_CHAT_MEMORY,
                    host_repo_toolset_cls=HostRepoReadOnlyToolset,
                    chat_history_toolset_cls=ChatHistoryReadOnlyToolset,
                    agent_toolset_cls=AgentToolset,
                    workspace_sandbox_cls=WorkspaceSandbox,
                    eval_cancelled_exc=_LlamaEvalCancelled,
                    search_authorized_chat_history_fn=search_authorized_chat_history,
                    create_completion_safe_fn=_create_completion_safe,
                    sanitize_uzbek_stream_token_fn=sanitize_uzbek_stream_token,
                    enforce_budget_fn=enforce_4096_context_budget,
                    make_raw_chatml_fn=_make_raw_chatml,
                    run_react_agent_loop_fn=run_react_agent_loop,
                    enrich_sse_fn=_enrich_sse_event_with_ui_status,
                    trace_ms_fn=_trace_ms,
                    trace_sse_fn=_trace_sse,
                    open_trace_stage_fn=_open_trace_stage,
                    close_trace_stage_fn=_close_trace_stage,
                    make_status_stage_fn=_make_status_stage,
                    flush_assistant_draft_fn=_flush_assistant_draft,
                )
                ran_phase3_tool_loop = _p3_state.ran_loop
                final_finish_reason = _p3_state.finish_reason
                if _p3_state.mutated_paths is not None:
                    actual_mutated_paths = _p3_state.mutated_paths
                if _p3_state.first_token_ts is not None:
                    t_first_tok = _p3_state.first_token_ts

            # YAGONA SINGLE-PASS OQIM (4B lokal model uchun):
            # Barcha kod yaratish, mavjud fayllarni tahrirlash va "davom et" / `continue_last` oqimlari
            # ko'p qadamli ReAct siklisiz BITTA LLM chaqiruvida (`<file>` / `<tool>` + fence fallback) bajariladi.
            if not ran_phase3_tool_loop:
                t_llm_single_start = time.perf_counter()
                yield _trace_sse(
                    "agent_llm_started",
                    phase=("think" if effective_thinking else "answer"),
                    model=MODEL_NAME,
                    prompt_tokens=estimated_prompt_tokens,
                    available_generation_tokens=available_ctx_tokens,
                    budget_total=MODEL_CTX_SIZE,
                    budget_used=estimated_prompt_tokens,
                    compacted=bool(budget_info.get("compacted")),
                    dropped_sections=list(budget_info.get("dropped_sections") or []),
                    section_tokens=dict(budget_info.get("section_tokens") or {}),
                    thinking_enabled=bool(effective_thinking),
                    mode=str(chat_run_mode or ui_run_mode or "standard"),
                )
                if effective_thinking:
                    # Qwen3.5-4B tabiiy Think rejimi (~500 token fikrlash byudjeti + repeat_penalty=1.12):
                    # 1-bosqich: modelning o'z RL fikrlash bloki (<think>...</think>), ~500 tokendan oshsa yumshoq yakunlanadi.
                    # 2-bosqich: </think>\n\n yopilgan holda yakuniy aniq javob/kodni KV-keshdan davom ettirib yozadi.
                    yield _open_trace_stage(
                        "thinking",
                        label="Fikrlanmoqda",
                        trigger_source="llm_think",
                    )
                    yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'thinking'}))}\n\n"
                    yield _make_status_stage("generating", detail="Fikrlanmoqda...")
                    open_think_tag = "<think>\n"
                    accumulated_text.append(open_think_tag)
                    yield f"data: {json.dumps({'type': 'token', 'text': open_think_tag})}\n\n"

                    mode_think_ceiling_p1 = (
                        CHAT_RUN_MODE_MAX_THINK_TOKENS[chat_run_mode]
                        if chat_run_mode is not None
                        else MAX_THINK_TOKENS
                    )
                    think_budget = min(mode_think_ceiling_p1, adaptive_think_budget or mode_think_ceiling_p1)
                    if (
                        (model_web_search_tool_enabled or model_rag_search_tool_enabled)
                        and chat_run_mode != "think"
                        and not is_math_logic_query
                        and not web_context_block
                        and not combined_sources
                    ):
                        # Qidiruv manbalari hali yo'q bo'lsa, model uzoq taxmin qilmay tezroq `<tool_call>` chiqarishi uchun
                        think_budget = min(think_budget, 200)
                    phase1_prompt = _make_raw_chatml(messages, open_think_tag)
                    phase1_stops = ["</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>"]
                    yield from _run_stream_phase(
                        phase1_prompt,
                        think_budget,
                        gen_temp,
                        GEN_REPEAT_PENALTY,
                        phase1_stops,
                        strip_think_tags=False,
                        in_think_phase=True,
                    )
                    yield _close_trace_stage("thinking")

                    if final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                        accumulated_text.append("\n</think>\n")
                    else:
                        close_think_tag = "\n</think>\n\n"
                        accumulated_text.append(close_think_tag)
                        phase2_prefix = "".join(accumulated_text)
                        yield f"data: {json.dumps({'type': 'token', 'text': close_think_tag})}\n\n"
                        yield _open_trace_stage(
                            "generating",
                            label="Javob yozilmoqda",
                            trigger_source="llm_answer",
                        )
                        yield _make_status_stage("generating", detail="Javob yozilmoqda...")

                        think_used_tokens = runtime.count_prompt_tokens(phase2_prefix) + 24
                        phase2_ctx_left = max(1, available_ctx_tokens - think_used_tokens)
                        if soft_stop_info["soft_stop_active"]:
                            target_answer_budget = min(default_budget, phase2_ctx_left)
                        else:
                            target_answer_budget = max(default_budget, 1600) if phase2_ctx_left >= 1600 else min(default_budget, phase2_ctx_left)
                        phase2_budget = min(target_answer_budget, phase2_ctx_left)
                        final_finish_reason = "stop"
                        phase2_prompt = _make_raw_chatml(messages, phase2_prefix)
                        base_assistant_prefix_for_grace = ""
                        phase2_start_idx = len(accumulated_text)
                        yield from _run_stream_phase(
                            phase2_prompt,
                            phase2_budget,
                            gen_temp,
                            gen_repeat,
                            stop_sequences,
                            strip_think_tags=True,
                            in_think_phase=False,
                        )
                        # Agar 4B model majburiy </think> dan keyin bo'sh javob qaytarsa,
                        # fikrlash matnini javob sifatida chiqarmasdan toza No-Think 2-urinishda aniq javob yozdiramiz.
                        phase2_visible = "".join(accumulated_text[phase2_start_idx:]).strip()
                        if (
                            not phase2_visible
                            and final_finish_reason != "cancelled"
                            and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                        ):
                            fallback_p2_prompt = _make_raw_chatml(messages, QWEN3_NO_THINK_PREFIX)
                            fallback_p2_budget = min(default_budget, max(256, available_ctx_tokens - 64))
                            base_assistant_prefix_for_grace = QWEN3_NO_THINK_PREFIX
                            yield from _run_stream_phase(
                                fallback_p2_prompt,
                                fallback_p2_budget,
                                gen_temp,
                                gen_repeat,
                                stop_sequences,
                                strip_think_tags=True,
                                in_think_phase=False,
                            )
                        yield _close_trace_stage("generating")
                else:
                    # Qwen3.5-4B tabiiy No-Think rejimi: rasmiy bo'sh <think>\n\n</think>\n\n prefiksi bilan to'g'ridan-to'g'ri javobga o'tadi
                    if req.continue_last and assistant_prefix:
                        effective_prefix = (
                            assistant_prefix
                            if "<think>" in assistant_prefix.lower()
                            else (QWEN3_NO_THINK_PREFIX + assistant_prefix)
                        )
                    else:
                        effective_prefix = QWEN3_NO_THINK_PREFIX
                    base_assistant_prefix_for_grace = effective_prefix
                    phase_prompt = _make_raw_chatml(messages, effective_prefix)
                    yield _open_trace_stage(
                        "generating",
                        label="Javob yozilmoqda",
                        trigger_source="llm_answer",
                    )
                    yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'thinking'}))}\n\n"
                    yield _make_status_stage("generating", detail="Javob yozilmoqda...")
                    yield from _run_stream_phase(
                        phase_prompt,
                        max_tokens_budget,
                        gen_temp,
                        gen_repeat,
                        stop_sequences,
                        strip_think_tags=True,
                        in_think_phase=False,
                    )
                    yield _close_trace_stage("generating")
                _ttft_val = max(0, int((t_first_tok - t_start) * 1000)) if t_first_tok else None
                _joined_debug_raw = "".join(raw_debug_output)[:24000]
                _joined_debug_prompt = (
                    "\n\n".join(
                        f"=== PHASE: {p['phase'].upper()} ===\n{p['prompt']}"
                        for p in debug_final_prompts
                    )[:24000]
                    if debug_final_prompts
                    else ""
                )
                if final_finish_reason in ("length", "soft_limit"):
                    print(
                        f"[Truncate] session={session_id} mode={chat_run_mode or ui_run_mode} "
                        f"finish_reason={final_finish_reason} prompt_tokens={estimated_prompt_tokens} "
                        f"completion_tokens={total_completion_tokens} max_new_tokens={last_max_new_tokens} "
                        f"ctx={MODEL_CTX_SIZE}",
                        flush=True,
                    )
                yield _trace_sse(
                    "agent_llm_completed",
                    phase=("think" if effective_thinking else "answer"),
                    duration_ms=max(0, int((time.perf_counter() - t_llm_single_start) * 1000)),
                    first_token_ms=_ttft_val,
                    ttft_ms=_ttft_val,
                    finish_reason=final_finish_reason,
                    prompt_tokens=estimated_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    max_new_tokens=last_max_new_tokens,
                    context_size=MODEL_CTX_SIZE,
                    output_chars=sum(len(x) for x in accumulated_text),
                    final_prompt=_joined_debug_prompt or None,
                    raw_output=_joined_debug_raw or None,
                    sampling=dict(debug_sampling_info) if debug_sampling_info else None,
                )

            # 5.2-BOSQICH (Gibrid Model-Driven Web + Offline RAG Search Tool — `model_web_loop.py`)
            if (
                not ran_phase3_tool_loop
                and (model_web_search_tool_enabled or model_rag_search_tool_enabled)
                and not req.continue_last
                and final_finish_reason != "cancelled"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                def _model_rag_search_fn(rag_q: str) -> Dict[str, Any]:
                    rag_dom, rag_cats = classify_rag_domain(rag_q)
                    rag_top = MAX_TECH_RAG_DOCS if rag_dom == "tech" else MAX_RAG_DOCS
                    rag_chars = MAX_TECH_RAG_CHARS if rag_dom == "tech" else MAX_FACTUAL_RAG_CHARS
                    raw_hits = retrieve_hybrid_knowledge(
                        rag_q,
                        use_rag_flag=True,
                        nlp=nlp,
                        top_k=rag_top,
                        rag_target=rag_dom,
                        tech_categories=rag_cats,
                    )
                    if not raw_hits:
                        return {"hits": [], "context_block": ""}
                    kept, packed = filter_and_pack_rag_results(
                        raw_hits,
                        query=rag_q,
                        max_docs=rag_top,
                        max_chars=rag_chars,
                    )
                    hits_meta = [
                        {
                            "title": h["title"],
                            "category": h["category"],
                            "source_ref": h.get("source_ref", "Tasdiqlangan Oflayn Baza"),
                            "domain": h.get("domain", "curated"),
                            "confidence": h.get("confidence", 85),
                            "source": h.get("source", "hybrid"),
                            "content": h.get("content", ""),
                        }
                        for h in kept
                    ]
                    return {"hits": hits_meta, "context_block": packed}

                _ws_loop_state = ModelWebLoopResult(
                    messages=messages,
                    final_finish_reason=final_finish_reason,
                    source_verification=source_verification,
                    base_assistant_prefix_for_grace=locals().get("base_assistant_prefix_for_grace") or "",
                )
                yield from run_model_web_search_loop(
                    state=_ws_loop_state,
                    accumulated_text=accumulated_text,
                    raw_accumulated_text=raw_accumulated_text,
                    ephemeral_search_hits=ephemeral_search_hits,
                    combined_sources=combined_sources,
                    effective_web_search_query=effective_web_search_query,
                    should_run_live_web=should_run_live_web,
                    query_for_model=query_for_model,
                    effective_sys_prompt=effective_sys_prompt,
                    cleaned_history=cleaned_history,
                    is_project_linked_chat=is_project_linked_chat,
                    session_id=session_id,
                    my_session_req_id=my_session_req_id,
                    my_stop_epoch=my_stop_epoch,
                    runtime=runtime,
                    web_timeout_sec=normalize_web_timeout_sec(
                        active_runtime_settings.get("web_search_timeout_sec", DEFAULT_WEB_TIMEOUT_SEC)
                    ),
                    search_orchestrator=search_orchestrator,
                    knowledge_lane=knowledge_lane,
                    ctx_size=MODEL_CTX_SIZE,
                    min_gen_reserve_tokens=MIN_GENERATION_RESERVE_TOKENS,
                    max_active_history=MAX_ACTIVE_HISTORY_MESSAGES,
                    effective_thinking=effective_thinking,
                    chat_run_mode=chat_run_mode,
                    max_think_tokens=MAX_THINK_TOKENS,
                    gen_temp=gen_temp,
                    gen_repeat_penalty=GEN_REPEAT_PENALTY,
                    gen_repeat=gen_repeat,
                    default_budget=default_budget,
                    stop_sequences=stop_sequences,
                    qwen3_no_think_prefix=QWEN3_NO_THINK_PREFIX,
                    empty_web_context=EMPTY_WEB_SEARCH_WEB_CONTEXT,
                    extract_queries_fn=extract_model_web_search_queries,
                    strip_tool_calls_fn=strip_tool_call_tags,
                    canonicalize_url_fn=_canonicalize_search_url,
                    verify_sources_fn=verify_and_reconcile_grounding_sources,
                    pack_hits_fn=pack_hits_to_token_budget,
                    enforce_budget_fn=enforce_4096_context_budget,
                    enrich_sse_fn=_enrich_sse_event_with_ui_status,
                    trace_sse_fn=_trace_sse,
                    make_status_stage_fn=_make_status_stage,
                    clear_assistant_drafts_fn=_clear_assistant_drafts,
                    make_raw_chatml_fn=_make_raw_chatml,
                    run_stream_phase_fn=_run_stream_phase,
                    extract_tool_calls_fn=extract_model_knowledge_tool_calls,
                    rag_search_fn=_model_rag_search_fn,
                    allow_web_search=model_web_search_tool_enabled,
                    allow_rag_search=model_rag_search_tool_enabled,
                )
                messages = _ws_loop_state.messages
                final_finish_reason = _ws_loop_state.final_finish_reason
                source_verification = _ws_loop_state.source_verification
                base_assistant_prefix_for_grace = _ws_loop_state.base_assistant_prefix_for_grace

            main_finish_reason = final_finish_reason
            hit_soft_limit = bool(
                soft_stop_info.get("soft_stop_active")
                and main_finish_reason == "length"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            )

            combined_for_fence = (
                (last_assistant_turn + "".join(accumulated_text))
                if (req.continue_last and last_assistant_turn)
                else "".join(accumulated_text)
            )

            # 5.3-BOSQICH: Agar token chegarasiga yetganda kod bloki (```) hali yopilmagan bo'lsa,
            # +120 tokenlik yumshoq qo'shimcha (grace buffer) berib blokni tabiiy tugatib toza yopamiz.
            if (
                combined_for_fence.count("```") % 2 == 1
                and main_finish_reason == "length"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                grace_prefix_str = (locals().get("base_assistant_prefix_for_grace") or "") + "".join(accumulated_text)
                grace_prompt = _make_raw_chatml(messages, grace_prefix_str)
                grace_prompt_tokens = runtime.count_prompt_tokens(grace_prompt)
                grace_budget = min(
                    UNCLOSED_CODE_GRACE_TOKENS,
                    max(0, MODEL_CTX_SIZE - grace_prompt_tokens - 16),
                )
                if grace_budget >= 24:
                    grace_stops = ["```", "<|im_end|>", "<|endoftext|>", "<|im_start|>"]
                    yield from _run_stream_phase(
                        grace_prompt,
                        grace_budget,
                        min(gen_temp, 0.35),
                        gen_repeat,
                        grace_stops,
                        strip_think_tags=True,
                        in_think_phase=False,
                    )
                    combined_for_fence = (
                        (last_assistant_turn + "".join(accumulated_text))
                        if (req.continue_last and last_assistant_turn)
                        else "".join(accumulated_text)
                    )

            if (
                combined_for_fence.count("```") % 2 == 1
                and final_finish_reason != "cancelled"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                last_fence_idx = combined_for_fence.rfind("```")
                unclosed_block = combined_for_fence[last_fence_idx:]
                first_nl = unclosed_block.find("\n")
                lang_tag = unclosed_block[3:first_nl].strip().lower() if first_nl != -1 else ""
                code_body = unclosed_block[first_nl + 1:] if first_nl != -1 else ""
                repair_suffix = ""
                if lang_tag.startswith(("js", "javascript")) and code_body.strip():
                    js_check = check_and_repair_js_syntax(code_body)
                    repaired_code = js_check.get("code", code_body)
                    if len(repaired_code) > len(code_body) and repaired_code.startswith(code_body.strip()):
                        extra_chars = repaired_code[len(code_body.strip()):]
                        repair_suffix += extra_chars
                repair_suffix += "\n```"
                accumulated_text.append(repair_suffix)
                yield f"data: {json.dumps({'type': 'token', 'text': repair_suffix})}\n\n"

            _open_file_tags_cnt = len(re.findall(r"<file\s+[^>]+>", combined_for_fence, flags=re.IGNORECASE))
            _close_file_tags_cnt = len(re.findall(r"</file>", combined_for_fence, flags=re.IGNORECASE))
            _has_unclosed_file_tag = _open_file_tags_cnt > _close_file_tags_cnt

            if (
                (hit_soft_limit or _has_unclosed_file_tag or main_finish_reason == "length")
                and final_finish_reason != "cancelled"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                if hit_soft_limit or _has_unclosed_file_tag:
                    final_finish_reason = "soft_limit"
                acc_after_grace = "".join(accumulated_text)
                if not has_continue_offer_text(acc_after_grace):
                    offer_chunk = f"\n\n{SOFT_STOP_CONTINUE_OFFER_TEXT}"
                    accumulated_text.append(offer_chunk)
                    yield f"data: {json.dumps({'type': 'token', 'text': offer_chunk})}\n\n"

            # Mustaqil kod/JSON masalalarida real V8/Python va JSON tekshiruvi + xato topilsa 1 martalik avto-tuzatish.
            # Oddiy chat, tarixiy/ensiklopedik savollar va rasmiy hujjatlarda HECH QACHON qayta generatsiya qilinmaydi!
            raw_acc_preview = "".join(accumulated_text)
            is_explicit_code_or_json_req = bool(
                chat_profile == "coding_or_project"
                or is_impl_task
                or bool(extracted_test_harness)
                or bool(code_trace_note)
                or (
                    "```" in raw_acc_preview
                    and any(
                        k in q_low
                        for k in (
                            "json", "kod yoz", "kodini yoz", "skript", "funksiya",
                            "algoritm", "python", "javascript", "typescript", "sql",
                        )
                    )
                )
            )
            should_run_code_verifier = (
                not ran_phase3_tool_loop
                and final_finish_reason != "cancelled"
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                and not is_project_code_task
                and is_explicit_code_or_json_req
            )
            if should_run_code_verifier:
                yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'verifying'}))}\n\n"
                full_check_text = (
                    (last_assistant_turn + raw_acc_preview)
                    if (req.continue_last and last_assistant_turn)
                    else raw_acc_preview
                )
                self_check_report = verify_assistant_response(
                    user_prompt=query_for_model,
                    assistant_reply=full_check_text,
                    prompt_trace_note=code_trace_note,
                    test_harness=extracted_test_harness,
                )

                # Auto-repair faqat kod/JSON strukturasi/mantiqiy xatoda ishlaydi — ko'pi bilan 2 marta qayta urinadi.
                # `fast` rejimida qo'shimcha generatsiya o'chiq bo'ladi.
                MAX_CODE_REPAIR_ATTEMPTS = 2
                if (
                    self_check_report
                    and not self_check_report.get("passed")
                    and self_check_report.get("primary_error")
                    and self_check_report.get("primary_faulty_code")
                    and is_explicit_code_or_json_req
                    and chat_run_mode != "fast"
                    and not req.continue_last
                    and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                ):
                    best_reply = "".join(accumulated_text)
                    best_report = self_check_report
                    best_score = (
                        1 if best_report.get("passed") else 0,
                        int(best_report.get("passed_cases") or 0),
                        -len(best_report.get("warnings") or []),
                    )
                    repair_attempts_used = 0
                    for _repair_idx in range(1, MAX_CODE_REPAIR_ATTEMPTS + 1):
                        if (
                            best_report.get("passed")
                            or not best_report.get("primary_error")
                            or not best_report.get("primary_faulty_code")
                            or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                        ):
                            break
                        repair_attempts_used = _repair_idx
                        err_feedback = str(best_report.get("primary_error") or "")[:900]
                        faulty_snippet = str(best_report.get("primary_faulty_code") or "")[:4000]

                        repair_instruction = (
                            f"Oldingi kod avtomatik tekshiruvdan O'TMADI (urinish {_repair_idx}/{MAX_CODE_REPAIR_ATTEMPTS}).\n\n"
                            f"ANIQLANGAN XATOLAR:\n{err_feedback}\n\n"
                            "Xatoning asl sababini tuzatib, TO'LIQ va ishlaydigan kodni bitta kod bloki ichida qaytadan yozing.\n"
                            + (
                                "Faqat tuzatilgan kod blokini qaytaring."
                                if wants_code_only
                                else "Avval kod blokini bering, so'ng nima tuzatilganini 1 jumlada ayting."
                            )
                        )
                        raw_repair_messages = [
                            {"role": "system", "content": effective_sys_prompt},
                            *cleaned_history,
                            {"role": "user", "content": query_for_model},
                            {"role": "assistant", "content": f"```\n{faulty_snippet}\n```"},
                            {"role": "user", "content": repair_instruction},
                        ]
                        repair_budget_info = enforce_4096_context_budget(
                            raw_repair_messages,
                            count_tokens_fn=runtime.count_prompt_tokens,
                            ctx_size=MODEL_CTX_SIZE,
                            min_gen_reserve_tokens=MIN_GENERATION_RESERVE_TOKENS,
                            max_active_history=MAX_ACTIVE_HISTORY_MESSAGES,
                            current_query=query_for_model,
                            is_project_linked=is_project_linked_chat,
                        )
                        repair_messages = repair_budget_info["messages"]
                        accumulated_text[:] = []
                        _clear_assistant_drafts()
                        yield f"data: {json.dumps({'type': 'replace_text', 'text': ''})}\n\n"

                        final_finish_reason = "stop"
                        runtime.set_speculative_decoding(False)
                        repair_temp = 0.12 if _repair_idx == 1 else 0.22
                        if effective_thinking and _repair_idx == 1:
                            open_r_think = "<think>\n"
                            accumulated_text.append(open_r_think)
                            yield f"data: {json.dumps({'type': 'token', 'text': open_r_think})}\n\n"
                            r_p1_prompt = _make_raw_chatml(repair_messages, open_r_think)
                            r_p1_est = runtime.count_prompt_tokens(r_p1_prompt) + 32
                            r_p1_room = max(1, (MODEL_CTX_SIZE - r_p1_est - 8) // 3)
                            r_think_budget = min(MAX_THINK_TOKENS, max(min(220, r_p1_room), r_p1_room))
                            yield from _run_stream_phase(
                                r_p1_prompt,
                                r_think_budget,
                                repair_temp,
                                GEN_REPEAT_PENALTY,
                                ["</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                                strip_think_tags=False,
                                in_think_phase=True,
                            )
                            if final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                                accumulated_text.append("\n</think>\n")
                                break
                            close_r_think = "\n</think>\n\n"
                            accumulated_text.append(close_r_think)
                            yield f"data: {json.dumps({'type': 'token', 'text': close_r_think})}\n\n"
                            r_p2_prefix = "".join(accumulated_text)
                            r_p2_prompt = _make_raw_chatml(repair_messages, r_p2_prefix)
                            r_p2_est = runtime.count_prompt_tokens(r_p2_prompt) + 32
                            r_p2_room = max(1, MODEL_CTX_SIZE - r_p2_est - 8)
                            r_p2_budget = min(default_budget, max(min(384, r_p2_room), r_p2_room))
                            final_finish_reason = "stop"
                            yield from _run_stream_phase(
                                r_p2_prompt,
                                r_p2_budget,
                                0.15,
                                gen_repeat,
                                stop_sequences,
                                strip_think_tags=True,
                                in_think_phase=False,
                            )
                        else:
                            repair_prompt = _make_raw_chatml(repair_messages, QWEN3_NO_THINK_PREFIX)
                            repair_est_tok = runtime.count_prompt_tokens(repair_prompt) + 32
                            r_room = max(1, MODEL_CTX_SIZE - repair_est_tok - 8)
                            repair_budget = min(default_budget, max(min(384, r_room), r_room))
                            yield from _run_stream_phase(
                                repair_prompt,
                                repair_budget,
                                repair_temp,
                                gen_repeat,
                                stop_sequences,
                                strip_think_tags=True,
                                in_think_phase=False,
                            )

                        if final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                            break

                        cand_reply = "".join(accumulated_text)
                        if cand_reply.count("```") % 2 == 1:
                            accumulated_text.append("\n```")
                            cand_reply += "\n```"
                            yield f"data: {json.dumps({'type': 'token', 'text': chr(10) + '```'})}\n\n"

                        cand_report = verify_assistant_response(
                            user_prompt=query_for_model,
                            assistant_reply=cand_reply,
                            prompt_trace_note=code_trace_note,
                            test_harness=extracted_test_harness,
                            correction_note=f"Avtomatik tuzatish ({_repair_idx}/{MAX_CODE_REPAIR_ATTEMPTS} urinish)",
                        )
                        if cand_report:
                            cand_score = (
                                1 if cand_report.get("passed") else 0,
                                int(cand_report.get("passed_cases") or 0),
                                -len(cand_report.get("warnings") or []),
                            )
                            if cand_score >= best_score:
                                best_reply = cand_reply
                                best_report = cand_report
                                best_score = cand_score
                            else:
                                accumulated_text[:] = [best_reply]
                                _persister.last_flushed_char_len = 0
                                yield f"data: {json.dumps({'type': 'replace_text', 'text': best_reply})}\n\n"
                        else:
                            accumulated_text[:] = [best_reply]
                            _persister.last_flushed_char_len = 0
                            yield f"data: {json.dumps({'type': 'replace_text', 'text': best_reply})}\n\n"

                    self_check_report = best_report
                    if self_check_report is not None:
                        self_check_report["repair_attempts"] = repair_attempts_used

                # Halol xatolik xabari: agar kod tekshiruvdan o'tmasa, foydalanuvchiga aniq xatoni ko'rsatamiz.
                if self_check_report:
                    _remaining_err = str(self_check_report.get("primary_error") or "").strip()
                    if (
                        not self_check_report.get("passed")
                        and _remaining_err
                        and final_finish_reason != "cancelled"
                        and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                        and not wants_code_only
                    ):
                        _attempts_note = (
                            f" ({int(self_check_report.get('repair_attempts') or 0)} marta qayta urinildi)"
                            if self_check_report.get("repair_attempts")
                            else ""
                        )
                        _honest_note = (
                            f"\n\n> **Diqqat — avtomatik tekshiruvdan o'tmadi{_attempts_note}:**\n"
                            f"> `{_remaining_err[:360]}`"
                        )
                        accumulated_text.append(_honest_note)
                        yield f"data: {json.dumps({'type': 'token', 'text': _honest_note})}\n\n"
                    self_check_report.pop("primary_error", None)
                    self_check_report.pop("primary_faulty_code", None)

            # Standalone kod bajarish so'rovida (live stream yakunlangach) kodni real sandboxda ishga tushirib aniq stdout natijasini ulaymiz
            if is_standalone_exec_only and final_finish_reason != "cancelled" and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                streamed_reply_now = "".join(accumulated_text)
                streamed_clean = re.sub(r"<think>[\s\S]*?</think>", "", streamed_reply_now, flags=re.IGNORECASE).strip()
                runnable_pair = _extract_first_runnable_fenced_code(streamed_clean)
                if runnable_pair:
                    r_lang, r_code = runnable_pair
                    yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'verifying'}))}\n\n"
                    yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'agent_step', 'step': 1, 'tool': 'run_ephemeral_code', 'args_preview': f'{r_lang} (sandbox)', 'status': 'running', 'ok': True, 'output': ''}))}\n\n"
                    yield _trace_sse(
                        "agent_tool_call",
                        call_id="sandbox-1",
                        step=1,
                        tool="run_ephemeral_code",
                        args_preview=f"{r_lang} (sandbox)",
                        scope="sandbox",
                        trigger_source="sandbox_exec",
                    )
                    t_sb_start = time.perf_counter()
                    exec_res = run_code_snippet(r_lang, r_code)
                    ok_exec = bool(exec_res.get("ok"))
                    out_exec = str(
                        exec_res.get("stdout")
                        or exec_res.get("output")
                        or exec_res.get("stderr")
                        or exec_res.get("error")
                        or ""
                    ).strip()
                    yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'agent_step', 'step': 1, 'tool': 'run_ephemeral_code', 'args_preview': f'{r_lang} (sandbox)', 'status': 'done' if ok_exec else 'error', 'ok': ok_exec, 'output': (out_exec or 'OK')[:500]}))}\n\n"
                    yield _trace_sse(
                        "agent_tool_result",
                        call_id="sandbox-1",
                        step=1,
                        tool="run_ephemeral_code",
                        ok=ok_exec,
                        duration_ms=max(0, int((time.perf_counter() - t_sb_start) * 1000)),
                        output_preview=(out_exec or "OK")[:240],
                        error_message=(out_exec[:200] if not ok_exec else None),
                    )
                    if out_exec:
                        exec_label = "Sandbox natijasi" if ok_exec else "Sandbox xatosi"
                        exec_notice = f"{exec_label} ({r_lang}): {out_exec[:600]}"
                        yield f"data: {json.dumps({'type': 'workspace_notice', 'level': 'info' if ok_exec else 'warning', 'message': exec_notice}, ensure_ascii=False)}\n\n"

            if not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                raw_acc_now = "".join(accumulated_text)
                if route_decision.mode != "workspace_edit" and not is_project_code_task:
                    try:
                        audit_res = audit_code_blocks_lightweight(raw_acc_now, user_prompt=query_for_model)
                        audit_note = str(audit_res.get("note_markdown") or "")
                        if audit_note:
                            clean_audit = audit_note.replace("---", "").replace("**", "").strip()
                            yield f"data: {json.dumps({'type': 'workspace_notice', 'level': 'warning', 'message': clean_audit}, ensure_ascii=False)}\n\n"
                    except Exception as audit_exc:
                        print(f"[CodeAudit][NonFatal] {audit_exc}", flush=True)

                sanitized_acc_now = sanitize_internal_system_mentions(raw_acc_now)
                if sanitized_acc_now != raw_acc_now:
                    accumulated_text[:] = [sanitized_acc_now]
                    yield f"data: {json.dumps({'type': 'replace_text', 'text': sanitized_acc_now})}\n\n"

            runtime.touch_activity()
        except GeneratorExit:
            # Mijoz TCP/SSE ulanishni uzdi — aynan shu so'rovni bekor qilib lock'ni zudlik bilan bo'shatamiz
            final_finish_reason = "cancelled"
            if effective_client_req_id:
                runtime.cancel_current(client_request_id=effective_client_req_id)
            else:
                runtime.cancel_session_request(session_id, my_session_req_id)
            raise
        except (BrokenPipeError, ConnectionResetError):
            final_finish_reason = "cancelled"
            if effective_client_req_id:
                runtime.cancel_current(client_request_id=effective_client_req_id)
            else:
                runtime.cancel_session_request(session_id, my_session_req_id)
        except _LlamaEvalCancelled:
            final_finish_reason = "cancelled"
        except Exception as gen_exc:
            if isinstance(gen_exc, OSError) and getattr(gen_exc, "errno", None) in (32, 104):
                final_finish_reason = "cancelled"
                if effective_client_req_id:
                    runtime.cancel_current(client_request_id=effective_client_req_id)
                else:
                    runtime.cancel_session_request(session_id, my_session_req_id)
            else:
                concise_err = format_concise_error_message(gen_exc)
                final_finish_reason = "error"
                open_stages_on_err = list(_trace_emitter.stage_start_ms.keys()) or ["generating"]
                for err_stage_name in open_stages_on_err:
                    yield _fail_trace_stage(err_stage_name, error_message=concise_err)
                yield _trace_sse(
                    "agent_error",
                    stage=open_stages_on_err[-1],
                    error_message=concise_err,
                    recoverable=False,
                )
                yield _make_status_stage("error", detail="Generatsiya xatosi", error_message=concise_err)
                yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'agent_step', 'step': 1, 'tool': 'error', 'args_preview': concise_err, 'status': 'error', 'ok': False, 'output': concise_err, 'error_message': concise_err}))}\n\n"
                yield f"data: {json.dumps({'type': 'error', 'message': concise_err})}\n\n"
        finally:
            if final_finish_reason != "cancelled" and runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                final_finish_reason = "cancelled"
            if acquired:
                runtime.clear_lock_holder()
                if runtime.pending_kv_reset and runtime.llm is not None:
                    try:
                        if hasattr(runtime.llm, "reset"):
                            runtime.llm.reset()
                        runtime.cache_dirty = False
                        runtime.pending_kv_reset = False
                    except Exception:
                        pass
                try:
                    runtime.inference_lock.release()
                except RuntimeError:
                    pass
            _persist_accumulated_reply()

        was_cancelled_final = (
            final_finish_reason == "cancelled"
            or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
        )
        if was_cancelled_final:
            final_finish_reason = "cancelled"

        try:
            if self_check_report and not was_cancelled_final:
                yield f"data: {json.dumps({'type': 'self_verification', 'report': self_check_report})}\n\n"

            ws_post_res: WorkspacePostprocessResult = yield from run_workspace_postprocessing(
                accumulated_text=accumulated_text,
                raw_accumulated_text=raw_accumulated_text,
                last_assistant_turn=last_assistant_turn,
                req_continue_last=bool(req.continue_last),
                req_workspace_files=req.workspace_files,
                req_project_title=req.project_title,
                query_for_model=query_for_model,
                effective_sys_prompt=effective_sys_prompt,
                route_mode=route_decision.mode,
                ran_phase3_tool_loop=ran_phase3_tool_loop,
                was_cancelled_final=was_cancelled_final,
                final_finish_reason=final_finish_reason,
                main_finish_reason=locals().get("main_finish_reason"),
                is_ephemeral_session=is_ephemeral_session,
                mutable_active_proj=mutable_active_proj,
                has_live_workspace=has_live_workspace,
                is_workspace_continue=is_workspace_continue,
                is_davom_et_msg=is_davom_et_msg,
                is_short_snippet_req=is_short_snippet_req,
                is_standalone_js_problem=is_standalone_js_problem,
                is_staged_req=is_staged_req,
                is_webapp_req=is_webapp_req,
                is_project_code_task=is_project_code_task,
                requested_code_target=requested_code_target,
                effective_workspace_active=effective_workspace_active,
                actual_mutated_paths=actual_mutated_paths,
                chat_run_mode=chat_run_mode,
                llm=llm,
                runtime=runtime,
                session_id=session_id,
                my_session_req_id=my_session_req_id,
                my_stop_epoch=my_stop_epoch,
                safe_project_ext_pattern=SAFE_PROJECT_EXT_PATTERN,
                model_ctx_size=MODEL_CTX_SIZE,
                qwen3_no_think_prefix=QWEN3_NO_THINK_PREFIX,
                gen_code_repeat_penalty=GEN_CODE_REPEAT_PENALTY,
                gen_repeat_last_n=GEN_REPEAT_LAST_N,
                llama_eval_cancelled_exc=_LlamaEvalCancelled,
                stopping_criteria_list_cls=StoppingCriteriaList,
                merge_continuation_text_fn=merge_continuation_text,
                enrich_sse_event_fn=_enrich_sse_event_with_ui_status,
                create_manual_snapshot_fn=create_manual_snapshot,
                user_requested_full_rewrite_fn=_user_requested_full_rewrite,
                extract_project_files_fn=_extract_project_files_from_reply,
                extract_plan_fn=_extract_plan_from_reply,
                merge_project_decision_memory_fn=merge_project_decision_memory,
                save_project_fn=save_project,
                derive_auto_project_title_fn=_derive_auto_project_title,
                sync_session_chat_and_memory_fn=sync_session_chat_and_memory,
                enforce_4096_context_budget_fn=enforce_4096_context_budget,
                make_raw_chatml_fn=_make_raw_chatml,
                create_completion_safe_fn=_create_completion_safe,
                claims_unapplied_code_fix_fn=_claims_unapplied_code_fix,
            )
            mutable_active_proj = ws_post_res.mutable_active_proj
            actual_mutated_paths = ws_post_res.actual_mutated_paths
            final_reply = ws_post_res.final_reply
            was_cancelled_final = ws_post_res.was_cancelled_final
            final_finish_reason = ws_post_res.final_finish_reason

            if ws_post_res.needs_reply_repersist:
                try:
                    _persist_accumulated_reply(force_update=True)
                except Exception as persist_re_exc:
                    _persister.last_persist_error = format_concise_error_message(persist_re_exc)

            # Phase 3.1 + 3.2: Project Memory faqat yakuniy haqiqiy `mutated_paths` ma'lum bo'lgach yangilanadi;
            # fayl o'zgarmagan (`mutated_paths=[]`) yoki `simple_chat` burilishlarda soxta yakunlash yozilmaydi.
            if (
                not was_cancelled_final
                and not is_ephemeral_session
                and mutable_active_proj
                and mutable_active_proj.get("id")
                and (effective_workspace_active or bool(actual_mutated_paths) or route_decision.mode in ("workspace_read", "workspace_edit"))
            ):
                try:
                    update_project_memory_from_turn(
                        int(mutable_active_proj["id"]),
                        user_msg=query,
                        assistant_msg=final_reply,
                        project_files=mutable_active_proj.get("files") if isinstance(mutable_active_proj.get("files"), dict) else None,
                        mutated_paths=actual_mutated_paths,
                    )
                except Exception:
                    pass
        except Exception as post_exc:
            import traceback as _tb
            print(f"[Stream][PostProcessError] {post_exc}\n{_tb.format_exc()}", flush=True)
            concise_post_err = format_concise_error_message(post_exc)
            post_err_text = f"\n\n[Error: {concise_post_err}]"
            final_finish_reason = "error"
            yield _make_status_stage("error", detail="Saqlash xatosi", error_message=concise_post_err)
            yield _trace_sse(
                "agent_error",
                stage="post_process",
                error_message=concise_post_err,
                recoverable=True,
            )
            yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'agent_step', 'step': 1, 'tool': 'error', 'args_preview': concise_post_err, 'status': 'error', 'ok': False, 'output': concise_post_err, 'error_message': concise_post_err}))}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'text': post_err_text, 'ui_status': 'Error', 'error_message': concise_post_err})}\n\n"

        if _persister.last_persist_error and final_finish_reason != "error" and not was_cancelled_final:
            final_finish_reason = "error"
            yield _make_status_stage("error", detail="Bazaga saqlash xatosi", error_message=_persister.last_persist_error)
            yield _trace_sse(
                "agent_error",
                stage="persist",
                error_message=_persister.last_persist_error,
                recoverable=True,
            )

        elapsed_ms = int((time.time() - t_start) * 1000)
        effective_final_sid = (
            f"project_{mutable_active_proj['id']}"
            if mutable_active_proj and mutable_active_proj.get("id")
            else session_id
        )
        done_user_db_id, done_assistant_db_id = _persister.resolve_done_db_ids(
            effective_final_sid,
            get_latest_ids_fn=get_latest_message_ids,
        )

        yield f"data: {json.dumps(_enrich_sse_event_with_ui_status({'type': 'phase', 'phase': 'done'}))}\n\n"
        if was_cancelled_final:
            yield _make_status_stage("done", detail="To'xtatildi")
        elif final_finish_reason not in ("error", "busy"):
            yield _make_status_stage("done", detail="Tayyor")
        _final_debug_prompt = (
            "\n\n".join(
                f"=== PHASE: {p['phase'].upper()} ===\n{p['prompt']}"
                for p in debug_final_prompts
            )[:24000]
            if debug_final_prompts
            else None
        )
        _final_debug_raw = "".join(raw_debug_output)[:24000] if raw_debug_output else None
        _debug_destination = (
            "workspace"
            if actual_mutated_paths
            else ("sandbox" if is_standalone_exec_only else "chat")
        )
        _debug_chunks = [
            {
                "title": str(s.get("title") or s.get("path") or "")[:120],
                "source": str(s.get("source") or s.get("domain") or "rag")[:80],
                "score": round(float(s.get("score") or s.get("relevance") or 0.0), 4)
                if s.get("score") is not None or s.get("relevance") is not None
                else None,
                "path": str(s.get("path") or s.get("url") or "")[:180],
                "symbol": str(s.get("symbol") or s.get("heading") or "")[:80],
            }
            for s in (combined_sources or [])[:6]
            if isinstance(s, dict)
        ]
        yield _trace_sse(
            "agent_finished",
            route_mode=route_decision.mode,
            knowledge_lane=knowledge_lane,
            destination=_debug_destination,
            total_duration_ms=elapsed_ms,
            finish_reason=final_finish_reason,
            prompt_tokens=estimated_prompt_tokens,
            completion_tokens=total_completion_tokens,
            max_new_tokens=last_max_new_tokens,
            context_size=MODEL_CTX_SIZE,
            mutated_paths=actual_mutated_paths,
            chunks=_debug_chunks,
            retrieval_summary={
                "rag_hits": len(combined_sources),
                "web_hits": len(ephemeral_search_hits),
                "chat_history_hits": int(chat_history_trace.get("hits_count") or 0),
                "project_memory_hits": int(project_memory_trace.get("hits_count") or 0),
            },
            final_prompt=_final_debug_prompt,
            raw_output=_final_debug_raw,
            sampling=dict(debug_sampling_info) if debug_sampling_info else None,
        )
        done_payload: Dict[str, Any] = {
            "type": "done",
            "time_ms": elapsed_ms,
            "finish_reason": final_finish_reason,
        }
        if done_user_db_id:
            done_payload["user_db_id"] = int(done_user_db_id)
        if done_assistant_db_id:
            done_payload["assistant_db_id"] = int(done_assistant_db_id)
        yield f"data: {json.dumps(done_payload)}\n\n"

        if not is_ephemeral_session and not was_cancelled_final:
            try:
                log_interaction(
                    user_query=query_for_model[:200],
                    detected_intent=nlp.get("intent", "general"),
                    stemmed_roots=nlp.get("stems", []),
                    sql_matches_count=len(combined_sources),
                    rag_matches_count=len(combined_sources),
                    model_used="Qwen3.5-2B",
                    latency_ms=elapsed_ms,
                )
            except Exception:
                pass

    job_id = effective_client_req_id or f"job-{session_id}-{my_session_req_id}"
    stream_job = _start_detached_stream_job(
        job_id=job_id,
        session_id=session_id,
        event_iter=token_event_generator(),
    )
    return StreamingResponse(
        stream_job.iter_events(after_seq=0),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


class IngestDocRequest(BaseModel):
    title: str
    category: str = "Hujjat"
    text: str
    domain: Optional[str] = "custom_user"
    source: Optional[str] = "Foydalanuvchi Hujjati"


@app.get("/api/knowledge")
def api_get_knowledge(domain: Optional[str] = None):
    from sql_engine import get_all_knowledge_items
    from offline_rag_db import get_offline_rag_stats
    return {
        "items": get_all_knowledge_items(domain=domain),
        "rag_stats": get_offline_rag_stats(),
    }


@app.post("/api/knowledge/ingest")
def api_ingest_knowledge(req: IngestDocRequest):
    from sql_engine import ingest_large_document
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Matn bo'sh bo'lishi mumkin emas.")
    if len(req.text.encode("utf-8", errors="replace")) > 512 * 1024:
        raise HTTPException(status_code=413, detail="Hujjat hajmi 512 KB limitidan oshdi.")
    count = ingest_large_document(
        req.title or "Hujjat",
        req.category,
        req.text,
        domain=(req.domain or "custom_user").strip() or "custom_user",
        source=(req.source or "Foydalanuvchi Hujjati").strip() or "Foydalanuvchi Hujjati",
    )
    rag_stats = hybrid_rag.append_chunk(req.category, req.title or "Hujjat", req.text)
    return {"ok": True, "indexed_chunks": count, "rag_chunks": rag_stats.get("chunk_count", count)}


@app.delete("/api/knowledge/{item_id}")
def api_delete_knowledge(item_id: int):
    from sql_engine import delete_knowledge_item
    deleted = delete_knowledge_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Bilimlar bazasi yozuvi topilmadi.")
    try:
        if isinstance(deleted, dict):
            target_title = deleted.get("base_title") or deleted.get("title", "")
            hybrid_rag.remove_chunks_by_title(target_title, deleted.get("category", ""))
    except Exception:
        pass
    return {
        "ok": True,
        "deleted_chunks": int(deleted.get("deleted_chunks", 1)) if isinstance(deleted, dict) else 1,
    }


@app.get("/api/knowledge/search")
def api_search_knowledge(q: str, domain: Optional[str] = None):
    return execute_fused_knowledge_search(
        q,
        domain=domain,
        fts_fn=search_fts5_knowledge,
        rag_engine=hybrid_rag,
    )


_TECH_IMPORT_MAX_BYTES = 256 * 1024  # 256 KB limit (8 GB RAM himoyasi)
_TECH_IMPORT_ALLOWED_EXTS = {".md", ".markdown", ".txt"}


def _parse_tech_import_multipart(raw_body: bytes, content_type: str) -> Dict[str, str]:
    """`python-multipart` siz stdlib `email.parser` orqali multipart/form-data (.md/.txt) ni xavfsiz o'qiydi."""
    from email.parser import BytesParser
    from email.policy import default as _email_default

    header_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8", errors="ignore")
    msg = BytesParser(policy=_email_default).parsebytes(header_blob + raw_body)
    fields: Dict[str, str] = {}
    if not msg.is_multipart():
        return fields
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = (part.get_param("name", header="content-disposition") or "").strip().lower()
        filename = (part.get_filename() or "").strip()
        payload = part.get_payload(decode=True) or b""
        if filename:
            safe_fname = os.path.basename(filename.replace("\\", "/"))
            fields["filename"] = safe_fname
            try:
                fields["content"] = payload.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPException(status_code=400, detail="Fayl faqat UTF-8 matn (.md / .txt) bo'lishi kerak.")
        elif name:
            fields[name] = payload.decode("utf-8", errors="replace").strip()
    return fields


@app.post("/api/rag/tech/import")
async def api_import_tech_rag(request: Request):
    """
    2-BOSQICH TEXNIK RAG IMPORT ENDPOINTI:
    Yangi `.md` / `.txt` texnik hujjatlarni `offline_rag.db` -> `tech_docs` + `tech_docs_fts` ga qo'shadi.
    Quyidagi formatlarni qo'llab-quvvatlaydi:
      1) JSON: `{"title": "...", "category": "backend|frontend|security|devops", "tags": "...", "content": "...", "filename": "doc.md"}`
         yoki batch `{"documents": [...]}` (ko'pi bilan 20 ta).
      2) `multipart/form-data`: `file=@doc.md` + `category` + ixtiyoriy `title`/`tags`.
      3) Xom `text/markdown` yoki `text/plain` + query parametrlar `?category=backend&title=...&tags=...`.
    """
    from sql_engine import get_tech_rag_stats, import_tech_rag_document

    raw_body = await request.body()
    if len(raw_body) > _TECH_IMPORT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Hujjat hajmi 256 KB limitidan oshdi.")
    if not raw_body.strip():
        raise HTTPException(status_code=400, detail="Import matni bo'sh bo'lishi mumkin emas.")

    ctype = (request.headers.get("content-type") or "").lower()
    qp = request.query_params
    docs_to_import: List[Dict[str, str]] = []

    if "application/json" in ctype:
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="Noto'g'ri JSON formati.")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON obyekt bo'lishi shart.")
        if isinstance(data.get("documents"), list):
            batch = data["documents"]
            if not batch or len(batch) > 20:
                raise HTTPException(status_code=400, detail="Batch import 1 dan 20 tagacha hujjatni qabul qiladi.")
            for item in batch:
                if not isinstance(item, dict):
                    raise HTTPException(status_code=400, detail="Har bir hujjat JSON obyekt bo'lishi shart.")
                docs_to_import.append({
                    "title": str(item.get("title") or ""),
                    "category": str(item.get("category") or data.get("category") or ""),
                    "tags": str(item.get("tags") or ""),
                    "content": str(item.get("content") or item.get("text") or ""),
                    "filename": str(item.get("filename") or ""),
                    "source": str(item.get("source") or data.get("source") or "Custom Tech Import"),
                })
        else:
            docs_to_import.append({
                "title": str(data.get("title") or ""),
                "category": str(data.get("category") or qp.get("category") or ""),
                "tags": str(data.get("tags") or qp.get("tags") or ""),
                "content": str(data.get("content") or data.get("text") or ""),
                "filename": str(data.get("filename") or ""),
                "source": str(data.get("source") or "Custom Tech Import"),
            })
    elif "multipart/form-data" in ctype:
        parsed = _parse_tech_import_multipart(raw_body, request.headers.get("content-type") or "")
        docs_to_import.append({
            "title": parsed.get("title") or qp.get("title") or "",
            "category": parsed.get("category") or qp.get("category") or "",
            "tags": parsed.get("tags") or qp.get("tags") or "",
            "content": parsed.get("content") or parsed.get("text") or "",
            "filename": parsed.get("filename") or "",
            "source": parsed.get("source") or "Custom Tech Upload",
        })
    elif "text/plain" in ctype or "text/markdown" in ctype or "application/octet-stream" in ctype:
        try:
            text_body = raw_body.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="Matn UTF-8 kodirovkasida bo'lishi kerak.")
        docs_to_import.append({
            "title": str(qp.get("title") or ""),
            "category": str(qp.get("category") or ""),
            "tags": str(qp.get("tags") or ""),
            "content": text_body,
            "filename": str(qp.get("filename") or ""),
            "source": str(qp.get("source") or "Custom Tech Text"),
        })
    else:
        raise HTTPException(
            status_code=415,
            detail="Qo'llab-quvvatlanadigan formatlar: application/json, multipart/form-data, text/markdown, text/plain.",
        )

    results: List[Dict[str, Any]] = []
    total_imported = 0
    total_skipped = 0
    for d in docs_to_import:
        fname = os.path.basename((d.get("filename") or "").replace("\\", "/")).strip()
        if fname:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _TECH_IMPORT_ALLOWED_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Faqat .md va .txt fayllar ruxsat etiladi (berilgan: '{ext or 'noma' + chr(39) + 'lum'}').",
                )
        title_val = (d.get("title") or "").strip()
        if not title_val and fname:
            title_val = os.path.splitext(fname)[0].replace("-", " ").replace("_", " ").strip()
        if not title_val:
            first_line = next((ln.strip().lstrip("#").strip() for ln in (d.get("content") or "").splitlines() if ln.strip()), "")
            title_val = first_line[:120]
        try:
            res = import_tech_rag_document(
                title=title_val,
                category=d.get("category") or "",
                content=d.get("content") or "",
                tags=d.get("tags") or "",
                source=d.get("source") or (fname or "Custom Tech Import"),
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        results.append(res)
        total_imported += int(res.get("imported_chunks") or 0)
        total_skipped += int(res.get("skipped_duplicates") or 0)

    return {
        "ok": True,
        "imported_chunks": total_imported,
        "skipped_duplicates": total_skipped,
        "documents": results,
        "tech_rag_stats": get_tech_rag_stats(),
    }


@app.get("/api/rag/tech/stats")
def api_get_tech_rag_stats():
    from sql_engine import get_tech_rag_stats
    return {"ok": True, **get_tech_rag_stats()}


@app.get("/api/rag/tech/search")
def api_search_tech_rag(
    q: str,
    category: Optional[str] = None,
    top_k: int = 2,
    candidate_limit: Optional[int] = None,
    fallback: Optional[bool] = None,
):
    from sql_engine import search_tech_rag
    t0 = time.perf_counter()
    cats = [c.strip().lower() for c in (category or "").split(",") if c.strip()] or None
    allow_fb = bool(fallback) if fallback is not None else (cats is None)
    safe_cand = max(6, min(int(candidate_limit), 60)) if candidate_limit is not None else None
    hits = search_tech_rag(
        q,
        categories=cats,
        top_k=max(1, min(int(top_k or 2), 4)),
        max_chars=MAX_TECH_RAG_CHARS,
        candidate_limit=safe_cand,
        allow_category_fallback=allow_fb,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": True,
        "query": q,
        "categories": cats or [],
        "search_time_ms": elapsed_ms,
        "count": len(hits),
        "results": hits,
    }


class TechDocUpdateRequest(BaseModel):
    title: Optional[str] = None
    category: Optional[str] = None
    content: Optional[str] = None
    tags: Optional[str] = None
    source: Optional[str] = None


@app.put("/api/rag/tech/{item_id}")
def api_update_tech_rag(item_id: int, req: TechDocUpdateRequest):
    from sql_engine import get_tech_rag_stats, update_tech_rag_document
    if item_id <= 0:
        raise HTTPException(status_code=400, detail="Noto'g'ri hujjat ID.")
    if req.content is not None and len(req.content.encode("utf-8", errors="replace")) > _TECH_IMPORT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Hujjat hajmi 256 KB limitidan oshdi.")
    try:
        updated = update_tech_rag_document(
            item_id,
            title=req.title,
            category=req.category,
            content=req.content,
            tags=req.tags,
            source=req.source,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not updated:
        raise HTTPException(status_code=404, detail="Texnik RAG hujjati topilmadi.")
    return {
        "ok": True,
        "document": updated,
        "tech_rag_stats": get_tech_rag_stats(),
    }


@app.delete("/api/rag/tech/{item_id}")
def api_delete_tech_rag(item_id: int, delete_all_chunks: bool = True):
    from sql_engine import delete_tech_rag_document, get_tech_rag_stats
    if item_id <= 0:
        raise HTTPException(status_code=400, detail="Noto'g'ri hujjat ID.")
    deleted = delete_tech_rag_document(item_id=item_id, delete_all_chunks=bool(delete_all_chunks))
    if not deleted:
        raise HTTPException(status_code=404, detail="Texnik RAG hujjati topilmadi.")
    return {
        "ok": True,
        "deleted": deleted,
        "tech_rag_stats": get_tech_rag_stats(),
    }


class UserProfileUpdateRequest(BaseModel):
    name: Optional[str] = ""
    preferred_address: Optional[str] = ""
    forbidden_addresses: Optional[List[str]] = []
    role: Optional[str] = ""
    tech_stack: Optional[List[str]] = []
    response_style: Optional[str] = ""
    language_pref: Optional[str] = ""
    pinned_facts: Optional[List[str]] = []
    custom_notes: Optional[str] = ""


@app.get("/api/profile")
def api_get_user_profile():
    return {"ok": True, "profile": get_user_profile()}


@app.put("/api/profile")
def api_update_user_profile(req: UserProfileUpdateRequest):
    payload = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    saved = save_user_profile(payload)
    _schedule_system_prefix_prewarm()
    return {"ok": True, "profile": saved}


@app.post("/api/profile/rebuild")
def api_rebuild_user_profile():
    rebuilt = rebuild_user_profile_from_all_chats()
    _schedule_system_prefix_prewarm()
    return {"ok": True, "profile": rebuilt}


@app.delete("/api/profile")
def api_reset_user_profile():
    cleared = reset_user_profile()
    _schedule_system_prefix_prewarm()
    return {"ok": True, "profile": cleared}


class AddTrainingSampleRequest(BaseModel):
    category: str = "coding"
    prompt: str
    response: str
    notes: Optional[str] = ""


@app.get("/api/training/samples")
def api_get_training_samples(category: Optional[str] = None):
    samples = get_training_samples(category)
    return {"samples": samples, "total": len(samples)}


@app.post("/api/training/samples")
def api_add_training_sample(req: AddTrainingSampleRequest):
    if not req.prompt.strip() or not req.response.strip():
        raise HTTPException(status_code=400, detail="Prompt va Response bo'sh bo'lishi mumkin emas.")
    sample = add_training_sample(
        instruction=req.prompt.strip(),
        output_response=req.response.strip(),
        category=req.category or "coding",
        input_context=(req.notes or "").strip(),
    )
    return {"ok": True, "id": sample["id"], "sample": sample}


@app.delete("/api/training/samples/{sample_id}")
def api_delete_training_sample(sample_id: int):
    success = delete_training_sample(sample_id)
    if not success:
        raise HTTPException(status_code=404, detail="Namuna topilmadi.")
    return {"ok": True}


@app.get("/api/training/export")
def api_export_training_dataset():
    data = export_dataset_jsonl_bytes()
    return Response(
        content=data,
        media_type="application/x-jsonlines",
        headers={"Content-Disposition": "attachment; filename=uzbek_tech_copilot_gold_dataset.jsonl"},
    )


@app.get("/api/training/script")
def api_get_training_script(download: bool = False):
    script_content = get_unsloth_training_script()
    if download:
        return Response(
            content=script_content.encode("utf-8"),
            media_type="text/x-python",
            headers={"Content-Disposition": "attachment; filename=train_qwen35_uzbek_copilot.py"},
        )
    return {"script": script_content}


# ==================== OFLAYN RASM OCR & IDE WORKSPACE API ====================


class WorkspaceSearchRequest(BaseModel):
    query: str
    files: Optional[Dict[str, str]] = None
    project_id: Optional[int] = None
    is_regex: bool = False
    case_sensitive: bool = False
    file_glob: str = ""
    max_matches: int = 200


class WorkspaceReplaceRequest(BaseModel):
    query: str
    replacement: str = ""
    files: Optional[Dict[str, str]] = None
    project_id: Optional[int] = None
    is_regex: bool = False
    case_sensitive: bool = False
    file_glob: str = ""
    dry_run: bool = True
    persist: bool = False


class WorkspaceSymbolsRequest(BaseModel):
    files: Optional[Dict[str, str]] = None
    project_id: Optional[int] = None
    query: str = ""
    max_symbols: int = 400


class WorkspaceDiffRequest(BaseModel):
    before_files: Optional[Dict[str, str]] = None
    after_files: Optional[Dict[str, str]] = None
    project_id: Optional[int] = None
    snapshot_id: Optional[int] = None
    context_lines: int = 3


class WorkspaceFileOpRequest(BaseModel):
    op: str
    path: str = ""
    content: Optional[str] = None
    new_path: Optional[str] = None
    files: Optional[Dict[str, str]] = None
    project_id: Optional[int] = None
    persist: bool = False


def _resolve_ide_workspace_files(
    files: Optional[Dict[str, str]],
    project_id: Optional[int],
) -> Tuple[Dict[str, str], Optional[Dict[str, Any]]]:
    proj_record = get_project_by_id(project_id) if project_id else None
    if isinstance(files, dict):
        return files, proj_record
    if proj_record and isinstance(proj_record.get("files"), dict):
        return proj_record["files"], proj_record
    return {}, proj_record


@app.get("/api/ocr/status")
def api_ocr_status():
    return {"ok": True, **is_ocr_available(), "max_image_bytes": MAX_OCR_IMAGE_BYTES}


@app.post("/api/ocr/extract")
async def api_ocr_extract(request: Request):
    """
    Oflayn rasmdan matn o'qish (OCR):
    - `application/json`: `{"image_base64": "...", "filename": "...", "mode": "auto|code|document"}`
    - `multipart/form-data`: `file` (yoki `image`) maydoni + ixtiyoriy `mode`.
    """
    client_key = f"ocr_{(request.client.host if request.client else 'local')}"
    allowed, retry_after = ocr_rate_limiter.check(client_key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Juda ko'p OCR so'rovi. {retry_after} soniyadan keyin qayta urinib ko'ring.",
        )

    content_type = (request.headers.get("content-type") or "").lower()
    raw_body = await request.body()
    if len(raw_body) > int(MAX_OCR_IMAGE_BYTES * 1.6) + 65536:
        raise HTTPException(status_code=413, detail="Yuklangan rasm hajmi 6 MB limitidan oshdi.")

    if "multipart/form-data" in content_type:
        parsed = parse_ocr_multipart(raw_body, request.headers.get("content-type") or "")
        file_bytes = parsed.get("file_bytes")
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Multipart so'rovda rasm fayli topilmadi.")
        res = extract_text_from_image_bytes(
            file_bytes,
            filename=str(parsed.get("filename") or "image.png"),
            mode=str(parsed.get("mode") or "auto"),
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error") or "Rasmni o'qib bo'lmadi.")
        return res

    try:
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except Exception:
        raise HTTPException(status_code=400, detail="JSON so'rovi yaroqsiz.")

    if not isinstance(payload, dict) or not str(payload.get("image_base64") or "").strip():
        raise HTTPException(status_code=400, detail="'image_base64' maydoni majburiy.")

    res = extract_text_from_base64(
        str(payload.get("image_base64") or ""),
        filename=str(payload.get("filename") or "image.png"),
        mode=str(payload.get("mode") or "auto"),
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Rasmni o'qib bo'lmadi.")
    return res


@app.post("/api/workspace/search")
def api_workspace_search(req: WorkspaceSearchRequest):
    target_files, _ = _resolve_ide_workspace_files(req.files, req.project_id)
    res = search_workspace_files(
        target_files,
        req.query,
        is_regex=req.is_regex,
        case_sensitive=req.case_sensitive,
        file_glob=req.file_glob,
        max_matches=req.max_matches,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Qidiruv xatosi.")
    return res


@app.post("/api/workspace/replace")
def api_workspace_replace(req: WorkspaceReplaceRequest):
    target_files, proj_record = _resolve_ide_workspace_files(req.files, req.project_id)
    res = replace_in_workspace_files(
        target_files,
        req.query,
        req.replacement,
        is_regex=req.is_regex,
        case_sensitive=req.case_sensitive,
        file_glob=req.file_glob,
        dry_run=req.dry_run,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Almashtirish xatosi.")
    saved_proj = None
    if not req.dry_run and req.persist and req.project_id and res.get("files_changed", 0) > 0:
        title_use = (proj_record or {}).get("title") or f"Loyiha {req.project_id}"
        cat_use = (proj_record or {}).get("category") or "web_app"
        saved_proj = save_project(
            title=title_use,
            category=cat_use,
            proj_id=req.project_id,
            files=res["files"],
            skip_verify=True,
        )
    res["project"] = saved_proj
    return res


@app.post("/api/workspace/symbols")
def api_workspace_symbols(req: WorkspaceSymbolsRequest):
    target_files, _ = _resolve_ide_workspace_files(req.files, req.project_id)
    return extract_workspace_symbols(
        target_files,
        query=req.query,
        max_symbols=req.max_symbols,
    )


@app.post("/api/workspace/diff")
def api_workspace_diff(req: WorkspaceDiffRequest):
    before_map = req.before_files
    after_map = req.after_files
    if before_map is None and req.project_id:
        snaps = get_project_snapshots(req.project_id, include_files=True)
        chosen = None
        if req.snapshot_id is not None:
            for sp in snaps:
                if int(sp.get("id", -1)) == int(req.snapshot_id):
                    chosen = sp
                    break
        elif snaps:
            chosen = snaps[0]
        if chosen and isinstance(chosen.get("files"), dict):
            before_map = chosen["files"]
        else:
            before_map = {}
    if after_map is None and req.project_id:
        proj = get_project_by_id(req.project_id)
        after_map = (proj or {}).get("files") or {}
    return diff_workspace_files(
        before_map or {},
        after_map or {},
        context_lines=req.context_lines,
    )


@app.post("/api/workspace/file-op")
def api_workspace_file_op(req: WorkspaceFileOpRequest):
    target_files, proj_record = _resolve_ide_workspace_files(req.files, req.project_id)
    res = apply_workspace_file_op(
        target_files,
        req.op,
        req.path,
        content=req.content,
        new_path=req.new_path,
    )
    if not res.get("ok"):
        status_code = 404 if "topilmadi" in str(res.get("error") or "").lower() else 400
        raise HTTPException(status_code=status_code, detail=res.get("error") or "Fayl amali xatosi.")
    saved_proj = None
    if req.persist and req.project_id and req.op.strip().lower() in ("write", "rename", "delete"):
        title_use = (proj_record or {}).get("title") or f"Loyiha {req.project_id}"
        cat_use = (proj_record or {}).get("category") or "web_app"
        saved_proj = save_project(
            title=title_use,
            category=cat_use,
            proj_id=req.project_id,
            files=res["files"],
            skip_verify=True,
        )
    res["project"] = saved_proj
    return res


@app.get("/api/permissions/pending")
def api_permissions_pending(session_id: str = ""):
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id majburiy.")
    return {
        "ok": True,
        "session_id": sid,
        "pending": permission_manager.list_pending(sid),
        "grants": permission_manager.list_grants(sid),
    }


@app.post("/api/permissions/decide")
def api_permissions_decide(req: PermissionDecisionRequest):
    res = permission_manager.decide_approval(
        approval_id=req.approval_id,
        session_id=req.session_id,
        decision=req.decision,
        grant_scope=req.grant_scope,
    )
    if not res.get("ok"):
        err_msg = str(res.get("error") or "Ruxsat qarorini qo'llashda xato.")
        status_code = 404 if "topilmadi" in err_msg.lower() else (403 if "mos emas" in err_msg.lower() or "taqiqlangan" in err_msg.lower() else 400)
        raise HTTPException(status_code=status_code, detail=err_msg)
    return res


@app.get("/api/permissions/audit")
def api_permissions_audit(session_id: Optional[str] = None, limit: int = 100):
    bounded_limit = max(1, min(int(limit or 100), 300))
    return {
        "ok": True,
        "session_id": session_id,
        "events": permission_manager.get_audit_log(session_id=session_id, limit=bounded_limit),
    }


@app.post("/api/permissions/revoke")
def api_permissions_revoke(req: PermissionRevokeRequest):
    sid = (req.session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id majburiy.")
    revoked_count = permission_manager.revoke_grants(sid, grant_id=req.grant_id)
    return {
        "ok": True,
        "session_id": sid,
        "revoked": revoked_count,
        "grants": permission_manager.list_grants(sid),
    }


class LocalRagFileItem(BaseModel):
    path: str
    content: str
    language: Optional[str] = ""


class LocalRagImportRequest(BaseModel):
    files: List[LocalRagFileItem]
    prune_missing: bool = False


class LocalRagQueryRequest(BaseModel):
    query: str
    top_k: int = 3
    max_tokens: int = 900
    min_score: float = 0.25
    expand_uzbek: bool = True


@app.get("/api/local-rag/stats")
def api_local_rag_stats():
    from local_rag import get_local_rag_store
    return {"ok": True, **get_local_rag_store().get_stats()}


@app.post("/api/local-rag/import")
def api_local_rag_import(req: LocalRagImportRequest):
    from local_rag import get_local_rag_store
    if not req.files:
        raise HTTPException(status_code=400, detail="Fayllar ro'yxati bo'sh bo'lishi mumkin emas.")
    if len(req.files) > 100:
        raise HTTPException(status_code=400, detail="Bir martada ko'pi bilan 100 ta fayl yuklash mumkin.")
    payload = [
        {"path": f.path, "content": f.content, "language": f.language or ""}
        for f in req.files
    ]
    store = get_local_rag_store()
    res = store.index_files(payload, prune_missing=bool(req.prune_missing))
    return {**res, "stats": store.get_stats()}


@app.delete("/api/local-rag/file")
def api_local_rag_delete_file(path: str):
    from local_rag import get_local_rag_store
    clean_p = (path or "").strip()
    if not clean_p:
        raise HTTPException(status_code=400, detail="Fayl yo'li ko'rsatilishi shart.")
    store = get_local_rag_store()
    res = store.delete_file(clean_p)
    return {**res, "stats": store.get_stats()}


@app.post("/api/local-rag/query")
def api_local_rag_query(req: LocalRagQueryRequest):
    from local_rag import get_local_rag_store, translate_uzbek_query_to_english
    q = (req.query or "").strip()
    if not q:
        return {"ok": True, "query": "", "en_expanded": "", "chunks": [], "context_block": ""}
    store = get_local_rag_store()
    chunks = store.search(
        q,
        top_k=max(1, min(int(req.top_k or 3), 3)),
        max_tokens=max(150, min(int(req.max_tokens or 900), 1600)),
        min_score=max(0.05, min(float(req.min_score or 0.25), 0.95)),
        expand_uzbek=bool(req.expand_uzbek),
    )
    return {
        "ok": True,
        "query": q,
        "en_expanded": translate_uzbek_query_to_english(q),
        "chunks": chunks,
        "context_block": store.format_as_data_block(chunks),
    }


@app.post("/api/local-rag/eval")
def api_local_rag_eval():
    from eval_suite import run_full_eval_suite
    return run_full_eval_suite()


def _ensure_port_8765_free(host: str = "127.0.0.1", port: int = 8765) -> None:
    import socket
    my_pid = os.getpid()

    def _is_port_in_use() -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            return s.connect_ex((host, port)) == 0

    if not _is_port_in_use():
        return

    try:
        import psutil
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                pid = proc.info.get("pid")
                if not pid or pid == my_pid:
                    continue
                cmdline = " ".join(proc.info.get("cmdline") or []).replace("\\", "/").lower()
                if "backend/app.py" in cmdline or ("app.py" in cmdline and "uvicorn" in cmdline):
                    proc.kill()
            except Exception:
                pass
    except Exception:
        pass

    deadline = time.time() + 2.5
    while time.time() < deadline and _is_port_in_use():
        time.sleep(0.1)


if __name__ == "__main__":
    import uvicorn
    _ensure_port_8765_free("127.0.0.1", 8765)
    uvicorn.run(app, host="127.0.0.1", port=8765)

