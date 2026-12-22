"""
llm_runtime.py — llama.cpp runtime boshqaruvi (`_LlamaEvalCancelled`, `LlamaCppRuntime`).

`app.py` dan ajratilgan mustaqil modul:
- Modelni yuklash (`ensure_loaded`) va RAM/CPU moslashuvi (`ctx`, `batch`, fallback)
- 0-GIL native C `llama_set_abort_callback` va prefill preemption (`_LlamaEvalCancelled`)
- Sessiya darajasidagi bekor qilish, tombstone va lock-holder boshqaruvi
- KV-cache slot izolyatsiyasi (`ensure_chat_slot_isolation`, `purge_session_state_and_kv_cache`)
- Zero-RAM Prompt Lookup Decoding boshqaruvi
"""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from llama_cpp import Llama

from inference_tuning import (
    PROMPT_LOOKUP_DRAFT_TOKENS,
    PROMPT_LOOKUP_MAX_OUTPUTS,
    PROMPT_LOOKUP_NGRAM_MIN,
    can_use_prompt_lookup_on_llm,
    compute_optimal_cpu_config,
    create_prompt_lookup_decoder,
    patch_context_outputs_for_lookup,
)

_RUNTIME_DEFAULTS: Dict[str, Any] = {
    "backend_dir": os.path.dirname(os.path.abspath(__file__)),
    "ctx_size": 8192,
    "ctx_size_fn": None,
    "on_ctx_size_change": None,
    "default_system_prompt": "",
    "default_system_prompt_fn": None,
    "repeat_last_n": 64,
    "repeat_last_n_fn": None,
    "prompt_lookup_ngram_min": PROMPT_LOOKUP_NGRAM_MIN,
    "prompt_lookup_draft_tokens": PROMPT_LOOKUP_DRAFT_TOKENS,
    "prompt_lookup_max_outputs": PROMPT_LOOKUP_MAX_OUTPUTS,
    "find_model_path_fn": None,
    "llama_cls_fn": None,
}


def configure_runtime_defaults(
    *,
    backend_dir: Optional[str] = None,
    ctx_size: Optional[int] = None,
    ctx_size_fn: Optional[Callable[[], int]] = None,
    on_ctx_size_change: Optional[Callable[[int], None]] = None,
    default_system_prompt: Optional[str] = None,
    default_system_prompt_fn: Optional[Callable[[], str]] = None,
    repeat_last_n: Optional[int] = None,
    repeat_last_n_fn: Optional[Callable[[], int]] = None,
    prompt_lookup_ngram_min: Optional[int] = None,
    prompt_lookup_draft_tokens: Optional[int] = None,
    prompt_lookup_max_outputs: Optional[int] = None,
    find_model_path_fn: Optional[Callable[..., str]] = None,
    llama_cls_fn: Optional[Callable[[], Any]] = None,
) -> None:
    """Zero-arg `LlamaCppRuntime()` chaqiruvlari uchun modul-darajadagi default bog'liqliklarni o'rnatadi."""
    updates = {
        "backend_dir": backend_dir,
        "ctx_size": ctx_size,
        "ctx_size_fn": ctx_size_fn,
        "on_ctx_size_change": on_ctx_size_change,
        "default_system_prompt": default_system_prompt,
        "default_system_prompt_fn": default_system_prompt_fn,
        "repeat_last_n": repeat_last_n,
        "repeat_last_n_fn": repeat_last_n_fn,
        "prompt_lookup_ngram_min": prompt_lookup_ngram_min,
        "prompt_lookup_draft_tokens": prompt_lookup_draft_tokens,
        "prompt_lookup_max_outputs": prompt_lookup_max_outputs,
        "find_model_path_fn": find_model_path_fn,
        "llama_cls_fn": llama_cls_fn,
    }
    for key, val in updates.items():
        if val is not None:
            _RUNTIME_DEFAULTS[key] = val


class _LlamaEvalCancelled(Exception):
    """Prompt prefill (eval) vaqtida yangi so'rov yoki Stop kelsa darhol C++ siklidan chiqish uchun."""


class LlamaCppRuntime:
    def __init__(
        self,
        *,
        backend_dir: Optional[str] = None,
        ctx_size: Optional[int] = None,
        ctx_size_fn: Optional[Callable[[], int]] = None,
        on_ctx_size_change: Optional[Callable[[int], None]] = None,
        default_system_prompt_fn: Optional[Callable[[], str]] = None,
        repeat_last_n: Optional[int] = None,
        repeat_last_n_fn: Optional[Callable[[], int]] = None,
        prompt_lookup_ngram_min: Optional[int] = None,
        prompt_lookup_draft_tokens: Optional[int] = None,
        prompt_lookup_max_outputs: Optional[int] = None,
        find_model_path_fn: Optional[Callable[..., str]] = None,
        llama_cls_fn: Optional[Callable[[], Any]] = None,
    ):
        self._backend_dir = backend_dir
        self._explicit_ctx_size = ctx_size
        self._ctx_size_fn = ctx_size_fn
        self._on_ctx_size_change = on_ctx_size_change
        self._default_system_prompt_fn = default_system_prompt_fn
        self._explicit_repeat_last_n = repeat_last_n
        self._repeat_last_n_fn = repeat_last_n_fn
        self._prompt_lookup_ngram_min = prompt_lookup_ngram_min
        self._prompt_lookup_draft_tokens = prompt_lookup_draft_tokens
        self._prompt_lookup_max_outputs = prompt_lookup_max_outputs
        self._find_model_path_fn = find_model_path_fn
        self._llama_cls_fn = llama_cls_fn
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.llm: Optional[Llama] = None
        self.loaded_model_path: Optional[str] = None
        self.status: str = "loading"
        self.error_msg: Optional[str] = None
        self.worker_threads: int = int(compute_optimal_cpu_config(os.cpu_count() or 4, 12.0)["n_threads"])
        self.active_batch_size: int = 512
        ngram_min, draft_tokens, _max_out = self._lookup_cfg()
        self.prompt_lookup_decoder: Optional[Any] = create_prompt_lookup_decoder(
            max_ngram_size=ngram_min,
            num_pred_tokens=draft_tokens,
        )
        self.prompt_lookup_enabled: bool = False
        self.global_cancel_epoch: int = 0
        self.active_request_id: int = 0
        self.current_client_request_id: Optional[str] = None
        self.session_request_ids: Dict[str, int] = {}
        self.session_client_req_ids: Dict[str, Optional[str]] = {}
        self._holder_sid: Optional[str] = None
        self._holder_req_id: int = 0
        self._holder_epoch: int = 0
        self._cancelled_client_req_ids: Dict[str, float] = {}
        self._abort_cb_ref = None
        self._abort_lib = None
        import ctypes as _ctypes
        self._c_abort_flag = _ctypes.c_int(0)
        self._cpp_abort_attached: bool = False
        self.is_downloading: bool = False
        self.download_percent: Optional[float] = None
        self.download_mb_done: float = 0.0
        self.download_mb_total: float = 0.0
        self.last_activity_ts: float = time.time()
        self.cache_dirty: bool = False
        self.pending_kv_reset: bool = False
        self.cache_ttl_seconds: int = 1800  # 30 daqiqa harakatsizlik va yuqori RAM bosimidagina tozalanadi
        self.last_slot_chat_id: Optional[str] = None
        self.slot_reset_after_sys_count: int = 0

    def _get_backend_dir(self) -> str:
        return self._backend_dir or _RUNTIME_DEFAULTS["backend_dir"]

    def _get_ctx_size(self) -> int:
        if self._explicit_ctx_size is not None:
            return int(self._explicit_ctx_size)
        fn = self._ctx_size_fn or _RUNTIME_DEFAULTS.get("ctx_size_fn")
        return int(fn()) if fn is not None else int(_RUNTIME_DEFAULTS["ctx_size"])

    def _set_ctx_size(self, value: int) -> None:
        val = int(value)
        if self._explicit_ctx_size is not None:
            self._explicit_ctx_size = val
        cb = self._on_ctx_size_change or _RUNTIME_DEFAULTS.get("on_ctx_size_change")
        if cb is not None:
            cb(val)

    def _get_repeat_last_n(self) -> int:
        if self._explicit_repeat_last_n is not None:
            return int(self._explicit_repeat_last_n)
        fn = self._repeat_last_n_fn or _RUNTIME_DEFAULTS.get("repeat_last_n_fn")
        return int(fn()) if fn is not None else int(_RUNTIME_DEFAULTS["repeat_last_n"])

    def _get_default_system_prompt(self) -> str:
        fn = self._default_system_prompt_fn or _RUNTIME_DEFAULTS.get("default_system_prompt_fn")
        return str(fn()) if fn is not None else str(_RUNTIME_DEFAULTS["default_system_prompt"])

    def _lookup_cfg(self) -> tuple[int, int, int]:
        ngram_min = (
            self._prompt_lookup_ngram_min
            if self._prompt_lookup_ngram_min is not None
            else _RUNTIME_DEFAULTS["prompt_lookup_ngram_min"]
        )
        draft_tokens = (
            self._prompt_lookup_draft_tokens
            if self._prompt_lookup_draft_tokens is not None
            else _RUNTIME_DEFAULTS["prompt_lookup_draft_tokens"]
        )
        max_outputs = (
            self._prompt_lookup_max_outputs
            if self._prompt_lookup_max_outputs is not None
            else _RUNTIME_DEFAULTS["prompt_lookup_max_outputs"]
        )
        return int(ngram_min), int(draft_tokens), int(max_outputs)

    def _resolve_model_path(self, progress_cb: Optional[Callable[[int, int], None]] = None) -> str:
        fn = self._find_model_path_fn or _RUNTIME_DEFAULTS.get("find_model_path_fn")
        if fn is None:
            raise RuntimeError("find_model_path_fn sozlanmagan.")
        return fn(progress_cb=progress_cb)

    def _get_llama_cls(self) -> Any:
        fn = self._llama_cls_fn or _RUNTIME_DEFAULTS.get("llama_cls_fn")
        return fn() if fn is not None else Llama

    def _sync_c_abort_flag_locked(self) -> None:
        sid = self._holder_sid
        if not sid:
            self._c_abort_flag.value = 0
            return
        cancelled = (
            self.session_request_ids.get(sid, 0) != self._holder_req_id
            or self.global_cancel_epoch != self._holder_epoch
        )
        self._c_abort_flag.value = 1 if cancelled else 0

    def set_lock_holder(self, session_id: str, session_req_id: int, stop_epoch: int) -> None:
        with self._state_lock:
            self._holder_sid = session_id or "default_session"
            self._holder_req_id = session_req_id
            self._holder_epoch = stop_epoch
            self._sync_c_abort_flag_locked()

    def clear_lock_holder(self) -> None:
        with self._state_lock:
            self._holder_sid = None
            self._c_abort_flag.value = 0

    def is_lock_holder_cancelled(self) -> bool:
        with self._state_lock:
            sid = self._holder_sid
            if not sid:
                return False
            cancelled = (
                self.session_request_ids.get(sid, 0) != self._holder_req_id
                or self.global_cancel_epoch != self._holder_epoch
            )
            self._c_abort_flag.value = 1 if cancelled else 0
            return cancelled

    def set_speculative_decoding(self, enabled: bool) -> bool:
        """
        Zero-RAM Prompt Lookup Decoding (--lookup / n-gram >= 2) boshqaruvi:
        - `enabled=True` va `self.llm` multi-token draft tekshiruvini xavfsiz qo'llab-quvvatlasa
          (`_safe_prompt_lookup_eval=True` yoki `_logits_all=True`) `draft_model` ni yoqadi.
        - Aks holda (`logits_all=False` va `n_outputs_max_per_seq=1` bo'lgan xom obyektlarda)
          C++ `GGML_ASSERT(logits != nullptr)` xatosidan himoyalab `draft_model = None` saqlaydi.
        """
        if not enabled or self.llm is None or self.prompt_lookup_decoder is None:
            if self.llm is not None and getattr(self.llm, "draft_model", None) is not None:
                self.llm.draft_model = None
            self.prompt_lookup_enabled = False
            return False
        if not can_use_prompt_lookup_on_llm(self.llm):
            if getattr(self.llm, "draft_model", None) is not None:
                self.llm.draft_model = None
            self.prompt_lookup_enabled = False
            return False
        self.llm.draft_model = self.prompt_lookup_decoder
        self.prompt_lookup_enabled = True
        return True

    def touch_activity(self) -> None:
        self.last_activity_ts = time.time()
        self.cache_dirty = True

    def count_prompt_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.llm is not None and hasattr(self.llm, "tokenize"):
            # C++ `llama_decode` bilan bir vaqtda `llm.tokenize(...)` chaqirilishini (data race)
            # oldini olish uchun `inference_lock` ni bloklamasdan (non-blocking) tekshiramiz.
            # Lock band bo'lsa, tez va xavfsiz bayt-baholash zaxirasiga o'tamiz (hech qachon osilmaydi).
            acquired = self.inference_lock.acquire(blocking=False)
            if acquired:
                try:
                    toks = self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)
                    return len(toks) + 8
                except Exception:
                    pass
                finally:
                    self.inference_lock.release()
        return int(len(text.encode("utf-8")) / 2.8) + 32

    def clear_kv_cache_safe(self, force: bool = False) -> bool:
        if self.llm is None or (not self.cache_dirty and not force):
            self.pending_kv_reset = False
            return False
        acquired = self.inference_lock.acquire(blocking=False)
        if not acquired:
            # Agar generatsiya band bo'lsa, tugashi bilanoq tozalash uchun bayroq qo'yamiz
            self.pending_kv_reset = True
            return False
        try:
            if hasattr(self.llm, "reset"):
                self.llm.reset()
            gc.collect()
            self.cache_dirty = False
            self.pending_kv_reset = False
            print("[Backend] Avto-kesh tozalash: KV-cache xavfsiz tozalandi.", flush=True)
            return True
        except Exception:
            return False
        finally:
            self.inference_lock.release()

    def _prune_cancelled_tombstones_locked(self, now_ts: float) -> None:
        if not self._cancelled_client_req_ids:
            return
        cutoff = now_ts - 120.0
        stale = [k for k, ts in self._cancelled_client_req_ids.items() if ts < cutoff]
        for k in stale:
            self._cancelled_client_req_ids.pop(k, None)
        if len(self._cancelled_client_req_ids) > 256:
            oldest = sorted(self._cancelled_client_req_ids.items(), key=lambda kv: kv[1])[: len(self._cancelled_client_req_ids) - 192]
            for k, _ in oldest:
                self._cancelled_client_req_ids.pop(k, None)

    def start_session_request(
        self,
        session_id: str,
        client_request_id: Optional[str] = None,
    ) -> tuple[int, int]:
        sid = session_id or "default_session"
        cid = (client_request_id or "").strip() or None
        now_ts = time.time()
        with self._state_lock:
            self._prune_cancelled_tombstones_locked(now_ts)
            self.active_request_id += 1
            next_sid_id = self.session_request_ids.get(sid, 0) + 1
            epoch = self.global_cancel_epoch
            # Agar Stop / disconnect so'rov ro'yxatdan o'tishidan OLDIN kelgan bo'lsa (race condition),
            # so'rovni darhol bekor qilingan deb belgilaymiz — u lock ham olmaydi, prefill ham qilmaydi.
            if cid and cid in self._cancelled_client_req_ids:
                self._cancelled_client_req_ids.pop(cid, None)
                self.session_request_ids[sid] = next_sid_id + 1
                self.session_client_req_ids[sid] = None
                if self.current_client_request_id == cid:
                    self.current_client_request_id = None
                return next_sid_id, epoch
            self.current_client_request_id = cid
            self.session_request_ids[sid] = next_sid_id
            self.session_client_req_ids[sid] = cid
            self._sync_c_abort_flag_locked()
        self.touch_activity()
        return next_sid_id, epoch

    def is_cancelled(self, session_id: str, session_req_id: int, stop_epoch: int) -> bool:
        sid = session_id or "default_session"
        with self._state_lock:
            return (
                self.session_request_ids.get(sid, 0) != session_req_id
                or self.global_cancel_epoch != stop_epoch
            )

    def cancel_session_request(self, session_id: str, session_req_id: int) -> bool:
        """Faqat aynan shu (session_id, session_req_id) juftligi hali faol bo'lsa uni maqsadli bekor qiladi."""
        sid = session_id or "default_session"
        with self._state_lock:
            if self.session_request_ids.get(sid, 0) != session_req_id:
                return False
            self.session_request_ids[sid] = session_req_id + 1
            self.session_client_req_ids[sid] = None
            self.active_request_id += 1
            self._sync_c_abort_flag_locked()
            return True

    def preempt_other_sessions(self, keep_session_id: str, keep_session_req_id: int) -> int:
        """
        Faqat inference_lock'ni ushlab turgan boshqa sessiya/eski so'rovni maqsadli bekor qiladi;
        navbatda kutayotgan uchinchi so'rovlarga global_cancel_epoch bilan zarar yetkazmaydi.
        """
        sid = keep_session_id or "default_session"
        with self._state_lock:
            holder_sid = self._holder_sid
            if holder_sid and (holder_sid != sid or self._holder_req_id != keep_session_req_id):
                self.session_request_ids[holder_sid] = max(
                    self.session_request_ids.get(holder_sid, 0),
                    self._holder_req_id,
                ) + 1
                self.session_client_req_ids[holder_sid] = None
            self.session_request_ids[sid] = keep_session_req_id
            self._sync_c_abort_flag_locked()
            return self.global_cancel_epoch

    def cancel_current(
        self,
        client_request_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> tuple[int, bool]:
        req_id = (client_request_id or "").strip() or None
        sid_target = (session_id or "").strip() or None
        now_ts = time.time()
        with self._state_lock:
            self._prune_cancelled_tombstones_locked(now_ts)
            if req_id is None:
                if sid_target is not None:
                    # Faqat ko'rsatilgan session_id ning faol so'rovini to'xtatamiz (boshqa sessiyalarga tegmaydi)
                    prev_sid_req = self.session_request_ids.get(sid_target, 0)
                    had_active = bool(
                        self.session_client_req_ids.get(sid_target)
                        or self._holder_sid == sid_target
                    )
                    self.session_request_ids[sid_target] = prev_sid_req + 1
                    old_cid = self.session_client_req_ids.get(sid_target)
                    self.session_client_req_ids[sid_target] = None
                    if old_cid:
                        self._cancelled_client_req_ids[old_cid] = now_ts
                        if self.current_client_request_id == old_cid:
                            self.current_client_request_id = None
                    self.active_request_id += 1
                    self._sync_c_abort_flag_locked()
                    return self.active_request_id, had_active
                # Global to'xtatish (masalan, /api/cache/clear yoki aniq ID/session_id siz Stop)
                self.global_cancel_epoch += 1
                self.active_request_id += 1
                self.current_client_request_id = None
                had_active = bool(self.session_client_req_ids)
                self.session_client_req_ids.clear()
                self._sync_c_abort_flag_locked()
                return self.active_request_id, had_active

            # Pre-registration tombstone: Stop/disconnect so'rov hali start_session_request'ga
            # yetib kelmasidan oldin kelsa ham, keyinroq kelganida darhol to'xtatilishini kafolatlaymiz.
            self._cancelled_client_req_ids[req_id] = now_ts

            # Faqat aynan shu client_request_id ga tegishli faol sessiyani bekor qilamiz;
            # eski yopilgan proxy/socket so'rovlari yangi faol so'rovni aslo o'ldirmaydi.
            matched_sids = [
                sid for sid, active_cid in self.session_client_req_ids.items()
                if active_cid == req_id
            ]
            if not matched_sids:
                return self.active_request_id, False

            for sid in matched_sids:
                self.session_request_ids[sid] = self.session_request_ids.get(sid, 0) + 1
                self.session_client_req_ids[sid] = None
            if self.current_client_request_id == req_id:
                self.current_client_request_id = None
            self.active_request_id += 1
            self._sync_c_abort_flag_locked()
            return self.active_request_id, True

    def _on_download_progress(self, downloaded: int, total: int) -> None:
        self.is_downloading = True
        self.download_mb_done = round(downloaded / (1024 * 1024), 1)
        if total > 0:
            self.download_mb_total = round(total / (1024 * 1024), 1)
            self.download_percent = round((downloaded / total) * 100.0, 1)

    def ensure_loaded(self) -> Llama:
        if self.llm is not None:
            return self.llm

        with self.lock:
            if self.llm is not None:
                return self.llm

            self.status = "loading"
            self.error_msg = None
            try:
                resolved_path = self._resolve_model_path(progress_cb=self._on_download_progress)
                self.is_downloading = False
                self.download_percent = 100.0
                if not os.path.exists(resolved_path):
                    raise FileNotFoundError(f"Model fayli topilmadi: {resolved_path}")

                total_cpus = os.cpu_count() or 4
                # 4-yadroli konteynerda 3 ta oqim inference uchun, 1 ta to'liq yadro FastAPI/Node/HealthCheck uchun bo'sh qoldiriladi
                active_ctx_size = self._get_ctx_size()
                from system_monitor import get_lightweight_governor_hint
                hw_ram_gb = float(get_lightweight_governor_hint(ctx_size=active_ctx_size).get("total_ram_gb") or 12.0)
                if hw_ram_gb <= 6.0 and active_ctx_size > 4096:
                    active_ctx_size = 4096
                    self._set_ctx_size(active_ctx_size)
                    print(
                        f"[Backend] Cheklangan RAM ({hw_ram_gb:.1f} GB) aniqlandi — OOM oldini olish uchun ctx={active_ctx_size} ga moslandi.",
                        flush=True,
                    )
                cpu_cfg = compute_optimal_cpu_config(total_cpus=total_cpus, total_ram_gb=hw_ram_gb)
                worker_threads = int(cpu_cfg["n_threads"])
                self.worker_threads = worker_threads
                os.environ["OMP_NUM_THREADS"] = str(int(cpu_cfg["n_threads_batch"]))
                # Konteyner/gVisor muhitida (RAM < 16 GB) `use_mlock=True` OOM yoki sekin sovuq start
                # keltirib chiqarishi mumkin; faqat `LLAMA_USE_MLOCK=1` orqali ochilganda xavfsiz fallback bilan yoqiladi.
                want_mlock = os.environ.get("LLAMA_USE_MLOCK", "").strip().lower() in ("1", "true", "yes")
                llama_kwargs: Dict[str, Any] = {
                    "model_path": resolved_path,
                    "n_ctx": active_ctx_size,
                    "n_threads": worker_threads,
                    "n_threads_batch": int(cpu_cfg["n_threads_batch"]),
                    "n_batch": int(cpu_cfg["n_batch"]),
                    "n_ubatch": int(cpu_cfg["n_ubatch"]),
                    "flash_attn": True,
                    "type_k": int(cpu_cfg["type_k"]) if cpu_cfg.get("type_k") is not None else 8,
                    "type_v": int(cpu_cfg["type_v"]) if cpu_cfg.get("type_v") is not None else 8,
                    "use_mmap": bool(cpu_cfg["use_mmap"]),
                    "use_mlock": want_mlock,
                    "last_n_tokens_size": self._get_repeat_last_n(),
                    "verbose": False,
                }

                ngram_min, draft_tokens, max_outputs = self._lookup_cfg()
                llama_cls = self._get_llama_cls()
                with patch_context_outputs_for_lookup(max_outputs):
                    try:
                        loaded_llm = llama_cls(**llama_kwargs)
                        self.active_batch_size = int(cpu_cfg["n_batch"])
                    except TypeError as type_exc:
                        # Eski llama-cpp-python versiyalarida flash_attn/type_k/type_v qo'llab-quvvatlanmasa xavfsiz fallback
                        print(f"[Backend] Llama init TypeError fallback (flash_attn/type_k/v siz): {type_exc}", flush=True)
                        compat_kwargs = dict(llama_kwargs)
                        compat_kwargs["use_mlock"] = False
                        compat_kwargs.pop("type_k", None)
                        compat_kwargs.pop("type_v", None)
                        compat_kwargs.pop("flash_attn", None)
                        loaded_llm = llama_cls(**compat_kwargs)
                        self.active_batch_size = int(cpu_cfg["n_batch"])
                    except Exception as ctx_exc:
                        # Qwen3.5 (qwen35) Gated DeltaNet gibrid qatlamlari ba'zi tizimlarda Q8 KV, flash_attn yoki mlock ni rad etsa, xavfsiz fallback qilamiz
                        fallback_kwargs = dict(llama_kwargs)
                        fallback_kwargs["use_mlock"] = False
                        fallback_kwargs.pop("type_k", None)
                        fallback_kwargs.pop("type_v", None)
                        try:
                            print(f"[Backend] Llama init fallback (type_k/v va mlock siz): {ctx_exc}", flush=True)
                            loaded_llm = llama_cls(**fallback_kwargs)
                            self.active_batch_size = int(cpu_cfg["n_batch"])
                        except Exception:
                            fallback_kwargs["flash_attn"] = False
                            if active_ctx_size > 4096:
                                active_ctx_size = 4096
                                self._set_ctx_size(active_ctx_size)
                                fallback_kwargs["n_ctx"] = active_ctx_size
                            loaded_llm = llama_cls(**fallback_kwargs)
                            self.active_batch_size = int(cpu_cfg["n_batch"])

                # Faqat llama.cpp ning o'z zero-copy in-place KV-Cache (`kv_cache_seq_rm`) qatlamidan foydalanamiz
                # (ortiqcha 256 MB Python LlamaRAMCache nusxalash va kechikishi olib tashlandi).
                # C++ darajasida 0-GIL, 0-lock tezkor to'xtatish (<1ms):
                # Python ctypes.CFUNCTYPE closure ggml har bir tugunida (~540 marta/token) GIL talashib
                # inferensni 15-20x sekinlashtiradi! Shu sabab sof C `libabort_cb.so` funksiyasi orqali
                # faqat `self._c_abort_flag` (volatile int*) o'qiladi — nol GIL, nol sekinlashuv!
                self._cpp_abort_attached = False
                try:
                    import ctypes as _ctypes
                    import subprocess as _subprocess
                    import llama_cpp as _llama_cpp_pkg

                    _lc = getattr(_llama_cpp_pkg, "llama_cpp", _llama_cpp_pkg)
                    _set_abort_cb = getattr(_lc, "llama_set_abort_callback", None)
                    _cb_type = getattr(_lc, "ggml_abort_callback", None)
                    _ctx_ptr = getattr(loaded_llm, "ctx", None)
                    if _ctx_ptr is None and getattr(loaded_llm, "_ctx", None) is not None:
                        _ctx_ptr = getattr(loaded_llm._ctx, "ctx", None)
                    backend_dir = self._get_backend_dir()
                    so_path = os.path.join(backend_dir, "libabort_cb.so")
                    c_path = os.path.join(backend_dir, "abort_cb.c")
                    if not os.path.exists(so_path) and os.path.exists(c_path):
                        _subprocess.run(
                            ["gcc", "-O2", "-shared", "-fPIC", c_path, "-o", so_path],
                            check=True,
                            timeout=10,
                        )
                    if (
                        _set_abort_cb is not None
                        and _cb_type is not None
                        and _ctx_ptr is not None
                        and os.path.exists(so_path)
                    ):
                        self._abort_lib = _ctypes.CDLL(so_path)
                        native_cb_ptr = _ctypes.cast(self._abort_lib.studio_cpp_abort_cb, _cb_type)
                        self._abort_cb_ref = native_cb_ptr
                        flag_ptr = _ctypes.cast(_ctypes.byref(self._c_abort_flag), _ctypes.c_void_p)
                        _set_abort_cb(_ctx_ptr, native_cb_ptr, flag_ptr)
                        self._cpp_abort_attached = True
                        print("[Backend] Native C 0-GIL llama_set_abort_callback ulandi (tezkor to'xtatish faol).", flush=True)
                except Exception as abort_exc:
                    print(f"[Backend] Native C abort_cb ulanmadi (64-token fallback eval faol): {abort_exc}", flush=True)

                # llama.cpp'ning o'z C++ zero-copy `kv_cache_seq_rm` prefiks keshidan foydalanamiz.
                # C++ abort callback ulangan bo'lsa, to'liq `n_ubatch` (512) o'lchamli AVX2 GEMM bilan
                # prefillni 2.5x-4x tezlashtiramiz (og'irliklar 8 marta emas, 1 marta o'qiladi);
                # callback ulanmagan holatda esa xavfsiz 64-tokenlik fallback bo'lak ishlaydi.
                orig_eval = loaded_llm.eval
                eval_step_sz = (
                    int(cpu_cfg["n_ubatch"])
                    if self._cpp_abort_attached
                    else min(64, int(cpu_cfg["n_ubatch"]))
                )

                def _call_orig_eval_checked(seq):
                    try:
                        orig_eval(seq)
                    except Exception:
                        self.pending_kv_reset = True
                        if hasattr(loaded_llm, "_requires_eval"):
                            loaded_llm._requires_eval = True
                        if self.is_lock_holder_cancelled():
                            raise _LlamaEvalCancelled("cpp abort callback triggered")
                        raise

                def _eval_draft_batch_zero_ram(tok_list: List[int]) -> bool:
                    """
                    Zero-RAM Prompt Lookup draft tekshiruvi: Python `self.scores` massiviga nusxa ko'chirmasdan
                    faqat kichik draft partiyasi (2..16 token) uchun `batch.logits[i]=True` bilan `decode` qiladi.
                    C++ rad etsa, `draft_model=None` qilib 1-tokenlik xavfsiz fallbackga qaytadi.
                    """
                    ctx_obj = getattr(loaded_llm, "_ctx", None)
                    batch_obj = getattr(loaded_llm, "_batch", None)
                    if ctx_obj is None or batch_obj is None:
                        return False
                    n_past = int(getattr(loaded_llm, "n_tokens", 0))
                    n_toks = len(tok_list)
                    try:
                        ctx_obj.kv_cache_seq_rm(-1, n_past, -1)
                        batch_obj.set_batch(batch=tok_list, n_past=n_past, logits_all=True)
                        ctx_obj.decode(batch_obj)
                        loaded_llm.input_ids[n_past : n_past + n_toks] = tok_list
                        loaded_llm.n_tokens = n_past + n_toks
                        loaded_llm._requires_eval = False
                        return True
                    except Exception as lookup_exc:
                        if self.is_lock_holder_cancelled():
                            self.pending_kv_reset = True
                            if hasattr(loaded_llm, "_requires_eval"):
                                loaded_llm._requires_eval = True
                            raise _LlamaEvalCancelled("cpp abort callback triggered")
                        # Avtomatik fallback: agar C++ backend multi-token draftni qo'llab-quvvatlamasa,
                        # prompt lookup'ni o'chirib, KV-keshni tiklab oddiy 1-tokenlik decode'ga o'tamiz.
                        print(f"[Backend] Prompt Lookup avtomatik fallback (oddiy decode): {lookup_exc}", flush=True)
                        loaded_llm.draft_model = None
                        loaded_llm._safe_prompt_lookup_eval = False
                        self.prompt_lookup_enabled = False
                        try:
                            ctx_obj.kv_cache_seq_rm(-1, n_past, -1)
                        except Exception:
                            pass
                        _call_orig_eval_checked(tok_list[:1])
                        return True

                def _preemptible_eval(tokens_seq):
                    seq_len = len(tokens_seq)
                    if seq_len <= 1:
                        if self.is_lock_holder_cancelled():
                            raise _LlamaEvalCancelled("decode preempted")
                        _call_orig_eval_checked(tokens_seq)
                        return
                    if (
                        getattr(loaded_llm, "draft_model", None) is not None
                        and getattr(loaded_llm, "_safe_prompt_lookup_eval", False)
                        and 1 < seq_len <= max_outputs
                    ):
                        if self.is_lock_holder_cancelled():
                            raise _LlamaEvalCancelled("draft eval preempted")
                        if _eval_draft_batch_zero_ram(list(tokens_seq)):
                            return
                    if seq_len <= eval_step_sz:
                        if self.is_lock_holder_cancelled():
                            raise _LlamaEvalCancelled("eval preempted")
                        _call_orig_eval_checked(tokens_seq)
                        return
                    tok_list = list(tokens_seq)
                    for idx_c in range(0, len(tok_list), eval_step_sz):
                        if self.is_lock_holder_cancelled():
                            raise _LlamaEvalCancelled("eval preempted")
                        _call_orig_eval_checked(tok_list[idx_c : idx_c + eval_step_sz])

                loaded_llm.eval = _preemptible_eval
                ctx_params_obj = getattr(loaded_llm, "context_params", None)
                ctx_outputs_per_seq = (
                    int(getattr(ctx_params_obj, "n_outputs_max_per_seq", 1))
                    if ctx_params_obj is not None and hasattr(ctx_params_obj, "n_outputs_max_per_seq")
                    else 1
                )
                loaded_llm._safe_prompt_lookup_eval = bool(
                    (ctx_outputs_per_seq == 0 or ctx_outputs_per_seq >= 2)
                    and hasattr(loaded_llm, "_ctx")
                    and hasattr(loaded_llm, "_batch")
                )
                self.llm = loaded_llm
                if self.prompt_lookup_decoder is None:
                    self.prompt_lookup_decoder = create_prompt_lookup_decoder(
                        max_ngram_size=ngram_min,
                        num_pred_tokens=draft_tokens,
                    )
                if can_use_prompt_lookup_on_llm(loaded_llm) and self.prompt_lookup_decoder is not None:
                    print(
                        f"[Backend] Prompt Lookup Decoding (--lookup-ngram-min {ngram_min}, "
                        f"draft={draft_tokens}, zero-RAM) faol loyiha tahriri (workspace_edit) uchun tayyor.",
                        flush=True,
                    )
                else:
                    print("[Backend] Prompt Lookup fallback: standart KV-kesh decode rejimi faol.", flush=True)
                # 7-BOSQICH: Boshlang'ich holatda va warmup paytida draft_model o'chiq turadi;
                # faqat faol loyiha faylini tahrirlash (`workspace_edit`) so'rovida dinamik yoqiladi.
                self.set_speculative_decoding(False)
                self.loaded_model_path = resolved_path
                self.status = "ready"
                return self.llm
            except Exception as exc:
                self.is_downloading = False
                self.status = "error"
                self.error_msg = str(exc)
                raise

    def prewarm_system_prefix(self, system_prompt_text: str) -> bool:
        """
        Server ishga tushgandan so'ng fonda statik system prompt (+ yaxlit profil) prefiksini
        KV-keshga 1 marta oldindan yuklaydi (0 ta generatsiya tokeni).
        Lock egasi sifatida ro'yxatdan o'tadi va 128-tokenlik bo'laklarda ishlaydi — agar
        foydalanuvchi yangi xabar yuborsa darhol to'xtab lockni bo'shatadi ('Tizim band' bermaydi!).
        """
        if self.llm is None or not system_prompt_text.strip():
            return False
        acquired = self.inference_lock.acquire(blocking=False)
        if not acquired:
            return False
        prewarm_sid = "__prewarm__"
        prewarm_req_id, prewarm_epoch = self.start_session_request(prewarm_sid)
        self.set_lock_holder(prewarm_sid, prewarm_req_id, prewarm_epoch)
        try:
            self.set_speculative_decoding(False)
            prefix_str = f"<|im_start|>system\n{system_prompt_text}<|im_end|>\n"
            add_bos = bool(getattr(self.llm, "_model", None) and self.llm._model.add_bos_token())
            tokens = self.llm.tokenize(prefix_str.encode("utf-8"), add_bos=add_bos, special=True)
            if tokens and len(tokens) < (self._get_ctx_size() - 512):
                self.llm.reset()
                chunk_sz = 256 if self._cpp_abort_attached else 64
                for idx_p in range(0, len(tokens), chunk_sz):
                    if self.is_lock_holder_cancelled():
                        if hasattr(self.llm, "reset"):
                            self.llm.reset()
                        return False
                    self.llm.eval(tokens[idx_p : idx_p + chunk_sz])
                if hasattr(self.llm, "_requires_eval"):
                    self.llm._requires_eval = True
                self.cache_dirty = True
                return True
            return False
        except (_LlamaEvalCancelled, Exception):
            self.pending_kv_reset = True
            try:
                if hasattr(self.llm, "reset"):
                    self.llm.reset()
            except Exception:
                pass
            return False
        finally:
            self.clear_lock_holder()
            self.inference_lock.release()

    def reset_kv_slot_after_system_prompt(
        self,
        system_prompt_text: str = "",
        *,
        lock_already_held: bool = False,
    ) -> bool:
        """
        5.1-PATCH (`chat_id` va `llama.cpp` slot himoyasi):
        Boshqa `chat_id` ga o'tilganda yoki aktiv chat o'chirilganda `llama.cpp` KV-Cache
        slotining `System Prompt` dan keyingi qismini tozalaydi (`System Prompt` prefiksi saqlanadi).
        C++ ma'lumot poygasini (segfault) oldini olish uchun `inference_lock` ni tekshiradi;
        agar lock boshqa generatsiyada band bo'lsa, darhol C++ obyektiga tegmasdan
        `pending_kv_reset=True` qo'yadi.
        """
        self.slot_reset_after_sys_count += 1
        if self.llm is None:
            self.cache_dirty = False
            self.pending_kv_reset = False
            return True

        acquired = False
        if not lock_already_held:
            acquired = self.inference_lock.acquire(blocking=True, timeout=0.15)
            if not acquired:
                self.pending_kv_reset = True
                self.cache_dirty = True
                return False

        try:
            sys_txt = (system_prompt_text or self._get_default_system_prompt()).strip()
            prefix_str = f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            trimmed_partial = False
            try:
                if hasattr(self.llm, "tokenize"):
                    add_bos = bool(getattr(self.llm, "_model", None) and self.llm._model.add_bos_token())
                    sys_tokens = self.llm.tokenize(prefix_str.encode("utf-8"), add_bos=add_bos, special=True)
                    sys_len = len(sys_tokens) if sys_tokens else 0
                else:
                    sys_len = 0

                ctx_obj = getattr(self.llm, "_ctx", None)
                if ctx_obj is not None and hasattr(ctx_obj, "kv_cache_seq_rm") and sys_len > 0:
                    ctx_obj.kv_cache_seq_rm(0, sys_len, -1)
                    cur_n = int(getattr(self.llm, "n_tokens", 0) or 0)
                    if cur_n > sys_len:
                        self.llm.n_tokens = sys_len
                    trimmed_partial = True
            except Exception:
                trimmed_partial = False

            if not trimmed_partial:
                try:
                    if hasattr(self.llm, "reset"):
                        self.llm.reset()
                except Exception:
                    self.pending_kv_reset = True

            if hasattr(self.llm, "_requires_eval"):
                self.llm._requires_eval = True
            self.cache_dirty = False
            self.pending_kv_reset = False
            return True
        finally:
            if acquired:
                self.inference_lock.release()

    def ensure_chat_slot_isolation(
        self,
        session_id: str,
        system_prompt_text: str = "",
        *,
        lock_already_held: bool = False,
    ) -> bool:
        """
        5.1-PATCH: `last_slot_chat_id` ni kuzatadi. Agar joriy `session_id` (`chat_id`)
        oldingi `last_slot_chat_id` dan farq qilsa, `llama.cpp` KV-Cache slotining
        `System Prompt` dan keyingi qismini darhol tozalaydi.
        """
        sid = (session_id or "default_session").strip() or "default_session"
        prev_sid = self.last_slot_chat_id
        self.last_slot_chat_id = sid
        if prev_sid is not None and prev_sid != sid:
            return self.reset_kv_slot_after_system_prompt(
                system_prompt_text,
                lock_already_held=lock_already_held,
            )
        return False

    def reload_model_background(self) -> bool:
        """
        Sozlamalarda `model_path` o'zgartirilganda joriy generatsiyani xavfsiz to'xtatib,
        eski C++ `Llama` obyektini bo'shatadi va yangi modelni fonda qayta yuklaydi.
        """
        self.cancel_current()

        def _worker() -> None:
            acquired = self.inference_lock.acquire(timeout=15.0)
            if not acquired:
                print("[Backend] Modelni qayta yuklash bekor qilindi: faol inference hali tugamadi.", flush=True)
                with self.lock:
                    if self.llm is not None:
                        self.status = "ready"
                    self.error_msg = "Faol generatsiya tugamadi; iltimos to'xtatib qayta urinib ko'ring."
                return
            try:
                with self.lock:
                    self.llm = None
                    self.loaded_model_path = None
                    self.last_slot_chat_id = None
                    self.cache_dirty = False
                    self.pending_kv_reset = False
                    self.status = "loading"
                    self.error_msg = None
                gc.collect()
            finally:
                self.inference_lock.release()
            try:
                self.ensure_loaded()
            except Exception as exc:
                print(f"[Backend] Modelni qayta yuklashda xatolik: {exc}", flush=True)

        threading.Thread(target=_worker, daemon=True, name="llama-model-reload").start()
        return True

    def purge_session_state_and_kv_cache(self, session_id: str, system_prompt_text: str = "") -> Dict[str, Any]:
        """
        5.1-PATCH (0 Qoldiq Kafolati + Slot Himoyasi):
        Berilgan chat_id (session_id) ga tegishli Python xotirasidagi barcha so'rov holatlari,
        buferlar va vaqtinchalik ID larni tozalaydi hamda `last_slot_chat_id` va llama.cpp
        KV-Cache slotining `System Prompt` dan keyingi qismini xavfsiz (lock ostida) tozalaydi.
        """
        sid = (session_id or "").strip()
        was_active_slot = (self.last_slot_chat_id == sid) or (self.last_slot_chat_id is not None)
        if self.last_slot_chat_id == sid:
            self.last_slot_chat_id = None
        with self._state_lock:
            if sid:
                if self._holder_sid == sid:
                    self.session_request_ids[sid] = self.session_request_ids.get(sid, 0) + 1
                    self._sync_c_abort_flag_locked()
                old_cid = self.session_client_req_ids.pop(sid, None)
                self.session_request_ids.pop(sid, None)
                if old_cid:
                    self._cancelled_client_req_ids.pop(old_cid, None)
                    if self.current_client_request_id == old_cid:
                        self.current_client_request_id = None

        slot_cleaned = self.reset_kv_slot_after_system_prompt(system_prompt_text) if was_active_slot else True
        kv_cleared = self.clear_kv_cache_safe(force=True) or slot_cleaned
        if self.llm is not None:
            ram_cache = getattr(self.llm, "_cache", None)
            if ram_cache is not None and hasattr(ram_cache, "cache_state"):
                ram_locked = self.inference_lock.acquire(blocking=False)
                if ram_locked:
                    try:
                        ram_cache.cache_state.clear()
                    except Exception:
                        pass
                    finally:
                        self.inference_lock.release()
                else:
                    self.pending_kv_reset = True
            if system_prompt_text and not self.inference_lock.locked():
                try:
                    self.prewarm_system_prefix(system_prompt_text)
                except Exception:
                    pass

        return {
            "session_state_cleared": sid not in self.session_request_ids and sid not in self.session_client_req_ids,
            "kv_cache_reset": kv_cleared,
            "slot_cleaned_after_system_prompt": slot_cleaned,
            "last_slot_chat_id": self.last_slot_chat_id,
        }
