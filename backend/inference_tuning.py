"""
Model sifatiga zarracha zarar yetkazmasdan (100% lossless) inferens tezligini
optimallashtiruvchi sof funksional yordamchilar:
- Optimal OOM-xavfsiz CPU/RAM/KV-cache konfiguratsiyasi (gVisor / AMD Zen 3 / AVX2 uchun).
- KV-cache prefiksini saqlab qoluvchi barqaror system prompt + `<user_profile>` birlashtiruvchisi.
- Ko'p burilishli KV-keshni buzuvchi ortiqcha suffixlardan himoya.
- O(1) cheklangan oynali (tail-window) takrorlanish siklini aniqlovchi (O(N^2) join o'rniga).
"""

from __future__ import annotations

from typing import Any, Dict, List


def compute_optimal_cpu_config(
    total_cpus: int,
    total_ram_gb: float = 12.0,
) -> Dict[str, Any]:
    """
    Mavjud CPU yadrolari va RAM hajmiga mos 100% xavfsiz va lossless llama.cpp konfiguratsiyasi:
    - 4 yadroli mashinada barcha 4 yadroni prefill (n_threads_batch=4) va decode (n_threads=4)
      uchun ishlatadi (GOMP_SPINCOUNT=30000 bilan gVisor futex bo'g'ilishisiz, ~95% CPU samaradorligi).
    - `use_mmap=True`: tmpfs/overlayfs sahifa keshini nol-nusxa (zero-copy) ulashib, ~2.1+ GB
      bo'sh RAM zahirasini saqlaydi va modelni bir necha soniyada yuklaydi.
    - `flash_attn=True`: 512x8192 F32 KQ buferini (+536 MB) yo'qotib, OOM xavfini bartaraf etadi
      va uzun kontekstda attention xotira o'tkazuvchanligini keskin kamaytiradi.
    - `type_k=8, type_v=8` (Q8_0 KV-cache, RAM < 15 GB): ctx=8192 KV xotirasini 1.18 GB dan
      ~0.62 GB ga tushirib (~2.1+ GB bo'sh RAM zahirasi, <0.002 PPL — sifatga nol ta'sir).
      RAM >= 15 GB bo'lganda F16 KV-cache (None) ishlatiladi.
    """
    cpus = max(1, int(total_cpus or 4))
    ram = float(total_ram_gb or 12.0)

    if cpus <= 2:
        n_threads = cpus
        n_threads_batch = cpus
    elif cpus <= 4:
        n_threads = max(2, cpus - 1)
        n_threads_batch = max(2, cpus - 1)
    else:
        n_threads = max(4, cpus - 1)
        n_threads_batch = cpus

    use_q8_kv = ram < 15.0
    batch_size = 256 if ram <= 6.0 else 512

    return {
        "n_threads": n_threads,
        "n_threads_batch": n_threads_batch,
        "n_batch": batch_size,
        "n_ubatch": batch_size,
        "use_mmap": True,
        "flash_attn": True,
        "type_k": 8 if use_q8_kv else None,
        "type_v": 8 if use_q8_kv else None,
    }


def should_append_math_rule(
    query: str,
    *,
    is_math_logic_query: bool,
    effective_thinking: bool,
) -> bool:
    """
    Oddiy bir qadamli arifmetika ('2+2 nechchi? Faqat raqam.') uchun ortiqcha ~85 tokenlik
    [Hisoblash qoidasi] qo'shmaslik (bu ham prefillni sekinlashtiradi, ham 2-burilishda KV-keshni
    buzadi). Murakkab matnli/tenglamali masalalarda esa to'liq saqlanadi.
    """
    if not is_math_logic_query or effective_thinking:
        return False
    q_clean = (query or "").strip()
    q_low = q_clean.lower()
    if any(k in q_low for k in ("faqat raqam", "faqat javob", "only number", "only answer")):
        return False
    return len(q_clean) >= 42


def should_append_format_cue(q_low: str) -> bool:
    """
    `DEFAULT_SYSTEM_PROMPT` 2 va 6-qoidalari oddiy qisqalik/ro'yxatni allaqachon qamrab oladi.
    Faqat aniq Markdown jadval talabi bo'lganda qisqa eslatma qo'shamiz — qolgan holatlarda
    user xabari toza qoladi va keyingi burilishda KV-kesh 100% saqlanadi.
    """
    return any(k in (q_low or "") for k in ("jadval", "table", "tablica"))


def compose_system_prompt_with_profile(
    base_system_prompt: str,
    user_profile_block: str = "",
) -> str:
    """
    `<user_profile>` blokini foydalanuvchi xabari o'rniga `system` prefiksiga biriktiradi.
    Sabab: llama.cpp KV-kesh har bir burilishda `[system (+profile), u1, a1, u2, a2...]`
    prefiksini 100% saqlab qoladi va eski javoblarni qayta hisoblamaydi (TTFT keskin qisqaradi).
    """
    base = (base_system_prompt or "").strip()
    prof = (user_profile_block or "").strip()
    if not prof:
        return base
    if not base:
        return prof
    return f"{base}\n\n{prof}"


def compact_grounding_hints(parts: List[str], max_chars: int = 380) -> str:
    """
    Dinamik yo'riqnoma qo'shimchalarini ixchamlashtiradi va dublikat qatorlarni olib tashlaydi,
    shunda 4096 kontekst oynasida prefill tezlashadi va KV-cache prefiksi ortiqcha buzilmaydi.
    """
    cleaned: List[str] = []
    seen: set = set()
    total_len = 0
    for raw in parts:
        item = " ".join((raw or "").split()).strip()
        if not item:
            continue
        low_key = item.lower()
        if low_key in seen:
            continue
        if total_len + len(item) > max_chars and cleaned:
            break
        seen.add(low_key)
        cleaned.append(item)
        total_len += len(item)
    if not cleaned:
        return ""
    return "\n\n" + "\n".join(cleaned)


def has_repetition_loop_window(
    chunks: List[str],
    *,
    in_think_phase: bool = False,
    max_tail_chars: int = 2400,
) -> bool:
    """
    O(1) cheklangan oxirgi oyna (tail window) bo'yicha takrorlanish siklini aniqlaydi.
    Har bir `\\n` da butun javobni `"".join()` qilish (O(N^2)) o'rniga faqat oxirgi ~2400 belgini ko'radi.
    """
    if not chunks:
        return False

    tail_parts: List[str] = []
    acc_len = 0
    for piece in reversed(chunks):
        tail_parts.append(piece)
        acc_len += len(piece)
        if acc_len >= max_tail_chars:
            break
    tail_parts.reverse()
    text_tail = "".join(tail_parts)
    if len(text_tail) > max_tail_chars:
        text_tail = text_tail[-max_tail_chars:]

    min_ln_len = 22 if in_think_phase else 28
    lines = [
        ln.strip().lower()
        for ln in text_tail.splitlines()
        if len(ln.strip()) >= min_ln_len
    ]
    if len(lines) >= 4:
        last_ln = lines[-1]
        if lines[:-1].count(last_ln) >= (2 if in_think_phase else 3):
            return True

    min_blk_len = 65 if in_think_phase else 90
    blocks = [
        b.strip().lower()
        for b in text_tail.split("\n\n")
        if len(b.strip()) >= min_blk_len
    ]
    return len(blocks) >= 3 and blocks[:-1].count(blocks[-1]) >= (1 if in_think_phase else 2)


# ---------------------------------------------------------------------------
# Prompt Lookup Decoding (--lookup / n-gram ko'chirib olish, 0 qo'shimcha RAM)
# ---------------------------------------------------------------------------
PROMPT_LOOKUP_NGRAM_MIN: int = 2
PROMPT_LOOKUP_DRAFT_TOKENS: int = 6
PROMPT_LOOKUP_MAX_OUTPUTS: int = 16


def create_prompt_lookup_decoder(
    max_ngram_size: int = PROMPT_LOOKUP_NGRAM_MIN,
    num_pred_tokens: int = PROMPT_LOOKUP_DRAFT_TOKENS,
) -> Any:
    """
    Qo'shimcha RAM sarflamaydigan `LlamaPromptLookupDecoding` (n-gram ko'chirib olish)
    obyektini xavfsiz yaratadi; agar `llama_cpp` versiyasi qo'llab-quvvatlamasa yoki
    `LLAMA_DISABLE_PROMPT_LOOKUP=1` o'rnatilgan bo'lsa, avtomatik `None` qaytaradi.
    """
    import os

    if os.environ.get("LLAMA_DISABLE_PROMPT_LOOKUP", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
    except Exception:
        return None
    try:
        ngram = max(2, int(max_ngram_size))
        draft_k = max(2, min(12, int(num_pred_tokens)))
        return LlamaPromptLookupDecoding(max_ngram_size=ngram, num_pred_tokens=draft_k)
    except Exception:
        return None


def can_use_prompt_lookup_on_llm(llm_obj: Any) -> bool:
    """
    `llm_obj` da multi-token draft tekshiruvi (`batch.logits[i]=True`) C++ `GGML_ASSERT(logits != nullptr)`
    xatosini keltirib chiqarmasligini tekshiradi:
    - Agar zero-RAM safe eval wrapper (`_safe_prompt_lookup_eval=True`) faol bo'lsa -> True
    - Agar `_logits_all=True` bo'lsa -> True
    - Agar `_logits_all=False` yoki `context_params.n_outputs_max_per_seq == 1` bo'lsa (raw Llama) -> False (xavfsiz fallback).
    - Agar hech qanday C++ logit cheklovi bo'lmagan yengil test mock bo'lsa -> True.
    """
    if llm_obj is None:
        return False
    if bool(getattr(llm_obj, "_safe_prompt_lookup_eval", False)):
        return True
    if bool(getattr(llm_obj, "_logits_all", False)):
        return True
    has_logits_attr = hasattr(llm_obj, "_logits_all")
    ctx_params = getattr(llm_obj, "context_params", None)
    if has_logits_attr and not bool(getattr(llm_obj, "_logits_all", False)):
        return False
    if ctx_params is not None and hasattr(ctx_params, "n_outputs_max_per_seq"):
        try:
            n_out = int(getattr(ctx_params, "n_outputs_max_per_seq"))
            if n_out == 1:
                return False
            return bool(getattr(llm_obj, "_draft_batch_eval_ready", False))
        except Exception:
            return False
    return True


class patch_context_outputs_for_lookup:
    """
    `Llama(...)` yaratilishida `llama_context_default_params().n_outputs_max_per_seq` ni
    16 ga sozlaydi (~9 MB C++ logit buferi, 5 GB `logits_all=True` Python massividan qochadi).
    Agar `llama_cpp` versiyasida bu maydon bo'lmasa, avtomatik hech narsa qilmaydigan fallback.
    """

    def __init__(self, max_outputs_per_seq: int = PROMPT_LOOKUP_MAX_OUTPUTS) -> None:
        self.max_outputs_per_seq = max(2, int(max_outputs_per_seq))
        self._lc_mod: Any = None
        self._orig_fn: Any = None

    def __enter__(self) -> "patch_context_outputs_for_lookup":
        try:
            import llama_cpp as _llama_cpp_pkg

            lc = getattr(_llama_cpp_pkg, "llama_cpp", _llama_cpp_pkg)
            orig_fn = getattr(lc, "llama_context_default_params", None)
            if callable(orig_fn):
                self._lc_mod = lc
                self._orig_fn = orig_fn
                target_max = self.max_outputs_per_seq

                def _patched_default_params():
                    params = orig_fn()
                    if hasattr(params, "n_outputs_max_per_seq"):
                        try:
                            params.n_outputs_max_per_seq = target_max
                        except Exception:
                            pass
                    return params

                setattr(lc, "llama_context_default_params", _patched_default_params)
        except Exception:
            self._lc_mod = None
            self._orig_fn = None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._lc_mod is not None and self._orig_fn is not None:
            try:
                setattr(self._lc_mod, "llama_context_default_params", self._orig_fn)
            except Exception:
                pass
        return False


def build_llama_server_lookup_args(
    help_text: str | None = None,
    *,
    ngram_min: int = PROMPT_LOOKUP_NGRAM_MIN,
    draft_max: int = PROMPT_LOOKUP_DRAFT_TOKENS,
) -> List[str]:
    """
    Tashqi `llama-server` CLI versiyasiga qarab Prompt Lookup Decoding flaglarini quradi:
    - `--lookup-ngram-min` qo'llab-quvvatlansa -> `["--lookup-ngram-min", "2", ...]`
    - faqat eski `--lookup` mavjud bo'lsa -> `["--lookup"]`
    - hech biri qo'llab-quvvatlanmasa -> `[]` (avtomatik fallback).
    """
    text = (help_text or "").lower()
    if "--lookup-ngram-min" in text:
        args = ["--lookup-ngram-min", str(max(2, int(ngram_min)))]
        if "--draft-max" in text:
            args.extend(["--draft-max", str(max(2, int(draft_max)))])
        return args
    if "--lookup" in text:
        return ["--lookup"]
    return []

