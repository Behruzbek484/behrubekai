"""
Oflayn Rasmdan Matn O'qish (Image-to-Text / OCR) Moduli.

Xususiyatlari:
- 100% oflayn va tez CPU ishlashi: `rapidocr-onnxruntime` + `Pillow` (tarmoqqa chiqmaydi).
- Qat'iy xavfsizlik tekshiruvlari:
  * Sehrli baytlar (magic bytes) orqali faqat haqiqiy PNG/JPEG/WEBP/BMP/GIF qabul qilinadi
    (SVG/HTML/skript/soxta MIME fayllar darhol rad etiladi).
  * 6 MB hajm limiti va 16 megapiksel (decompression bomb) himoyasi piksel dekodlashdan OLDIN ishlaydi.
  * Ajratib olingan matndagi prompt-injection teglari (`<web_context>`, `<tool_call>`, `<|...|>`) tozalanadi.
- Lazy-loaded thread-safe singleton: server yuklanganda RAM egallamaydi, faqat OCR chaqirilganda ishga tushadi.
"""

from __future__ import annotations

import base64
import io
import re
import threading
import time
from email.parser import BytesParser
from email.policy import default as _email_default
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_OCR_IMAGE_BYTES = 6 * 1024 * 1024  # 6 MB
MAX_OCR_IMAGE_PIXELS = 16_000_000  # 16 MP decompression-bomb himoyasi
MAX_OCR_IMAGE_DIM = 8000
OCR_INFERENCE_MAX_DIM = 2200
MAX_OCR_CHAT_IMAGES = 3
MAX_OCR_TEXT_CHARS = 3500
MAX_OCR_PROMPT_CHARS = 1400

_OCR_ENGINE_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_OCR_ENGINE_ERROR: Optional[str] = None

_DATA_URL_RE = re.compile(r"^\s*data:(image/[a-zA-Z0-9.+\-]+);base64,([\s\S]+)$", re.IGNORECASE)
_INJECTION_TAG_RE = re.compile(
    r"</?(?:web_context|session_search_notes|conversation_memory|image_text|ocr_text|"
    r"system|assistant|user|think|tool|tool_call|tool_response|file|chat_memory|context)\b[^>]*>",
    re.IGNORECASE,
)


def detect_image_format_by_magic(raw_bytes: bytes) -> Optional[str]:
    """
    Fayl kengaytmasi yoki MIME sarlavhasiga emas, faqat haqiqiy sehrli baytlarga (magic bytes)
    qarab ruxsat etilgan rastr rasm formatini aniqlaydi. SVG/HTML/XML/PDF/EXE qat'iyan rad etiladi.
    """
    if not raw_bytes or len(raw_bytes) < 12:
        return None
    head = raw_bytes[:32]
    # Matn/HTML/SVG poliglotlarini erta rad etish
    stripped_head = head.lstrip()
    if stripped_head.startswith((b"<", b"<?xml", b"<!DOCTYPE", b"<svg", b"<html", b"#!/")):
        return None
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head.startswith(b"BM"):
        return "bmp"
    return None


def sanitize_ocr_text(text: str, max_chars: int = MAX_OCR_TEXT_CHARS) -> str:
    """OCR natijasidan tizim/prompt-injection teglarini tozalaydi va o'lchamini cheklaydi."""
    if not text:
        return ""
    cleaned = re.sub(r"<\|[^|>]{1,40}\|>", " ", str(text))
    cleaned = _INJECTION_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\x00", "")
    # Qator tuzilmasini (ayniqsa kod skrinshotlarida) saqlab qolamiz, ortiqcha bo'sh qatorlarni siqamiz
    lines = [ln.rstrip() for ln in cleaned.splitlines()]
    compact = "\n".join(lines)
    compact = re.sub(r"\n{3,}", "\n\n", compact).strip()
    if len(compact) > max_chars:
        compact = compact[:max_chars].rstrip() + "\n..."
    return compact


def decode_base64_image(raw_b64: str) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Oddiy base64 yoki `data:image/...;base64,...` satrini xavfsiz dekodlaydi.
    Dekodlashdan OLDIN hajm chegarasini tekshiradi.
    """
    val = (raw_b64 or "").strip()
    if not val:
        return None, "Rasm ma'lumoti bo'sh."
    m = _DATA_URL_RE.match(val)
    if m:
        mime = (m.group(1) or "").lower()
        if "svg" in mime:
            return None, "SVG formati xavfsizlik sababli qabul qilinmaydi; PNG/JPEG/WEBP yuboring."
        val = (m.group(2) or "").strip()
    # Base64 uzunligi bo'yicha erta cheklash (~1.37x raw bytes)
    max_b64_len = int(MAX_OCR_IMAGE_BYTES * 1.42) + 256
    if len(val) > max_b64_len:
        return None, f"Rasm hajmi {MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB limitidan oshdi."
    compact_b64 = re.sub(r"\s+", "", val)
    try:
        raw_bytes = base64.b64decode(compact_b64, validate=True)
    except Exception:
        return None, "Rasm base64 formati yaroqsiz."
    if not raw_bytes:
        return None, "Rasm fayli bo'sh."
    if len(raw_bytes) > MAX_OCR_IMAGE_BYTES:
        return None, f"Rasm hajmi {MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB limitidan oshdi."
    return raw_bytes, None


def parse_ocr_multipart(raw_body: bytes, content_type: str) -> Dict[str, Any]:
    """
    `python-multipart` talab qilmasdan stdlib `email.parser` orqali
    `multipart/form-data` ichidan rasm fayli va maydonlarini xavfsiz ajratib oladi.
    """
    header_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8", errors="ignore")
    msg = BytesParser(policy=_email_default).parsebytes(header_blob + raw_body)
    result: Dict[str, Any] = {"file_bytes": None, "filename": "", "mode": "auto"}
    if not msg.is_multipart():
        return result
    for part in msg.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = (part.get_param("name", header="content-disposition") or "").strip().lower()
        filename = (part.get_filename() or "").strip()
        payload = part.get_payload(decode=True) or b""
        if filename or name in ("file", "image"):
            if result["file_bytes"] is None and payload:
                result["file_bytes"] = payload
                result["filename"] = filename or "image.png"
        elif name == "mode":
            result["mode"] = payload.decode("utf-8", errors="ignore").strip().lower() or "auto"
    return result


def is_ocr_available() -> Dict[str, Any]:
    """OCR kutubxonalari mavjudligini (modelni yuklamasdan) tez tekshiradi."""
    try:
        import PIL  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
        return {"available": True, "engine": "rapidocr-onnxruntime", "offline": True}
    except Exception as exc:
        return {"available": False, "engine": "none", "offline": True, "reason": str(exc)[:180]}


def _get_ocr_engine() -> Tuple[Any, Optional[str]]:
    global _OCR_ENGINE, _OCR_ENGINE_ERROR
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE, None
    with _OCR_ENGINE_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE, None
        try:
            from rapidocr_onnxruntime import RapidOCR
            _OCR_ENGINE = RapidOCR()
            _OCR_ENGINE_ERROR = None
            return _OCR_ENGINE, None
        except Exception as exc:
            _OCR_ENGINE_ERROR = str(exc)[:240]
            return None, _OCR_ENGINE_ERROR


def _prepare_image_for_ocr(raw_bytes: bytes, mode: str = "auto") -> Tuple[Any, int, int, str, Optional[str]]:
    """
    Rasmni xavfsiz ochadi (magic bytes + decompression bomb himoyasi), EXIF ni olib tashlaydi,
    o'lchamni optimallashtiradi va OCR uchun tayyor numpy RGB massivini qaytaradi.
    """
    if not raw_bytes:
        return None, 0, 0, "", "Rasm fayli bo'sh."
    if len(raw_bytes) > MAX_OCR_IMAGE_BYTES:
        return None, 0, 0, "", f"Rasm hajmi {MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB limitidan oshdi."

    detected_fmt = detect_image_format_by_magic(raw_bytes)
    if not detected_fmt:
        return None, 0, 0, "", "Faqat haqiqiy PNG, JPEG, WEBP, BMP yoki GIF rasmlar qabul qilinadi."

    try:
        import numpy as np
        from PIL import Image, ImageEnhance, ImageOps
    except Exception as exc:
        return None, 0, 0, detected_fmt, f"Rasm ishlovchi kutubxona (Pillow/NumPy) topilmadi: {exc}"

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_OCR_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None, 0, 0, detected_fmt, "Rasm o'lchamlari yaroqsiz."
            if w > MAX_OCR_IMAGE_DIM or h > MAX_OCR_IMAGE_DIM or (w * h) > MAX_OCR_IMAGE_PIXELS:
                return (
                    None,
                    w,
                    h,
                    detected_fmt,
                    f"Rasm piksel o'lchami ruxsat etilgan limitdan oshdi ({w}x{h}).",
                )
            # EXIF orientatsiyasini qo'llab, toza RGB ga o'tkazamiz (barcha EXIF/metadata olib tashlanadi)
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            orig_w, orig_h = rgb_img.size

            # Juda katta rasmlarni tez CPU OCR uchun proporsional kichraytiramiz
            max_side = max(orig_w, orig_h)
            if max_side > OCR_INFERENCE_MAX_DIM:
                scale = OCR_INFERENCE_MAX_DIM / float(max_side)
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
                rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            elif max_side < 320:
                # Juda kichik skrinshotlarni 2x kattalashtirish OCR aniqligini keskin oshiradi
                scale = min(2.0, 640.0 / float(max(1, max_side)))
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
                rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.BICUBIC)

            mode_clean = (mode or "auto").strip().lower()
            if mode_clean == "code":
                # Qorong'u IDE skrinshotlarida kontrast va aniqlikni yumshoq kuchaytirish
                rgb_img = ImageEnhance.Contrast(rgb_img).enhance(1.22)
                rgb_img = ImageEnhance.Sharpness(rgb_img).enhance(1.3)
            elif mode_clean == "document":
                rgb_img = ImageEnhance.Contrast(rgb_img).enhance(1.15)

            arr = np.asarray(rgb_img)
            return arr, orig_w, orig_h, detected_fmt, None
    except Image.DecompressionBombError:
        return None, 0, 0, detected_fmt, "Rasm o'lchami xavfsizlik chegarasidan oshdi (decompression bomb himoyasi)."
    except Exception as exc:
        return None, 0, 0, detected_fmt, f"Rasmni ochib bo'lmadi: {str(exc)[:180]}"
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels


def _order_ocr_lines_reading_order(raw_result: Any) -> List[Dict[str, Any]]:
    """
    RapidOCR natijasini (box, text, score) yuqoridan pastga va chapdan o'ngga
    tabiiy o'qish tartibida tartiblaydi hamda bir qatordagi yaqin bo'laklarni birlashtiradi.
    """
    if not raw_result:
        return []
    entries: List[Dict[str, Any]] = []
    for item in raw_result:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        box, txt, score = item[0], item[1], item[2]
        clean_txt = str(txt or "").strip()
        if not clean_txt:
            continue
        try:
            conf = float(score)
        except Exception:
            conf = 0.0
        # Box 4 nuqta: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x_min = min(xs)
            y_min = min(ys)
            y_mid = (min(ys) + max(ys)) / 2.0
            h_box = max(8.0, max(ys) - min(ys))
        except Exception:
            x_min, y_min, y_mid, h_box = 0.0, 0.0, 0.0, 16.0
        entries.append({
            "text": clean_txt,
            "confidence": round(conf, 4),
            "x": x_min,
            "y": y_min,
            "y_mid": y_mid,
            "h": h_box,
        })

    if not entries:
        return []

    entries.sort(key=lambda e: (e["y_mid"], e["x"]))
    grouped_rows: List[List[Dict[str, Any]]] = []
    for ent in entries:
        placed = False
        if grouped_rows:
            last_row = grouped_rows[-1]
            avg_y = sum(r["y_mid"] for r in last_row) / len(last_row)
            avg_h = sum(r["h"] for r in last_row) / len(last_row)
            if abs(ent["y_mid"] - avg_y) <= max(10.0, avg_h * 0.55):
                last_row.append(ent)
                placed = True
        if not placed:
            grouped_rows.append([ent])

    ordered_lines: List[Dict[str, Any]] = []
    for row in grouped_rows:
        row.sort(key=lambda e: e["x"])
        line_text = " ".join(e["text"] for e in row).strip()
        avg_conf = sum(e["confidence"] for e in row) / len(row)
        ordered_lines.append({
            "text": line_text,
            "confidence": round(avg_conf, 4),
        })
    return ordered_lines


def extract_text_from_image_bytes(
    raw_bytes: bytes,
    *,
    filename: str = "",
    mode: str = "auto",
    max_chars: int = MAX_OCR_TEXT_CHARS,
) -> Dict[str, Any]:
    """
    Rasm baytlaridan oflayn matn ajratib oladi.
    Har doim barqaror JSON lug'at qaytaradi: {ok, text, lines, avg_confidence, width, height, format, elapsed_ms, engine, error}.
    """
    t0 = time.perf_counter()
    safe_name = re.sub(r"[^a-zA-Z0-9_.\-]", "_", (filename or "").strip())[:80]

    arr, width, height, fmt, prep_err = _prepare_image_for_ocr(raw_bytes, mode=mode)
    if prep_err or arr is None:
        return {
            "ok": False,
            "text": "",
            "lines": [],
            "line_count": 0,
            "avg_confidence": 0.0,
            "width": width,
            "height": height,
            "format": fmt,
            "filename": safe_name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "engine": "rapidocr-onnxruntime",
            "error": prep_err or "Rasmni qayta ishlab bo'lmadi.",
        }

    engine, eng_err = _get_ocr_engine()
    if eng_err or engine is None:
        return {
            "ok": False,
            "text": "",
            "lines": [],
            "line_count": 0,
            "avg_confidence": 0.0,
            "width": width,
            "height": height,
            "format": fmt,
            "filename": safe_name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "engine": "unavailable",
            "error": f"Oflayn OCR dvigateli mavjud emas: {eng_err}",
        }

    try:
        raw_res, _elapse = engine(arr)
        ordered_lines = _order_ocr_lines_reading_order(raw_res)
        joined = "\n".join(ln["text"] for ln in ordered_lines)
        clean_text = sanitize_ocr_text(joined, max_chars=max_chars)
        avg_conf = (
            round(sum(ln["confidence"] for ln in ordered_lines) / len(ordered_lines), 4)
            if ordered_lines
            else 0.0
        )
        return {
            "ok": True,
            "text": clean_text,
            "lines": [
                {"text": sanitize_ocr_text(ln["text"], max_chars=400), "confidence": ln["confidence"]}
                for ln in ordered_lines[:150]
            ],
            "line_count": len(ordered_lines),
            "avg_confidence": avg_conf,
            "width": width,
            "height": height,
            "format": fmt,
            "filename": safe_name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "engine": "rapidocr-onnxruntime",
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "lines": [],
            "line_count": 0,
            "avg_confidence": 0.0,
            "width": width,
            "height": height,
            "format": fmt,
            "filename": safe_name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "engine": "rapidocr-onnxruntime",
            "error": f"OCR tahlil xatosi: {str(exc)[:200]}",
        }


def extract_text_from_base64(
    raw_b64: str,
    *,
    filename: str = "",
    mode: str = "auto",
    max_chars: int = MAX_OCR_TEXT_CHARS,
) -> Dict[str, Any]:
    raw_bytes, err = decode_base64_image(raw_b64)
    if err or raw_bytes is None:
        return {
            "ok": False,
            "text": "",
            "lines": [],
            "line_count": 0,
            "avg_confidence": 0.0,
            "width": 0,
            "height": 0,
            "format": "",
            "filename": re.sub(r"[^a-zA-Z0-9_.\-]", "_", (filename or "").strip())[:80],
            "elapsed_ms": 0.0,
            "engine": "rapidocr-onnxruntime",
            "error": err or "Rasm dekodlash xatosi.",
        }
    return extract_text_from_image_bytes(
        raw_bytes,
        filename=filename,
        mode=mode,
        max_chars=max_chars,
    )


def format_ocr_results_for_prompt(
    ocr_items: Sequence[Dict[str, Any]],
    *,
    max_chars: int = MAX_OCR_PROMPT_CHARS,
) -> str:
    """
    Suhbat burilishiga (dinamik user prompt) qo'shiladigan ixcham `<image_text>` blokini tuzadi.
    System prompt (`messages[0]`) ga HECH QACHON kiritilmaydi (KV-cache saqlanadi).
    """
    sections: List[str] = []
    remaining = max(200, int(max_chars))
    for idx, item in enumerate(ocr_items or [], start=1):
        if not isinstance(item, dict) or not item.get("ok"):
            continue
        txt = sanitize_ocr_text(str(item.get("text") or ""), max_chars=remaining)
        if not txt:
            continue
        fname = str(item.get("filename") or f"rasm_{idx}")
        header = f"[Rasm #{idx}: {fname}]"
        piece = f"{header}\n{txt}"
        if len(piece) > remaining:
            piece = piece[:remaining].rstrip() + "..."
        sections.append(piece)
        remaining -= len(piece) + 2
        if remaining < 80:
            break
    if not sections:
        return ""
    body = "\n\n".join(sections)
    return f"<image_text>\n{body}\n</image_text>"
