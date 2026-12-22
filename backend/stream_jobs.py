"""
stream_jobs.py — HTTP socketdan uzilgan (decoupled) SSE stream replay buferi (`_StreamJob`).

`app.py` dan ajratilgan sof stdlib modul.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, Dict, List, Optional

_STREAM_JOB_DEFAULTS: Dict[str, Optional[Callable[[], float]]] = {
    "keepalive_sec_fn": None,
}


def configure_stream_job_defaults(*, keepalive_sec_fn: Optional[Callable[[], float]] = None) -> None:
    """`AGENT_SSE_KEEPALIVE_SEC` kabi dinamik sozlamalarni ulaydi."""
    if keepalive_sec_fn is not None:
        _STREAM_JOB_DEFAULTS["keepalive_sec_fn"] = keepalive_sec_fn


class _StreamJob:
    """
    HTTP socketdan uzilgan (decoupled) SSE generatsiya buferi.
    Brauzerda vaqtinchalik Network Error yoki chat almashtirish yuz berganda
    backend generatsiyani uzmasdan davom ettiradi va client `/api/chat/stream/resume`
    orqali aynan to'xtagan `_seq` raqamidan jonli qayta ulana oladi.
    """

    def __init__(self, job_id: str, session_id: str, *, keepalive_sec_fn: Optional[Callable[[], float]] = None):
        self._keepalive_sec_fn = keepalive_sec_fn
        self.job_id = job_id
        self.session_id = session_id
        self.linked_session_ids: set[str] = {session_id}
        self.cond = threading.Condition()
        self.events: List[tuple[int, str, Optional[str]]] = []
        self._coalesce_pos: Dict[str, int] = {}
        self.next_seq: int = 1
        self.done: bool = False
        self.created_at: float = time.monotonic()
        self.finished_at: float = 0.0

    def publish(self, raw_chunk: str) -> None:
        if not raw_chunk:
            return
        with self.cond:
            if raw_chunk.startswith(":"):
                # Keepalive signali — kutayotgan obunachilarni uyg'otamiz, replay buferini to'ldirmaymiz
                self.cond.notify_all()
                return
            seq = self.next_seq
            self.next_seq += 1
            tagged_chunk = raw_chunk
            coalesce_key: Optional[str] = None
            if raw_chunk.startswith("data: "):
                try:
                    payload = json.loads(raw_chunk[6:].strip())
                    if isinstance(payload, dict):
                        payload["_seq"] = seq
                        ev_type = payload.get("type")
                        if ev_type == "live_file_update":
                            coalesce_key = f"live_file:{str(payload.get('path') or '').strip()}"
                        elif ev_type == "agent_step" and payload.get("status") == "running":
                            coalesce_key = f"step_run:{payload.get('step', '')}:{payload.get('tool', '')}"
                        elif ev_type == "project_updated":
                            proj_obj = payload.get("project")
                            if isinstance(proj_obj, dict):
                                p_sid = str(proj_obj.get("session_id") or "").strip()
                                if p_sid:
                                    self.linked_session_ids.add(p_sid)
                                p_id = proj_obj.get("id")
                                if p_id is not None:
                                    self.linked_session_ids.add(f"project_{p_id}")
                        tagged_chunk = f"data: {json.dumps(payload)}\n\n"
                except Exception:
                    tagged_chunk = raw_chunk
            if coalesce_key is not None:
                prev_idx = self._coalesce_pos.get(coalesce_key)
                if prev_idx is not None and prev_idx < len(self.events) and self.events[prev_idx][2] == coalesce_key:
                    self.events[prev_idx] = (0, "", None)
                self._coalesce_pos[coalesce_key] = len(self.events)
            self.events.append((seq, tagged_chunk, coalesce_key))
            self.cond.notify_all()

    def mark_done(self) -> None:
        with self.cond:
            self.done = True
            self.finished_at = time.monotonic()
            # Oqim yakunlangach bo'sh tombstonelarni tozalab RAM ni ixcham saqlaymiz
            if self._coalesce_pos:
                self.events = [ev for ev in self.events if ev[0] > 0]
                self._coalesce_pos.clear()
            self.cond.notify_all()

    def last_seq(self) -> int:
        with self.cond:
            for seq, _chunk, _ck in reversed(self.events):
                if seq > 0:
                    return seq
            return 0

    def iter_events(self, after_seq: int = 0):
        cursor_seq = max(0, int(after_seq or 0))
        keepalive_sec = max(0.05, float(self._get_keepalive_sec()))
        last_emit_ts = time.monotonic()
        while True:
            batch: List[tuple[int, str]] = []
            is_finished = False
            with self.cond:
                for seq, chunk, _ckey in self.events:
                    if seq > cursor_seq:
                        batch.append((seq, chunk))
                if not batch:
                    if self.done:
                        is_finished = True
                    else:
                        self.cond.wait(timeout=keepalive_sec)
                        for seq, chunk, _ckey in self.events:
                            if seq > cursor_seq:
                                batch.append((seq, chunk))
                        if not batch and self.done:
                            is_finished = True
            if batch:
                for seq, chunk in batch:
                    cursor_seq = seq
                    last_emit_ts = time.monotonic()
                    yield chunk
                continue
            if is_finished:
                break
            now_m = time.monotonic()
            if (now_m - last_emit_ts) >= keepalive_sec:
                last_emit_ts = now_m
                yield ": keepalive\n\n"

    def _get_keepalive_sec(self) -> float:
        fn = self._keepalive_sec_fn or _STREAM_JOB_DEFAULTS.get("keepalive_sec_fn")
        return float(fn()) if fn is not None else 4.0
