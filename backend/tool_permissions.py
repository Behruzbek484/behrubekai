"""
Murod Studio — Phase 3: Server-Enforced Tool Permission System, Schema Validator
va Read-Only Host Repository Inspector.

Xavfsizlik qonunlari (fail-closed):
1. Barcha tool chaqiruvlari bajarilishidan OLDIN backend sxema va argument validatsiyasidan o'tadi.
2. Virtual Workspace (`virtual_workspace`) va Host Repository (`host_repo`) qat'iy ajratilgan.
3. Read-only rejimda yozish, o'chirish, qayta nomlash, snapshot qaytarish va kod bajarish
   avtomatik ishga tushmaydi — server-side `PermissionManager` tomonidan bloklanadi.
4. Host Repository (`host_repo`) ustida har qanday yozish/o'chirish/ijro amallari
   doimiy ravishda HARD-DENIED (tasdiqlash bilan ham ochilmaydi). Host Repository
   faqat o'qish (`host_repo_read`) ruxsati foydalanuvchi tomonidan server API orqali
   tasdiqlangandan keyingina ochiladi va maxfiy fayllar (`.env`, `*.db`, `.git`, `node_modules`,
   `.venv`, `*.gguf`, symlink va path traversal) qat'iy yashiriladi.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

# ==============================================================================
# 1. CANONICAL TOOL DEFINITIONS & STRICT SCHEMA VALIDATION
# ==============================================================================

TOOL_SCOPE_VIRTUAL: str = "virtual_workspace"
TOOL_SCOPE_HOST_REPO: str = "host_repo"
TOOL_SCOPE_CHAT_MEMORY: str = "chat_memory"
VALID_TOOL_SCOPES: FrozenSet[str] = frozenset({TOOL_SCOPE_VIRTUAL, TOOL_SCOPE_HOST_REPO, TOOL_SCOPE_CHAT_MEMORY})

READ_ONLY_TOOLS: FrozenSet[str] = frozenset({
    "list_files",
    "read_file",
    "search_in_files",
    "get_file_outline",
    "inspect_environment",
    "run_terminal",
    "read_preview_errors",
    "finish_task",
})

MUTATING_TOOLS: FrozenSet[str] = frozenset({
    "write_or_patch_file",
    "replace_lines",
    "multi_edit",
    "rename_file",
    "delete_file",
    "rollback_snapshot",
})

EXECUTION_TOOLS: FrozenSet[str] = frozenset({
    "run_ephemeral_code",
})

AUX_SAFE_TOOLS: FrozenSet[str] = frozenset({
    "search_chat_history",
    "web_search_ephemeral",
})

TOOL_NAME_ALIASES: Dict[str, str] = {
    "list_files": "list_files",
    "list_dir": "list_files",
    "files": "list_files",
    "read_file": "read_file",
    "open_file": "read_file",
    "search_in_files": "search_in_files",
    "grep": "search_in_files",
    "search_files": "search_in_files",
    "get_file_outline": "get_file_outline",
    "file_outline": "get_file_outline",
    "outline": "get_file_outline",
    "symbols": "get_file_outline",
    "inspect_environment": "inspect_environment",
    "env": "inspect_environment",
    "read_preview_errors": "read_preview_errors",
    "preview_errors": "read_preview_errors",
    "run_terminal": "run_terminal",
    "run_check": "run_terminal",
    "terminal": "run_terminal",
    "finish_task": "finish_task",
    "done": "finish_task",
    "write_or_patch_file": "write_or_patch_file",
    "write_file": "write_or_patch_file",
    "create_file": "write_or_patch_file",
    "edit_file": "write_or_patch_file",
    "patch_file": "write_or_patch_file",
    "replace_lines": "replace_lines",
    "edit_lines": "replace_lines",
    "patch_lines": "replace_lines",
    "multi_edit": "multi_edit",
    "multi_patch": "multi_edit",
    "rename_file": "rename_file",
    "move_file": "rename_file",
    "delete_file": "delete_file",
    "remove_file": "delete_file",
    "rollback_snapshot": "rollback_snapshot",
    "restore_snapshot": "rollback_snapshot",
    "rollback": "rollback_snapshot",
    "run_ephemeral_code": "run_ephemeral_code",
    "run_code": "run_ephemeral_code",
    "exec_code": "run_ephemeral_code",
    "search_chat_history": "search_chat_history",
    "search_memory": "search_chat_history",
    "web_search_ephemeral": "web_search_ephemeral",
}

# Read-only terminal buyruqlari (hech qanday fayl o'zgartirmaydi, kod ishga tushirmaydi, tarmoqqa chiqmaydi)
VIRTUAL_READ_ONLY_TERMINAL_CMDS: FrozenSet[str] = frozenset({
    "ls", "files", "tree", "find", "grep", "rg", "search",
    "cat", "head", "tail", "wc", "pwd", "whoami",
    "env", "info", "deps", "packages", "check", "verify", "lint", "status", "help",
})

HOST_REPO_READ_ONLY_TERMINAL_CMDS: FrozenSet[str] = frozenset({
    "ls", "files", "tree", "find", "grep", "rg", "search",
    "cat", "head", "tail", "wc", "pwd", "env", "info", "help",
})

# Kod bajaruvchi yoki test yurgizuvchi buyruqlar (faqat virtual workspace'da va alohida ruxsat bilan)
EXECUTION_TERMINAL_CMDS: FrozenSet[str] = frozenset({
    "run", "node", "python", "python3", "py", "ts", "tsx", "sql", "sqlite", "test", "validate",
})

# Read-only terminal buyrug'ida taqiqlangan shell metabelgilari (command chaining / injection himoyasi)
_DISALLOWED_RO_SHELL_TOKENS_RE = re.compile(r"(?:&&|\|\||[;|`<>]|\$\(|\r|\n|\x00)")
_MAX_ARG_STR_LEN = 512
_MAX_PATH_LEN = 240
_MAX_COMMAND_LEN = 240
_MAX_LINE_NUMBER = 500_000


def canonicalize_tool_name(raw_name: str) -> Optional[str]:
    key = (raw_name or "").strip().lower()
    return TOOL_NAME_ALIASES.get(key)


def validate_readonly_terminal_command(
    command: str,
    *,
    scope: str = TOOL_SCOPE_VIRTUAL,
) -> Tuple[bool, str, str]:
    """
    Terminal buyrug'ini qat'iy tekshiradi.
    Qaytaradi: (is_readonly_safe, primary_cmd, reason_if_not_readonly).
    """
    cmd_clean = (command or "").strip()
    if not cmd_clean:
        return False, "", "Terminal buyrug'i bo'sh bo'lishi mumkin emas."
    if len(cmd_clean) > _MAX_COMMAND_LEN:
        return False, "", f"Terminal buyrug'i juda uzun (maks {_MAX_COMMAND_LEN} belgi)."
    if _DISALLOWED_RO_SHELL_TOKENS_RE.search(cmd_clean):
        return False, "", "Read-only terminal buyrug'ida zanjirlash/shell operatorlari (&&, ;, |, >, <, $()) taqiqlangan."
    try:
        parts = shlex.split(cmd_clean)
    except ValueError as exc:
        return False, "", f"Buyruq sintaksisi noto'g'ri: {exc}"
    if not parts:
        return False, "", "Terminal buyrug'i bo'sh."

    primary = parts[0].lower()
    allowed_set = (
        HOST_REPO_READ_ONLY_TERMINAL_CMDS
        if scope == TOOL_SCOPE_HOST_REPO
        else VIRTUAL_READ_ONLY_TERMINAL_CMDS
    )
    if primary in allowed_set:
        return True, primary, ""
    if primary in EXECUTION_TERMINAL_CMDS:
        return False, primary, f"'{primary}' kod/test bajaruvchi buyruq bo'lib, read-only rejimda alohida ruxsat talab qiladi."
    return False, primary, f"'{primary}' buyrug'i ruxsat etilgan read-only ro'yxatida yo'q."


def _check_safe_str(val: Any, *, field_name: str, max_len: int = _MAX_ARG_STR_LEN, required: bool = False) -> Tuple[Optional[str], Optional[str]]:
    if val is None:
        if required:
            return None, f"Majburiy '{field_name}' parametri yetishmayapti."
        return None, None
    if not isinstance(val, str):
        return None, f"'{field_name}' matn (string) bo'lishi kerak."
    if "\x00" in val:
        return None, f"'{field_name}' ichida null-bayt taqiqlangan."
    cleaned = val.strip()
    if required and not cleaned:
        return None, f"'{field_name}' bo'sh bo'lishi mumkin emas."
    if len(cleaned) > max_len:
        return None, f"'{field_name}' uzunligi limitdan oshdi (maks {max_len} belgi)."
    return cleaned, None


def _check_optional_int(val: Any, *, field_name: str, min_val: int = 1, max_val: int = _MAX_LINE_NUMBER) -> Tuple[Optional[int], Optional[str]]:
    if val is None or val == "":
        return None, None
    if isinstance(val, bool):
        return None, f"'{field_name}' butun son bo'lishi kerak."
    try:
        num = int(val)
    except (TypeError, ValueError):
        return None, f"'{field_name}' yaroqli butun son emas."
    if num < min_val or num > max_val:
        return None, f"'{field_name}' qiymati [{min_val}..{max_val}] oralig'ida bo'lishi shart."
    return num, None


def validate_tool_call(
    raw_name: str,
    raw_args: Any,
    *,
    scope: str = TOOL_SCOPE_VIRTUAL,
) -> Dict[str, Any]:
    """
    Model yuborgan tool chaqiruvini qat'iy sxema bo'yicha tekshiradi va normalizatsiya qiladi.
    Qaytaradi:
      {"ok": True, "canonical_name": str, "arguments": dict}
      yoki
      {"ok": False, "canonical_name": str|None, "error": str, "rejected_reason": "invalid_schema"}
    """
    canon = canonicalize_tool_name(raw_name)
    if not canon:
        return {
            "ok": False,
            "canonical_name": None,
            "rejected_reason": "unknown_tool",
            "error": f"Noma'lum yoki ruxsat etilmagan vosita: '{raw_name}'.",
        }
    if raw_args is None:
        args: Dict[str, Any] = {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        return {
            "ok": False,
            "canonical_name": canon,
            "rejected_reason": "invalid_schema",
            "error": f"'{canon}' argumentlari JSON obyekt (dict) bo'lishi shart.",
        }

    if canon == "list_files":
        unknown_keys = set(args.keys()) - {"path", "dir", "prefix"}
        if unknown_keys:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": f"Ruxsat etilmagan parametrlar: {', '.join(sorted(unknown_keys))}."}
        prefix, err = _check_safe_str(args.get("path") or args.get("dir") or args.get("prefix"), field_name="path", max_len=_MAX_PATH_LEN, required=False)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        norm_args: Dict[str, Any] = {}
        if prefix:
            norm_args["path"] = prefix
        return {"ok": True, "canonical_name": canon, "arguments": norm_args}

    if canon == "read_file":
        path_val = args.get("path") or args.get("file") or args.get("filename")
        path_s, err = _check_safe_str(path_val, field_name="path", max_len=_MAX_PATH_LEN, required=True)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        s_ln, err_s = _check_optional_int(args.get("start_line") or args.get("start"), field_name="start_line", min_val=1)
        if err_s:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err_s}
        e_ln, err_e = _check_optional_int(args.get("end_line") or args.get("end"), field_name="end_line", min_val=1)
        if err_e:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err_e}
        if s_ln is not None and e_ln is not None and e_ln < s_ln:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": "end_line >= start_line bo'lishi shart."}
        out_a: Dict[str, Any] = {"path": path_s}
        if s_ln is not None:
            out_a["start_line"] = s_ln
        if e_ln is not None:
            out_a["end_line"] = e_ln
        return {"ok": True, "canonical_name": canon, "arguments": out_a}

    if canon == "search_in_files":
        q_val = args.get("query") or args.get("pattern") or args.get("text")
        q_s, err = _check_safe_str(q_val, field_name="query", max_len=200, required=True)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        fg_s, err_fg = _check_safe_str(args.get("file_glob") or args.get("path"), field_name="file_glob", max_len=120, required=False)
        if err_fg:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err_fg}
        lim, err_l = _check_optional_int(args.get("limit"), field_name="limit", min_val=1, max_val=60)
        if err_l:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err_l}
        out_a = {"query": q_s}
        if fg_s:
            out_a["file_glob"] = fg_s
        if lim is not None:
            out_a["limit"] = lim
        return {"ok": True, "canonical_name": canon, "arguments": out_a}

    if canon == "get_file_outline":
        p_val = args.get("path") or args.get("file") or args.get("filename")
        p_s, err = _check_safe_str(p_val, field_name="path", max_len=_MAX_PATH_LEN, required=False)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        return {"ok": True, "canonical_name": canon, "arguments": {"path": p_s or ""}}

    if canon in ("inspect_environment", "read_preview_errors"):
        if args:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": f"'{canon}' qo'shimcha parametr qabul qilmaydi."}
        return {"ok": True, "canonical_name": canon, "arguments": {}}

    if canon == "run_terminal":
        cmd_raw = args.get("command") or args.get("cmd")
        if raw_name.strip().lower() == "run_check" and not cmd_raw:
            cmd_raw = "check"
        cmd_s, err = _check_safe_str(cmd_raw, field_name="command", max_len=_MAX_COMMAND_LEN, required=True)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        return {"ok": True, "canonical_name": canon, "arguments": {"command": cmd_s}}

    if canon == "finish_task":
        sum_s, err = _check_safe_str(args.get("summary") or args.get("message") or "", field_name="summary", max_len=4000, required=False)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        return {"ok": True, "canonical_name": canon, "arguments": {"summary": sum_s or ""}}

    if canon == "search_chat_history":
        q_s, err = _check_safe_str(args.get("query") or args.get("q"), field_name="query", max_len=240, required=True)
        if err:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err}
        lim, err_l = _check_optional_int(args.get("limit"), field_name="limit", min_val=1, max_val=8)
        if err_l:
            return {"ok": False, "canonical_name": canon, "rejected_reason": "invalid_schema", "error": err_l}
        return {"ok": True, "canonical_name": canon, "arguments": {"query": q_s, "limit": lim or 5}}

    # Mutating va execution toollar: sxema nomi taniladi, keyin PermissionManager ularni qat'iy baholaydi
    return {"ok": True, "canonical_name": canon, "arguments": args}


# ==============================================================================
# 2. SERVER-ENFORCED PERMISSION MANAGER
# ==============================================================================

DEFAULT_APPROVAL_TTL_SEC = 600.0   # 10 daqiqa
DEFAULT_GRANT_TTL_SEC = 1800.0     # 30 daqiqa (sessiya ruxsati)
MAX_AUDIT_ENTRIES_PER_SESSION = 200


@dataclass
class PermissionApprovalRequest:
    approval_id: str
    session_id: str
    scope: str
    action: str
    tool_name: str
    args_preview: str
    risk_level: str          # "medium" | "high" | "critical"
    reason: str
    status: str = "pending"  # "pending" | "approved" | "denied" | "expired"
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + DEFAULT_APPROVAL_TTL_SEC)
    decided_at: Optional[float] = None
    grant_scope: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "session_id": self.session_id,
            "scope": self.scope,
            "action": self.action,
            "capability": self.action,
            "tool_name": self.tool_name,
            "args_preview": self.args_preview,
            "arguments_preview": self.args_preview,
            "risk_level": self.risk_level,
            "reason": self.reason,
            "status": self.status,
            "created_at": round(self.created_at, 3),
            "expires_at": round(self.expires_at, 3),
            "decided_at": round(self.decided_at, 3) if self.decided_at else None,
            "grant_scope": self.grant_scope,
        }


@dataclass
class PermissionGrant:
    grant_id: str
    session_id: str
    scope: str
    action: str              # masalan: "host_repo_read", "tool:write_or_patch_file"
    grant_scope: str         # "once" | "session"
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + DEFAULT_GRANT_TTL_SEC)
    remaining_uses: Optional[int] = None  # 1 agar grant_scope == "once", None agar "session"
    revoked: bool = False

    def is_valid(self, now_ts: Optional[float] = None) -> bool:
        now = time.time() if now_ts is None else now_ts
        if self.revoked or now > self.expires_at:
            return False
        if self.remaining_uses is not None and self.remaining_uses <= 0:
            return False
        return True

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "session_id": self.session_id,
            "scope": self.scope,
            "action": self.action,
            "grant_scope": self.grant_scope,
            "created_at": round(self.created_at, 3),
            "expires_at": round(self.expires_at, 3),
            "remaining_uses": self.remaining_uses,
            "revoked": self.revoked,
        }


class PermissionManager:
    """
    Server tomonidan majburiy bajariladigan (server-enforced) ruxsat tizimi.
    Model yoki client o'zboshimchalik bilan ruxsat yarata olmaydi; faqat server API
    (`POST /api/permissions/decide`) orqali foydalanuvchi tasdig'i bilan grant beriladi.
    """

    def __init__(
        self,
        *,
        approval_ttl_sec: float = DEFAULT_APPROVAL_TTL_SEC,
        grant_ttl_sec: float = DEFAULT_GRANT_TTL_SEC,
    ):
        self._lock = threading.Lock()
        self._approval_ttl_sec = max(5.0, float(approval_ttl_sec))
        self._grant_ttl_sec = max(10.0, float(grant_ttl_sec))
        self._approvals: Dict[str, PermissionApprovalRequest] = {}
        self._grants_by_session: Dict[str, List[PermissionGrant]] = {}
        self._audit_by_session: Dict[str, List[Dict[str, Any]]] = {}

    def _record_audit_locked(
        self,
        session_id: str,
        *,
        event: str,
        scope: str,
        action: str,
        tool_name: str = "",
        decision: str = "",
        reason: str = "",
        approval_id: str = "",
        grant_id: str = "",
    ) -> None:
        sid = str(session_id or "default")
        bucket = self._audit_by_session.setdefault(sid, [])
        bucket.append({
            "ts": round(time.time(), 3),
            "event": event,
            "session_id": sid,
            "scope": scope,
            "action": action,
            "tool_name": tool_name,
            "decision": decision,
            "reason": reason[:240],
            "approval_id": approval_id,
            "grant_id": grant_id,
        })
        if len(bucket) > MAX_AUDIT_ENTRIES_PER_SESSION:
            del bucket[:-MAX_AUDIT_ENTRIES_PER_SESSION]

    def _expire_stale_locked(self, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        for req in self._approvals.values():
            if req.status == "pending" and ts > req.expires_at:
                req.status = "expired"

    def _find_or_create_pending_locked(
        self,
        *,
        session_id: str,
        scope: str,
        action: str,
        tool_name: str,
        args_preview: str,
        risk_level: str,
        reason: str,
    ) -> PermissionApprovalRequest:
        now = time.time()
        self._expire_stale_locked(now)
        # Bir xil sessiya + scope + action + args_preview uchun dublikat pending yaratmaymiz
        for existing in self._approvals.values():
            if (
                existing.status == "pending"
                and existing.session_id == session_id
                and existing.scope == scope
                and existing.action == action
                and existing.args_preview == args_preview
                and now <= existing.expires_at
            ):
                return existing
        aid = f"perm_{uuid.uuid4().hex[:14]}"
        req = PermissionApprovalRequest(
            approval_id=aid,
            session_id=session_id,
            scope=scope,
            action=action,
            tool_name=tool_name,
            args_preview=args_preview[:180],
            risk_level=risk_level,
            reason=reason[:300],
            created_at=now,
            expires_at=now + self._approval_ttl_sec,
        )
        self._approvals[aid] = req
        self._record_audit_locked(
            session_id,
            event="approval_requested",
            scope=scope,
            action=action,
            tool_name=tool_name,
            decision="pending",
            reason=reason,
            approval_id=aid,
        )
        return req

    def _has_valid_grant_locked(
        self,
        session_id: str,
        scope: str,
        action: str,
        *,
        consume_once: bool = False,
    ) -> Optional[PermissionGrant]:
        now = time.time()
        grants = self._grants_by_session.get(session_id, [])
        for g in reversed(grants):
            if g.scope == scope and g.action == action and g.is_valid(now):
                if consume_once and g.grant_scope == "once" and g.remaining_uses is not None:
                    g.remaining_uses -= 1
                return g
        return None

    def has_host_repo_read_grant(self, session_id: str) -> bool:
        sid = str(session_id or "").strip()
        if not sid:
            return False
        with self._lock:
            return self._has_valid_grant_locked(sid, TOOL_SCOPE_HOST_REPO, "host_repo_read", consume_once=False) is not None

    def request_host_repo_read_approval(
        self,
        session_id: str,
        *,
        reason: str = "Loyiha repozitoriysini faqat o'qish rejimida (read-only) tahlil qilish uchun ruxsat kerak.",
    ) -> Dict[str, Any]:
        sid = str(session_id or "").strip() or "default"
        with self._lock:
            existing_grant = self._has_valid_grant_locked(sid, TOOL_SCOPE_HOST_REPO, "host_repo_read", consume_once=False)
            if existing_grant is not None:
                return {"already_granted": True, "grant": existing_grant.to_public_dict(), "approval": None}
            req = self._find_or_create_pending_locked(
                session_id=sid,
                scope=TOOL_SCOPE_HOST_REPO,
                action="host_repo_read",
                tool_name="host_repo_inspect",
                args_preview="Loyiha fayllari (faqat o'qish / read-only)",
                risk_level="medium",
                reason=reason,
            )
            return {"already_granted": False, "grant": None, "approval": req.to_public_dict()}

    def evaluate_tool_call(
        self,
        *,
        session_id: str,
        scope: str,
        tool_name: str,
        arguments: Dict[str, Any],
        allow_file_mutations: bool = False,
        allow_code_execution: bool = False,
    ) -> Dict[str, Any]:
        """
        Har bir tool chaqiruvi uchun server-enforced ruxsat qarori:
          - allowed: True/False
          - decision: "allow" | "permission_required" | "hard_denied" | "invalid_schema"
          - canonical_name, arguments, reason, approval (agar permission_required bo'lsa)
        """
        sid = str(session_id or "").strip() or "default"
        if scope not in VALID_TOOL_SCOPES:
            return {
                "allowed": False,
                "decision": "hard_denied",
                "canonical_name": None,
                "arguments": {},
                "reason": f"Noto'g'ri muhit doirasi (scope): '{scope}'.",
                "approval": None,
            }

        val_res = validate_tool_call(tool_name, arguments, scope=scope)
        if not val_res.get("ok"):
            with self._lock:
                self._record_audit_locked(
                    sid,
                    event="tool_rejected",
                    scope=scope,
                    action=f"tool:{tool_name}",
                    tool_name=str(tool_name),
                    decision="invalid_schema",
                    reason=str(val_res.get("error") or ""),
                )
            return {
                "allowed": False,
                "decision": "invalid_schema",
                "canonical_name": val_res.get("canonical_name"),
                "arguments": {},
                "reason": str(val_res.get("error") or "Sxema validatsiyasidan o'tmadi."),
                "approval": None,
            }

        canon = str(val_res["canonical_name"])
        norm_args: Dict[str, Any] = dict(val_res["arguments"])

        # --- 0. CHAT HISTORY QIDIRUVI ALOHIDA XAVFSIZ QOIDASI (`host_repo` ruxsatlaridan MUSTAQIL!) ---
        # `search_chat_history` faqat server tomonidan joriy `session_id` + ruxsat etilgan loyiha
        # sessiyalariga qat'iy bog'langan `search_authorized_chat_history` orqali ishlaydi:
        # u hech qachon `host_repo_read` ruxsatini talab qilmaydi va hech qachon host fayllariga kirish bermaydi!
        if canon == "search_chat_history":
            with self._lock:
                self._record_audit_locked(
                    sid,
                    event="tool_allowed",
                    scope=TOOL_SCOPE_CHAT_MEMORY,
                    action="chat_history:search",
                    tool_name=canon,
                    decision="allow",
                )
            return {
                "allowed": True,
                "decision": "allow",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": "",
                "approval": None,
            }

        if scope == TOOL_SCOPE_CHAT_MEMORY:
            if canon == "finish_task":
                return {
                    "allowed": True,
                    "decision": "allow",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": "",
                    "approval": None,
                }
            reason = f"CHAT MEMORY SCOPE DENY: '{canon}' vositasi faqat chat tarixi qidiruvi rejimida ruxsat etilmagan."
            with self._lock:
                self._record_audit_locked(
                    sid,
                    event="tool_hard_denied",
                    scope=scope,
                    action=f"tool:{canon}",
                    tool_name=canon,
                    decision="hard_denied",
                    reason=reason,
                )
            return {
                "allowed": False,
                "decision": "hard_denied",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": reason,
                "approval": None,
            }

        # --- A. HOST REPOSITORY QAT'IY SIYOSATI (100% READ-ONLY + SERVER GRANT SHART) ---
        if scope == TOOL_SCOPE_HOST_REPO:
            if canon in MUTATING_TOOLS or canon in EXECUTION_TOOLS:
                reason = (
                    f"HOST REPO HARD-DENY: '{canon}' operatsiyasi host repozitoriyda qat'iy taqiqlangan "
                    "(Host Repository faqat o'qish rejimida ishlaydi)."
                )
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_hard_denied",
                        scope=scope,
                        action=f"tool:{canon}",
                        tool_name=canon,
                        decision="hard_denied",
                        reason=reason,
                    )
                return {
                    "allowed": False,
                    "decision": "hard_denied",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": reason,
                    "approval": None,
                }

            if canon == "run_terminal":
                cmd_s = str(norm_args.get("command") or "")
                is_ro_cmd, _prim, cmd_err = validate_readonly_terminal_command(cmd_s, scope=TOOL_SCOPE_HOST_REPO)
                if not is_ro_cmd:
                    reason = f"HOST REPO HARD-DENY: {cmd_err}"
                    with self._lock:
                        self._record_audit_locked(
                            sid,
                            event="tool_hard_denied",
                            scope=scope,
                            action="terminal:exec",
                            tool_name=canon,
                            decision="hard_denied",
                            reason=reason,
                        )
                    return {
                        "allowed": False,
                        "decision": "hard_denied",
                        "canonical_name": canon,
                        "arguments": norm_args,
                        "reason": reason,
                        "approval": None,
                    }

            if canon not in READ_ONLY_TOOLS:
                reason = f"HOST REPO HARD-DENY: '{canon}' vositasi host repozitoriyda ruxsat etilmagan."
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_hard_denied",
                        scope=scope,
                        action=f"tool:{canon}",
                        tool_name=canon,
                        decision="hard_denied",
                        reason=reason,
                    )
                return {
                    "allowed": False,
                    "decision": "hard_denied",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": reason,
                    "approval": None,
                }

            # Read-only host repo access requires server-verified `host_repo_read` grant!
            with self._lock:
                grant = self._has_valid_grant_locked(sid, TOOL_SCOPE_HOST_REPO, "host_repo_read", consume_once=False)
                if grant is None:
                    req = self._find_or_create_pending_locked(
                        session_id=sid,
                        scope=TOOL_SCOPE_HOST_REPO,
                        action="host_repo_read",
                        tool_name=canon,
                        args_preview="Host repozitoriyni faqat o'qish (read-only)",
                        risk_level="medium",
                        reason="Host repozitoriy fayllarini o'qish uchun foydalanuvchi tasdig'i talab qilinadi.",
                    )
                    return {
                        "allowed": False,
                        "decision": "permission_required",
                        "canonical_name": canon,
                        "arguments": norm_args,
                        "reason": "Host repozitoriy fayllarini o'qish uchun foydalanuvchi ruxsati talab qilinadi.",
                        "approval": req.to_public_dict(),
                    }
                self._record_audit_locked(
                    sid,
                    event="tool_allowed",
                    scope=scope,
                    action="host_repo_read",
                    tool_name=canon,
                    decision="allow",
                    grant_id=grant.grant_id,
                )
            return {
                "allowed": True,
                "decision": "allow",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": "",
                "approval": None,
            }

        # --- B. VIRTUAL WORKSPACE SIYOSATI (READ-ONLY AVTO, KRITIK AMALLAR RUXSAT BILAN) ---
        if canon == "run_terminal":
            cmd_s = str(norm_args.get("command") or "")
            is_ro_cmd, prim, cmd_err = validate_readonly_terminal_command(cmd_s, scope=TOOL_SCOPE_VIRTUAL)
            if is_ro_cmd:
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_allowed",
                        scope=scope,
                        action=f"terminal:ro:{prim}",
                        tool_name=canon,
                        decision="allow",
                    )
                return {
                    "allowed": True,
                    "decision": "allow",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": "",
                    "approval": None,
                }
            # Non-read-only terminal command (run/node/python/test/sql yoki ruxsatsiz buyruq)
            if prim not in EXECUTION_TERMINAL_CMDS:
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_hard_denied",
                        scope=scope,
                        action=f"terminal:{prim or 'unknown'}",
                        tool_name=canon,
                        decision="hard_denied",
                        reason=cmd_err,
                    )
                return {
                    "allowed": False,
                    "decision": "hard_denied",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": cmd_err,
                    "approval": None,
                }
            if allow_code_execution:
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_allowed",
                        scope=scope,
                        action=f"terminal:exec:{prim}",
                        tool_name=canon,
                        decision="allow",
                    )
                return {
                    "allowed": True,
                    "decision": "allow",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": "",
                    "approval": None,
                }
            with self._lock:
                req = self._find_or_create_pending_locked(
                    session_id=sid,
                    scope=scope,
                    action=f"terminal_exec:{prim}",
                    tool_name=canon,
                    args_preview=cmd_s[:140],
                    risk_level="high",
                    reason=f"Terminalda '{cmd_s[:80]}' buyrug'ini bajarish uchun foydalanuvchi tasdig'i talab qilinadi.",
                )
            return {
                "allowed": False,
                "decision": "permission_required",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": f"RUXSAT TALAB QILINADI: '{cmd_s[:80]}' buyrug'i read-only rejimda avtomatik bajarilmaydi.",
                "approval": req.to_public_dict(),
            }

        if canon in READ_ONLY_TOOLS or canon in AUX_SAFE_TOOLS:
            with self._lock:
                self._record_audit_locked(
                    sid,
                    event="tool_allowed",
                    scope=scope,
                    action=f"tool:{canon}",
                    tool_name=canon,
                    decision="allow",
                )
            return {
                "allowed": True,
                "decision": "allow",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": "",
                "approval": None,
            }

        if canon in MUTATING_TOOLS:
            if allow_file_mutations:
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_allowed",
                        scope=scope,
                        action=f"tool:{canon}",
                        tool_name=canon,
                        decision="allow",
                    )
                return {
                    "allowed": True,
                    "decision": "allow",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": "",
                    "approval": None,
                }
            target_p = str(norm_args.get("path") or norm_args.get("old_path") or norm_args.get("file") or "(fayl)")
            with self._lock:
                req = self._find_or_create_pending_locked(
                    session_id=sid,
                    scope=scope,
                    action=f"mutate:{canon}",
                    tool_name=canon,
                    args_preview=target_p[:140],
                    risk_level="critical" if canon == "delete_file" else "high",
                    reason=(
                        f"'{canon}' ({target_p[:80]}) faylni o'zgartiruvchi operatsiya — "
                        "read-only rejimda avtomatik bajarilmaydi, foydalanuvchi ruxsati talab qilinadi."
                    ),
                )
            return {
                "allowed": False,
                "decision": "permission_required",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": (
                    f"RUXSAT TALAB QILINADI: '{canon}' operatsiyasi workspace_read (read-only) rejimida bloklandi. "
                    "Fayllarni o'zgartirmasdan tahlilni yakunlang."
                ),
                "approval": req.to_public_dict(),
            }

        if canon in EXECUTION_TOOLS:
            if allow_code_execution:
                with self._lock:
                    self._record_audit_locked(
                        sid,
                        event="tool_allowed",
                        scope=scope,
                        action=f"tool:{canon}",
                        tool_name=canon,
                        decision="allow",
                    )
                return {
                    "allowed": True,
                    "decision": "allow",
                    "canonical_name": canon,
                    "arguments": norm_args,
                    "reason": "",
                    "approval": None,
                }
            lang_p = str(norm_args.get("language") or "code")
            with self._lock:
                req = self._find_or_create_pending_locked(
                    session_id=sid,
                    scope=scope,
                    action=f"exec:{canon}",
                    tool_name=canon,
                    args_preview=f"{lang_p} snippet",
                    risk_level="high",
                    reason="Kod bajarish operatsiyasi read-only rejimda alohida foydalanuvchi ruxsatini talab qiladi.",
                )
            return {
                "allowed": False,
                "decision": "permission_required",
                "canonical_name": canon,
                "arguments": norm_args,
                "reason": "RUXSAT TALAB QILINADI: read-only rejimda kod bajarish avtomatik yoqilmagan.",
                "approval": req.to_public_dict(),
            }

        return {
            "allowed": False,
            "decision": "hard_denied",
            "canonical_name": canon,
            "arguments": norm_args,
            "reason": f"'{canon}' vositasi ruxsat etilmagan.",
            "approval": None,
        }

    def decide_approval(
        self,
        *,
        approval_id: str,
        session_id: str,
        decision: str,
        grant_scope: str = "session",
    ) -> Dict[str, Any]:
        """
        Foydalanuvchining approve/deny qarorini serverda tekshiradi va qo'llaydi.
        Session mos kelmasa, muddati o'tgan bo'lsa yoki allaqachon hal qilingan bo'lsa rad etadi.
        """
        aid = str(approval_id or "").strip()
        sid = str(session_id or "").strip()
        dec = str(decision or "").strip().lower()
        if dec == "approved":
            dec = "approve"
        elif dec == "denied":
            dec = "deny"
        g_scope = str(grant_scope or "session").strip().lower()
        if dec not in ("approve", "deny"):
            return {"ok": False, "error": "decision faqat 'approve' yoki 'deny' bo'lishi shart."}
        if g_scope not in ("once", "session"):
            g_scope = "once"

        now = time.time()
        with self._lock:
            self._expire_stale_locked(now)
            req = self._approvals.get(aid)
            if not req:
                return {"ok": False, "error": "Ruxsat so'rovi topilmadi."}
            if not sid or req.session_id != sid:
                self._record_audit_locked(
                    sid or "unknown",
                    event="approval_session_mismatch",
                    scope=req.scope,
                    action=req.action,
                    tool_name=req.tool_name,
                    decision="denied",
                    reason="Sessiya identifikatori mos kelmadi.",
                    approval_id=aid,
                )
                return {"ok": False, "error": "Sessiya identifikatori ruxsat so'roviga mos kelmaydi."}
            if req.status == "expired":
                return {"ok": False, "error": "Ruxsat so'rovining amal qilish muddati tugagan."}
            if req.status != "pending":
                return {"ok": False, "error": f"Ruxsat so'rovi allaqachon yakunlangan ({req.status})."}

            # Host repo uchun faqat host_repo_read tasdiqlanishi mumkin (defense-in-depth)
            if req.scope == TOOL_SCOPE_HOST_REPO and req.action != "host_repo_read":
                req.status = "denied"
                req.decided_at = now
                return {"ok": False, "error": "Host repozitoriyda yozish yoki bajarish ruxsati berilmaydi."}

            req.decided_at = now
            if dec == "deny":
                req.status = "denied"
                self._record_audit_locked(
                    sid,
                    event="approval_denied",
                    scope=req.scope,
                    action=req.action,
                    tool_name=req.tool_name,
                    decision="deny",
                    approval_id=aid,
                )
                return {"ok": True, "approval": req.to_public_dict(), "grant": None}

            # Approve
            # Kritik mutatsiya/exec uchun "once" majburiy; host_repo_read uchun "session" yoki "once"
            effective_g_scope = g_scope if req.action == "host_repo_read" else "once"
            req.status = "approved"
            req.grant_scope = effective_g_scope
            gid = f"grant_{uuid.uuid4().hex[:14]}"
            grant = PermissionGrant(
                grant_id=gid,
                session_id=sid,
                scope=req.scope,
                action=req.action,
                grant_scope=effective_g_scope,
                created_at=now,
                expires_at=now + self._grant_ttl_sec,
                remaining_uses=1 if effective_g_scope == "once" else None,
            )
            self._grants_by_session.setdefault(sid, []).append(grant)
            self._record_audit_locked(
                sid,
                event="approval_granted",
                scope=req.scope,
                action=req.action,
                tool_name=req.tool_name,
                decision="approve",
                approval_id=aid,
                grant_id=gid,
            )
            return {"ok": True, "approval": req.to_public_dict(), "grant": grant.to_public_dict()}

    def list_pending(self, session_id: str) -> List[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        with self._lock:
            self._expire_stale_locked()
            return [
                req.to_public_dict()
                for req in self._approvals.values()
                if req.session_id == sid and req.status == "pending"
            ]

    def list_grants(self, session_id: str) -> List[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        now = time.time()
        with self._lock:
            return [
                g.to_public_dict()
                for g in self._grants_by_session.get(sid, [])
                if g.is_valid(now)
            ]

    def revoke_grants(self, session_id: str, grant_id: Optional[str] = None) -> int:
        sid = str(session_id or "").strip()
        revoked_count = 0
        with self._lock:
            for g in self._grants_by_session.get(sid, []):
                if g.revoked:
                    continue
                if grant_id is None or g.grant_id == grant_id:
                    g.revoked = True
                    revoked_count += 1
                    self._record_audit_locked(
                        sid,
                        event="grant_revoked",
                        scope=g.scope,
                        action=g.action,
                        decision="revoked",
                        grant_id=g.grant_id,
                    )
        return revoked_count

    def get_audit_log(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        cap = max(1, min(int(limit or 50), MAX_AUDIT_ENTRIES_PER_SESSION))
        with self._lock:
            return list(self._audit_by_session.get(sid, [])[-cap:])

    def reset_session(self, session_id: str) -> None:
        sid = str(session_id or "").strip()
        with self._lock:
            self._grants_by_session.pop(sid, None)
            self._audit_by_session.pop(sid, None)
            for aid in [k for k, v in self._approvals.items() if v.session_id == sid]:
                self._approvals.pop(aid, None)


# Global server-enforced permission manager singleton
permission_manager = PermissionManager()


# ==============================================================================
# 3. HOST REPOSITORY STRICT READ-ONLY TOOLSET (ZERO WRITE / ZERO SUBPROCESS)
# ==============================================================================

HOST_REPO_BLOCKED_DIRS: FrozenSet[str] = frozenset({
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
    "dist", "build", "__pycache__", ".pytest_cache", ".mypy_cache",
    "workspaces", ".playwright-cli", ".aistudio", "models", "data",
    "logs", ".cache", ".idea", ".vscode",
})

HOST_REPO_BLOCKED_FILENAMES: FrozenSet[str] = frozenset({
    ".env", ".env.local", ".env.production", ".env.development", ".env.test",
    "data.db", "offline_rag.db", "id_rsa", "id_ed25519", "passwd", "shadow",
    "credentials.json", "secrets.json", "service-account.json",
})

HOST_REPO_BLOCKED_EXTS: FrozenSet[str] = frozenset({
    ".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm",
    ".gguf", ".bin", ".onnx", ".pt", ".pth", ".safetensors",
    ".key", ".pem", ".p12", ".pfx", ".crt", ".der",
    ".pyc", ".pyo", ".so", ".dll", ".exe", ".dylib",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".tar", ".gz",
})

HOST_REPO_ALLOWED_EXTS: FrozenSet[str] = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".html", ".htm", ".css", ".scss", ".json", ".md", ".txt",
    ".yaml", ".yml", ".toml", ".sql", ".sh", ".svg", ".xml", ".graphql",
})

HOST_REPO_MAX_FILE_BYTES = 512 * 1024   # 512 KB o'qish limiti
HOST_REPO_MAX_READ_LINES = 150
HOST_REPO_MAX_READ_CHARS = 7500
HOST_REPO_MAX_LIST_FILES = 250
HOST_REPO_MAX_SEARCH_MATCHES = 40
HOST_REPO_MAX_SEARCH_SECONDS = 1.5


def _default_host_repo_root() -> str:
    # backend/tool_permissions.py -> parent of backend/ is repository root
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.realpath(os.path.dirname(backend_dir))


class _HostRepoVirtualSandboxView:
    """`run_react_agent_loop` bilan minimal interfeys mosligi uchun faqat o'qiladigan view."""

    def __init__(self, repo_toolset: "HostRepoReadOnlyToolset"):
        self._repo = repo_toolset
        self.files: Dict[str, str] = {}

    def run_command(self, cmd: str, active_file: Optional[str] = None) -> Dict[str, Any]:
        return self._repo.run_terminal(cmd)


class HostRepoReadOnlyToolset:
    """
    Host repozitoriyni (masalan Murod Studio'ning o'z `src/`, `backend/`, `server.ts` fayllarini)
    FAQAT O'QISH (read-only) rejimida xavfsiz tekshirish vositalari.
    - Yozish, o'chirish, qayta nomlash, subprocess ijrosi MUTLAQO MAVJUD EMAS.
    - Path traversal, symlink, `.env`, `*.db`, `*.gguf`, `.git`, `node_modules`, `.venv` qat'iy bloklanadi.
    """

    def __init__(
        self,
        repo_root: Optional[str] = None,
        *,
        preview_errors: Optional[List[str]] = None,
        search_memory_fn: Optional[Any] = None,
    ):
        self.repo_root = os.path.realpath(repo_root or _default_host_repo_root())
        self.scope = TOOL_SCOPE_HOST_REPO
        self.allow_file_mutations = False
        self.files_mutated = False
        self.mutated_paths: List[str] = []
        self.last_diagnostics: List[Dict[str, Any]] = []
        self.preview_errors: List[str] = [str(e)[:260] for e in (preview_errors or []) if str(e).strip()][:10]
        self.search_memory_fn = search_memory_fn
        self.sandbox = _HostRepoVirtualSandboxView(self)

    def _is_blocked_segment(self, seg: str) -> bool:
        low = seg.lower()
        if not seg or seg in (".", ".."):
            return True
        if low in HOST_REPO_BLOCKED_DIRS or low in HOST_REPO_BLOCKED_FILENAMES:
            return True
        if low.startswith(".env"):
            return True
        if seg.startswith(".") and low not in (".gitignore", ".env.example"):
            return True
        return False

    def _is_allowed_file_path(self, rel_path: str) -> Tuple[bool, str]:
        cleaned = (rel_path or "").strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if not cleaned or cleaned.startswith("/") or "\x00" in cleaned or "//" in cleaned:
            return False, "Yo'l noto'g'ri formatda yoki mutlaq yo'l."
        parts = cleaned.split("/")
        if len(parts) > 8:
            return False, "Yo'l chuqurligi ruxsat etilgan limitdan oshdi."
        for seg in parts[:-1]:
            if self._is_blocked_segment(seg):
                return False, f"'{seg}' katalogiga kirish xavfsizlik sababli bloklangan."
        leaf = parts[-1]
        leaf_low = leaf.lower()
        if self._is_blocked_segment(leaf):
            return False, f"'{leaf}' faylini o'qish xavfsizlik sababli bloklangan."
        if any(leaf_low.endswith(ext) for ext in HOST_REPO_BLOCKED_EXTS):
            return False, f"'{leaf}' binar yoki maxfiy kengaytma — o'qish taqiqlangan."
        _, ext = os.path.splitext(leaf_low)
        if ext and ext not in HOST_REPO_ALLOWED_EXTS and leaf_low not in ("dockerfile", "makefile", ".env.example"):
            return False, f"'{ext}' fayl turi read-only kod tahlilida qo'llab-quvvatlanmaydi."
        return True, ""

    def resolve_safe_path(self, raw_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        ok_p, err_p = self._is_allowed_file_path(raw_path)
        if not ok_p:
            return None, None, f"Host Repo xavfsizligi: {err_p}"
        cleaned = (raw_path or "").strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        parts = cleaned.split("/")

        # Har bir segmentda symlink tekshiruvi
        cur = self.repo_root
        for seg in parts:
            cur = os.path.join(cur, seg)
            if os.path.islink(cur):
                return None, None, f"Host Repo xavfsizligi: symlink yo'l bloklandi ('{cleaned}')."

        resolved = os.path.realpath(cur)
        try:
            common = os.path.commonpath([self.repo_root, resolved])
        except ValueError:
            return None, None, "Host Repo izolyatsiyasi: loyiha ildizidan tashqariga chiqish bloklandi."
        if common != self.repo_root or resolved == self.repo_root:
            return None, None, "Host Repo izolyatsiyasi: loyiha ildizidan tashqariga chiqish bloklandi."
        return cleaned, resolved, None

    def _iter_safe_files(self, prefix: str = "", limit: int = HOST_REPO_MAX_LIST_FILES) -> List[str]:
        norm_pref = (prefix or "").strip().replace("\\", "/").strip("/")
        while norm_pref.startswith("./"):
            norm_pref = norm_pref[2:]
        if norm_pref:
            for seg in norm_pref.split("/"):
                if self._is_blocked_segment(seg):
                    return []
        collected: List[str] = []
        for dirpath, dirnames, filenames in os.walk(self.repo_root, followlinks=False):
            # Filtrlangan kataloglarga umuman kirmaymiz
            dirnames[:] = sorted(
                d for d in dirnames
                if not self._is_blocked_segment(d) and not os.path.islink(os.path.join(dirpath, d))
            )
            rel_dir = os.path.relpath(dirpath, self.repo_root).replace("\\", "/")
            if rel_dir == ".":
                rel_dir = ""
            for fn in sorted(filenames):
                rel_f = f"{rel_dir}/{fn}" if rel_dir else fn
                if norm_pref and not (rel_f == norm_pref or rel_f.startswith(norm_pref + "/")):
                    continue
                ok_f, _ = self._is_allowed_file_path(rel_f)
                if not ok_f:
                    continue
                abs_f = os.path.join(dirpath, fn)
                if os.path.islink(abs_f):
                    continue
                collected.append(rel_f)
                if len(collected) >= limit:
                    return collected
        return collected

    def list_files(self, path: str = "") -> Dict[str, Any]:
        files = self._iter_safe_files(prefix=path, limit=HOST_REPO_MAX_LIST_FILES)
        if not files:
            return {
                "ok": True,
                "files": [],
                "output": f"'{path}' bo'yicha ruxsat etilgan fayl topilmadi." if path else "(Ruxsat etilgan fayllar topilmadi)",
            }
        grouped: Dict[str, List[str]] = {}
        for fn in files:
            folder = fn.rsplit("/", 1)[0] if "/" in fn else "[ildiz]"
            grouped.setdefault(folder, []).append(fn)
        lines: List[str] = [f"Host repozitoriy fayllari ({len(files)} ta, faqat o'qish):"]
        for folder in sorted(grouped.keys()):
            lines.append(f"[{folder}]")
            for fn in grouped[folder][:40]:
                abs_f = os.path.join(self.repo_root, fn)
                try:
                    sz = os.path.getsize(abs_f)
                except OSError:
                    sz = 0
                lines.append(f"  - {fn} ({sz} bayt)")
        return {"ok": True, "files": files, "output": "\n".join(lines)[:HOST_REPO_MAX_READ_CHARS]}

    def read_file(
        self,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> Dict[str, Any]:
        norm, abs_p, err = self.resolve_safe_path(path)
        if err or not norm or not abs_p:
            return {"ok": False, "error": err or f"Ruxsat etilmagan yo'l: {path}"}
        if not os.path.isfile(abs_p):
            return {"ok": False, "error": f"Fayl topilmadi: '{norm}'."}
        try:
            sz = os.path.getsize(abs_p)
            if sz > HOST_REPO_MAX_FILE_BYTES:
                # Katta fayllarda ham qator oralig'ini xavfsiz stream-o'qiymiz
                s_ln = max(1, int(start_line or 1))
                e_ln = min(s_ln + HOST_REPO_MAX_READ_LINES - 1, int(end_line or (s_ln + HOST_REPO_MAX_READ_LINES - 1)))
                picked: List[str] = []
                total_lns = 0
                with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                    for idx, raw_ln in enumerate(f, 1):
                        total_lns = idx
                        if s_ln <= idx <= e_ln:
                            picked.append(f"{idx:>5} | {raw_ln.rstrip()[:220]}")
                header = f"Fayl: {norm} (jami {total_lns} qator, ko'rsatildi {s_ln}..{min(e_ln, total_lns)}):"
                return {
                    "ok": True,
                    "path": norm,
                    "total_lines": total_lns,
                    "output": (header + "\n" + "\n".join(picked))[:HOST_REPO_MAX_READ_CHARS],
                }
            with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError as exc:
            return {"ok": False, "error": f"Faylni o'qishda xato: {exc}"}

        total = len(lines)
        s_ln = max(1, int(start_line or 1))
        max_e = min(total, s_ln + HOST_REPO_MAX_READ_LINES - 1)
        e_ln = min(max_e, int(end_line)) if end_line is not None else max_e
        if s_ln > total and total > 0:
            return {"ok": False, "error": f"start_line ({s_ln}) fayl uzunligidan ({total} qator) katta."}
        numbered = [f"{i:>5} | {lines[i - 1][:220]}" for i in range(s_ln, e_ln + 1)]
        header = f"Fayl: {norm} ({total} qator, ko'rsatildi {s_ln}..{e_ln}):"
        return {
            "ok": True,
            "path": norm,
            "total_lines": total,
            "output": (header + "\n" + "\n".join(numbered))[:HOST_REPO_MAX_READ_CHARS],
        }

    def search_in_files(self, query: str, file_glob: str = "", limit: int = HOST_REPO_MAX_SEARCH_MATCHES) -> Dict[str, Any]:
        q_clean = (query or "").strip()
        if not q_clean:
            return {"ok": False, "error": "Qidiruv so'rovi bo'sh bo'lishi mumkin emas."}
        t0 = time.perf_counter()
        cap = max(1, min(int(limit or HOST_REPO_MAX_SEARCH_MATCHES), HOST_REPO_MAX_SEARCH_MATCHES))
        # ReDoS xavfisiz literal substring qidiruv
        q_low = q_clean.lower()
        glob_low = (file_glob or "").strip().lower()
        matches: List[str] = []
        scanned = 0
        for rel_f in self._iter_safe_files(limit=HOST_REPO_MAX_LIST_FILES):
            if (time.perf_counter() - t0) > HOST_REPO_MAX_SEARCH_SECONDS:
                break
            if glob_low and glob_low not in rel_f.lower():
                continue
            abs_f = os.path.join(self.repo_root, rel_f)
            try:
                if os.path.getsize(abs_f) > 1024 * 1024:
                    continue
                scanned += 1
                with open(abs_f, "r", encoding="utf-8", errors="replace") as f:
                    for ln_no, ln in enumerate(f, 1):
                        if q_low in ln.lower():
                            matches.append(f"{rel_f}:{ln_no}: {ln.strip()[:160]}")
                            if len(matches) >= cap:
                                break
            except OSError:
                continue
            if len(matches) >= cap:
                break
        if not matches:
            return {
                "ok": True,
                "matches": [],
                "output": f"'{q_clean}' bo'yicha moslik topilmadi ({scanned} ta fayl tekshirildi).",
            }
        return {
            "ok": True,
            "matches": matches,
            "output": f"'{q_clean}' bo'yicha {len(matches)} ta moslik ({scanned} ta fayl):\n" + "\n".join(matches),
        }

    def get_file_outline(self, path: str = "") -> Dict[str, Any]:
        from ide_workspace import extract_workspace_symbols

        target_files: Dict[str, str] = {}
        if path and path.strip():
            norm, abs_p, err = self.resolve_safe_path(path)
            if err or not norm or not abs_p or not os.path.isfile(abs_p):
                return {"ok": False, "error": err or f"Fayl topilmadi: '{path}'."}
            try:
                with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                    target_files[norm] = f.read(HOST_REPO_MAX_FILE_BYTES)
            except OSError as exc:
                return {"ok": False, "error": f"Faylni o'qishda xato: {exc}"}
        else:
            for rel_f in self._iter_safe_files(limit=25):
                abs_f = os.path.join(self.repo_root, rel_f)
                try:
                    if os.path.getsize(abs_f) <= HOST_REPO_MAX_FILE_BYTES:
                        with open(abs_f, "r", encoding="utf-8", errors="replace") as f:
                            target_files[rel_f] = f.read(HOST_REPO_MAX_FILE_BYTES)
                except OSError:
                    continue

        res = extract_workspace_symbols(target_files, query="", max_symbols=80)
        syms = res.get("symbols") or []
        if not syms:
            return {"ok": True, "symbols": [], "output": "Simvollar (funksiya/klass) topilmadi."}
        lines = [f"Simvollar xaritasi ({len(syms)} ta):"]
        for s in syms[:60]:
            lines.append(f"  - {s.get('file')}:{s.get('line')} [{s.get('kind')}] {s.get('name')}")
        return {"ok": True, "symbols": syms, "output": "\n".join(lines)[:HOST_REPO_MAX_READ_CHARS]}

    def inspect_environment(self) -> Dict[str, Any]:
        files = self._iter_safe_files(limit=HOST_REPO_MAX_LIST_FILES)
        top_dirs = sorted({f.split("/", 1)[0] for f in files if "/" in f})
        root_files = [f for f in files if "/" not in f][:20]
        node_bin = shutil.which("node")
        node_ver = "mavjud emas"
        if node_bin:
            try:
                p = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=1.2)
                if p.returncode == 0:
                    node_ver = (p.stdout or "").strip()
            except Exception:
                pass
        out = (
            f"Muhit: Host Repository (Qat'iy READ-ONLY) | Python {sys.version.split()[0]} | Node.js {node_ver}\n"
            f"Asosiy kataloglar: {', '.join(top_dirs) or '(yo`q)'}\n"
            f"Ildiz fayllar: {', '.join(root_files) or '(yo`q)'}\n"
            f"Ruxsat etilgan fayllar soni: {len(files)} ta (maxfiy/binar fayllar yashirilgan)."
        )
        return {"ok": True, "output": out}

    def read_preview_errors(self) -> Dict[str, Any]:
        if not self.preview_errors:
            return {"ok": True, "errors": [], "output": "Brauzer Preview xatolari yo'q."}
        return {"ok": True, "errors": list(self.preview_errors), "output": "\n".join(self.preview_errors)}

    def _render_tree(self, prefix: str = "", max_depth: int = 3) -> str:
        files = self._iter_safe_files(prefix=prefix, limit=180)
        if not files:
            return "(Fayllar topilmadi)"
        tree_map: Dict[str, Any] = {}
        for fn in files:
            parts = fn.split("/")
            cur = tree_map
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = None

        lines: List[str] = [prefix or "."]

        def _walk(node: Dict[str, Any], indent: str, depth: int) -> None:
            if depth > max_depth:
                return
            items = sorted(node.items(), key=lambda kv: (kv[1] is None, kv[0]))
            for idx, (name, child) in enumerate(items):
                is_last = idx == len(items) - 1
                branch = "└── " if is_last else "├── "
                if child is None:
                    lines.append(f"{indent}{branch}{name}")
                else:
                    lines.append(f"{indent}{branch}{name}/")
                    next_indent = indent + ("    " if is_last else "│   ")
                    if depth == max_depth:
                        lines.append(f"{next_indent}└── ... ({len(child)} ta element)")
                    else:
                        _walk(child, next_indent, depth + 1)

        _walk(tree_map, "", 1)
        return "\n".join(lines[:140])

    def run_terminal(self, command: str) -> Dict[str, Any]:
        """Host repozitoriyda FAQAT pure-Python read-only virtual buyruqlar (0 subprocess!)."""
        is_ro, primary, err_msg = validate_readonly_terminal_command(command, scope=TOOL_SCOPE_HOST_REPO)
        if not is_ro:
            return {"ok": False, "error": f"Host Repo Terminal bloki: {err_msg}", "output": ""}
        parts = shlex.split(command.strip())
        args = parts[1:]
        non_flags = [a for a in args if not a.startswith("-")]

        if primary == "help":
            return {
                "ok": True,
                "output": "Host Repo Read-Only Terminal buyruqlari: ls [papka], tree [papka], find <shablon>, grep <matn> [fayl], cat <fayl>, head [-n N] <fayl>, tail [-n N] <fayl>, wc <fayl>, pwd, env.",
            }
        if primary == "pwd":
            return {"ok": True, "output": "/repo (host-repository-readonly)"}
        if primary in ("env", "info"):
            return self.inspect_environment()
        if primary in ("ls", "files"):
            return self.list_files(path=non_flags[0] if non_flags else "")
        if primary == "tree":
            depth = 3
            if "-L" in args:
                try:
                    depth = max(1, min(5, int(args[args.index("-L") + 1])))
                except Exception:
                    depth = 3
            target = next((a for a in non_flags if not a.isdigit()), "")
            return {"ok": True, "output": self._render_tree(prefix=target, max_depth=depth)}
        if primary == "find":
            pat = non_flags[-1].lower().replace("*", "") if non_flags else ""
            files = [f for f in self._iter_safe_files() if not pat or pat in f.lower()]
            return {"ok": True, "output": "\n".join(files[:100]) or f"'{pat}' bo'yicha fayl topilmadi."}
        if primary in ("grep", "rg", "search"):
            if not non_flags:
                return {"ok": False, "error": "Qidiruv matnini ko'rsating: grep <matn> [fayl]"}
            return self.search_in_files(non_flags[0], file_glob=non_flags[1] if len(non_flags) > 1 else "")
        if primary == "cat":
            if not non_flags:
                return {"ok": False, "error": "Fayl nomini ko'rsating: cat backend/app.py"}
            return self.read_file(non_flags[0], start_line=1, end_line=120)
        if primary in ("head", "tail"):
            n_lines = 40
            if "-n" in args:
                try:
                    n_lines = max(1, min(150, int(args[args.index("-n") + 1])))
                except Exception:
                    n_lines = 40
            target = next((a for a in reversed(non_flags) if not a.isdigit()), "")
            if not target:
                return {"ok": False, "error": f"Fayl nomini ko'rsating: {primary} -n 40 backend/app.py"}
            norm, abs_p, err = self.resolve_safe_path(target)
            if err or not norm or not abs_p or not os.path.isfile(abs_p):
                return {"ok": False, "error": err or f"Fayl topilmadi: {target}"}
            with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                all_lns = f.read().splitlines()
            if primary == "head":
                sl = [(i + 1, ln) for i, ln in enumerate(all_lns[:n_lines])]
            else:
                st = max(0, len(all_lns) - n_lines)
                sl = [(st + i + 1, ln) for i, ln in enumerate(all_lns[st:])]
            return {"ok": True, "output": "\n".join(f"{n:>5} | {ln[:220]}" for n, ln in sl)[:HOST_REPO_MAX_READ_CHARS]}
        if primary == "wc":
            targets = non_flags[:10]
            if not targets:
                return {"ok": False, "error": "Fayl nomini ko'rsating: wc backend/app.py"}
            rows: List[str] = []
            for t in targets:
                norm, abs_p, err = self.resolve_safe_path(t)
                if err or not norm or not abs_p or not os.path.isfile(abs_p):
                    return {"ok": False, "error": err or f"Fayl topilmadi: {t}"}
                with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                    body = f.read()
                rows.append(f"  {len(body.splitlines()):>6} qator  {len(body.split()):>7} so'z  {len(body.encode('utf-8')):>8} bayt  {norm}")
            return {"ok": True, "output": "\n".join(rows)}
        return {"ok": False, "error": f"Ruxsat etilmagan buyruq: '{primary}'."}

    def search_chat_history(self, query: str, limit: int = 5) -> Dict[str, Any]:
        from project_memory import redact_sensitive_text

        q_clean = (query or "").strip()
        if not q_clean:
            return {"ok": False, "error": "Qidiruv so'rovi (`query`) bo'sh bo'lishi mumkin emas."}
        if not callable(self.search_memory_fn):
            return {"ok": False, "error": "Ushbu sessiya uchun suhbat tarixi qidiruvi ulanmagan."}
        try:
            res = self.search_memory_fn(q_clean, max(1, min(int(limit or 5), 8)))
        except Exception as exc:
            return {"ok": False, "error": f"Xotira qidiruvida xato: {str(exc)[:140]}"}

        matches = res.get("matches") or [] if isinstance(res, dict) else []
        auth_sessions = list(res.get("authorized_sessions") or []) if isinstance(res, dict) else []
        if not matches:
            return {
                "ok": True,
                "matches": [],
                "authorized_sessions": auth_sessions,
                "output": (
                    f"Ruxsat etilgan suhbat tarixida '{q_clean}' bo'yicha mos xabar topilmadi. "
                    "Muhim: topilmagan eski ma'lumotni o'ylab topma — topilmaganini aniq ayt."
                ),
            }
        lines = [f"Ruxsat etilgan suhbat tarixidan {len(matches)} ta mos xabar topildi:"]
        for m in matches:
            role_lbl = "Foydalanuvchi" if m.get("role") == "user" else "Assistent"
            dt_str = str(m.get("created_at") or "sana noma'lum")[:19]
            sid_str = str(m.get("session_id") or "")
            proj_title = str(m.get("project_title") or "").strip()
            proj_id = m.get("project_id")
            meta_parts = [f"#{m.get('id')}", dt_str, role_lbl]
            if sid_str:
                meta_parts.append(f"sessiya:{sid_str}")
            if proj_title:
                meta_parts.append(f"loyiha:{proj_title}")
            elif proj_id:
                meta_parts.append(f"loyiha:#{proj_id}")
            lines.append(f"- [{' | '.join(meta_parts)}]: {redact_sensitive_text(str(m.get('content') or ''))}")
        return {"ok": True, "matches": matches, "authorized_sessions": auth_sessions, "output": "\n".join(lines)}

    def execute(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        canon = canonicalize_tool_name(tool_name)
        if canon == "list_files":
            return self.list_files(path=str(args.get("path") or ""))
        if canon == "read_file":
            return self.read_file(
                path=str(args.get("path") or ""),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
            )
        if canon == "search_in_files":
            return self.search_in_files(
                query=str(args.get("query") or ""),
                file_glob=str(args.get("file_glob") or ""),
                limit=int(args.get("limit") or HOST_REPO_MAX_SEARCH_MATCHES),
            )
        if canon == "get_file_outline":
            return self.get_file_outline(path=str(args.get("path") or ""))
        if canon == "inspect_environment":
            return self.inspect_environment()
        if canon == "read_preview_errors":
            return self.read_preview_errors()
        if canon == "run_terminal":
            return self.run_terminal(command=str(args.get("command") or ""))
        if canon == "search_chat_history":
            return self.search_chat_history(
                query=str(args.get("query") or args.get("q") or ""),
                limit=int(args.get("limit") or 5),
            )
        if canon == "finish_task":
            return {"ok": True, "finished": True, "summary": str(args.get("summary") or "").strip()}
        return {
            "ok": False,
            "rejected_reason": "hard_denied",
            "error": f"HOST REPO HARD-DENY: '{tool_name}' amali host repozitoriyda taqiqlangan (faqat o'qish).",
        }


class _ChatMemoryDummySandbox:
    def __init__(self) -> None:
        self.files: Dict[str, str] = {}


class ChatHistoryReadOnlyToolset:
    """
    Oddiy suhbat (ochiq workspace bo'lmagan) uzoq tarixli holatlar uchun yengil read-only vosita to'plami:
    FAQAT ruxsat etilgan `search_chat_history` va `finish_task` ni taqdim etadi.
    Fayl tizimi va host_repo ga HECH QANDAY kirish huquqi yo'q.
    """

    def __init__(self, *, search_memory_fn: Any):
        self.scope = TOOL_SCOPE_CHAT_MEMORY
        self.allow_file_mutations = False
        self.files_mutated = False
        self.mutated_paths: List[str] = []
        self.last_diagnostics: List[Dict[str, Any]] = []
        self.search_memory_fn = search_memory_fn
        self.sandbox = _ChatMemoryDummySandbox()

    def search_chat_history(self, query: str, limit: int = 5) -> Dict[str, Any]:
        helper = HostRepoReadOnlyToolset(search_memory_fn=self.search_memory_fn)
        return helper.search_chat_history(query=query, limit=limit)

    def execute(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        canon = canonicalize_tool_name(tool_name)
        if canon == "search_chat_history":
            return self.search_chat_history(
                query=str(args.get("query") or args.get("q") or ""),
                limit=int(args.get("limit") or 5),
            )
        if canon == "finish_task":
            return {"ok": True, "finished": True, "summary": str(args.get("summary") or "").strip()}
        return {
            "ok": False,
            "rejected_reason": "chat_memory_scope_only",
            "error": f"'{tool_name}' vositasi faqat chat tarixi qidiruvi rejimida ruxsat etilmagan.",
        }
