import React, { useState } from "react";
import { ShieldAlert, ShieldCheck, ShieldOff, RotateCw, Loader2 } from "lucide-react";
import type { PermissionApprovalItem } from "../types/studio";

interface PermissionApprovalCardProps {
  approval: PermissionApprovalItem;
  disabled?: boolean;
  onDecide: (
    approval: PermissionApprovalItem,
    decision: "approved" | "denied",
  ) => Promise<void>;
  onRevoke?: (approval: PermissionApprovalItem) => Promise<void>;
  onRetryAfterApprove?: () => void;
}

export const PermissionApprovalCard: React.FC<PermissionApprovalCardProps> = ({
  approval,
  disabled = false,
  onDecide,
  onRevoke,
  onRetryAfterApprove,
}) => {
  const [busyAction, setBusyAction] = useState<"approved" | "denied" | "revoke" | null>(null);

  const isHostRepo = approval.scope === "host_repo";
  const isReadOnlyCapability = approval.capability === "host_repo_read";
  const isPending = approval.status === "pending";
  const isApproved = approval.status === "approved";
  const isDenied = approval.status === "denied";
  const isRevoked = approval.status === "revoked";

  const scopeLabel = isHostRepo
    ? "Host Repo — Faqat o'qish"
    : "Ish muhiti (Virtual Workspace)";

  const approveLabel = isReadOnlyCapability
    ? "Ruxsat berish (Faqat o'qish)"
    : "Ruxsat berish";

  const handleAction = async (decision: "approved" | "denied") => {
    if (busyAction || disabled) return;
    setBusyAction(decision);
    try {
      await onDecide(approval, decision);
    } finally {
      setBusyAction(null);
    }
  };

  const handleRevoke = async () => {
    if (!onRevoke || busyAction || disabled) return;
    setBusyAction("revoke");
    try {
      await onRevoke(approval);
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div
      role="region"
      aria-label="Ruxsat so'rovi"
      className="mt-3 rounded-xl border border-[#DEDAD0] dark:border-[#3D3B36] bg-[#F7F5EE] dark:bg-[#272622] px-4 py-3 text-[13.5px] text-[#181A1F] dark:text-[#ECEEF1] space-y-2.5"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 min-w-0">
          {isApproved ? (
            <ShieldCheck className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
          ) : isDenied || isRevoked ? (
            <ShieldOff className="w-4 h-4 text-[#7A776F] dark:text-[#9CA3AF] shrink-0 mt-0.5" />
          ) : (
            <ShieldAlert className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
          )}
          <div className="min-w-0 space-y-0.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-semibold text-[13.5px]">
                Ruxsat so'rovi
              </span>
              <span aria-hidden="true" className="text-[#8A857C] dark:text-[#7D7971]">·</span>
              <span className="text-[12px] text-[#6B7280] dark:text-[#9CA3AF]">
                {scopeLabel}
              </span>
            </div>
            {approval.reason && (
              <p className="text-[12.5px] text-[#5C5A54] dark:text-[#B3B0A7] leading-relaxed">
                {approval.reason}
              </p>
            )}
            {approval.arguments_preview && (
              <p className="text-[12px] font-mono text-[#6A6861] dark:text-[#A3A097] truncate">
                {approval.tool_name}({approval.arguments_preview})
              </p>
            )}
          </div>
        </div>
      </div>

      {approval.error && (
        <p className="text-[12px] text-rose-700 dark:text-rose-300">
          {approval.error}
        </p>
      )}

      {isPending && (
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          <button
            type="button"
            disabled={disabled || busyAction !== null}
            onClick={() => void handleAction("approved")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12.5px] font-medium bg-[#18181B] dark:bg-[#ECEEF0] text-[#FFFFFF] dark:text-[#18181B] hover:opacity-90 disabled:opacity-50 transition-opacity cursor-pointer"
          >
            {busyAction === "approved" && (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            )}
            <span>{approveLabel}</span>
          </button>
          <button
            type="button"
            disabled={disabled || busyAction !== null}
            onClick={() => void handleAction("denied")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12.5px] font-medium border border-[#D4D0C5] dark:border-[#47453F] text-[#3E3C37] dark:text-[#D4D1C8] hover:bg-[#EDEAE0] dark:hover:bg-[#32312C] disabled:opacity-50 transition-colors cursor-pointer"
          >
            {busyAction === "denied" && (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            )}
            <span>Rad etish</span>
          </button>
        </div>
      )}

      {isApproved && (
        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
          <span className="text-[12.5px] font-medium text-emerald-700 dark:text-emerald-400">
            Ruxsat berildi (sessiya davomida, faqat o'qish).
          </span>
          <div className="flex flex-wrap items-center gap-2">
            {onRetryAfterApprove && (
              <button
                type="button"
                disabled={disabled || busyAction !== null}
                onClick={onRetryAfterApprove}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12.5px] font-medium bg-[#18181B] dark:bg-[#ECEEF0] text-[#FFFFFF] dark:text-[#18181B] hover:opacity-90 disabled:opacity-50 transition-opacity cursor-pointer"
              >
                <RotateCw className="w-3.5 h-3.5" />
                <span>Tahlilni boshlash</span>
              </button>
            )}
            {onRevoke && (
              <button
                type="button"
                disabled={disabled || busyAction !== null}
                onClick={() => void handleRevoke()}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[12px] font-medium border border-[#D4D0C5] dark:border-[#47453F] text-[#5C5A54] dark:text-[#B3B0A7] hover:bg-[#EDEAE0] dark:hover:bg-[#32312C] disabled:opacity-50 transition-colors cursor-pointer"
              >
                {busyAction === "revoke" && (
                  <Loader2 className="w-3 h-3 animate-spin" />
                )}
                <span>Bekor qilish</span>
              </button>
            )}
          </div>
        </div>
      )}

      {isDenied && (
        <p className="text-[12.5px] text-[#6B7280] dark:text-[#9CA3AF]">
          Ruxsat rad etildi. Hech qanday host fayli o'qilmadi.
        </p>
      )}

      {isRevoked && (
        <p className="text-[12.5px] text-[#6B7280] dark:text-[#9CA3AF]">
          Sessiya ruxsati bekor qilindi.
        </p>
      )}
    </div>
  );
};
