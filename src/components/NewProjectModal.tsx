import React, { useRef } from "react";
import { Layers, Loader2, X } from "lucide-react";
import { UI_LAYER_PRIORITY } from "../utils/uiLayerStack";
import {
  useAnimatedPresence,
  useEscapeLayer,
  useModalFocusTrap,
} from "../utils/useUiLayerHooks";

interface NewProjectModalProps {
  isOpen: boolean;
  isSubmitting?: boolean;
  title: string;
  description: string;
  onChangeTitle: (val: string) => void;
  onChangeDescription: (val: string) => void;
  onClose: () => void;
  onSubmit: (e: React.FormEvent) => void;
}

export function NewProjectModal({
  isOpen,
  isSubmitting = false,
  title,
  description,
  onChangeTitle,
  onChangeDescription,
  onClose,
  onSubmit,
}: NewProjectModalProps) {
  const modalPanelRef = useRef<HTMLDivElement>(null);
  const titleInputRef = useRef<HTMLInputElement>(null);
  const { shouldRender, phase } = useAnimatedPresence(isOpen, 170);

  useEscapeLayer("new-project-modal", isOpen, UI_LAYER_PRIORITY.MODAL, () => {
    if (!isSubmitting) {
      onClose();
    }
  });

  useModalFocusTrap(isOpen, modalPanelRef, titleInputRef);

  if (!shouldRender) return null;

  return (
    <div
      id="new-project-modal-backdrop"
      data-phase={phase}
      onClick={(e) => {
        if (e.target === e.currentTarget && !isSubmitting && isOpen) {
          onClose();
        }
      }}
      className={`studio-modal-backdrop fixed inset-0 z-[60] bg-[#18181B]/30 dark:bg-black/60 backdrop-blur-xs flex items-center justify-center p-4 ${
        phase === "exiting" ? "pointer-events-none" : ""
      }`}
    >
      <div
        ref={modalPanelRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="new-project-modal-title"
        data-phase={phase}
        className="studio-modal-panel bg-[#FFFFFF] dark:bg-[#111214] border border-[#E4E6EA] dark:border-[#2B2F36] rounded-2xl max-w-md w-full p-5 space-y-4 shadow-xl text-[#18181B] dark:text-[#ECEEF0] focus:outline-none"
      >
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-[#F4F5F7] dark:bg-[#141619] border border-[#E4E6EA] dark:border-[#252930] text-[#18181B] dark:text-[#ECEEF0]">
              <Layers className="w-5 h-5" />
            </div>
            <div>
              <h3
                id="new-project-modal-title"
                className="text-base font-semibold text-[#18181B] dark:text-[#ECEEF0]"
              >
                Yangi Web Loyiha
              </h3>
              <p className="text-xs text-[#6B7280] dark:text-[#9CA3AF]">
                Loyiha nomi va vazifasini kiriting
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={isSubmitting}
            onClick={onClose}
            aria-label="Modalni yopish"
            className="p-1.5 rounded-xl text-[#71717A] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] disabled:opacity-40 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={onSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label
              htmlFor="new-project-title-input"
              className="text-xs font-medium text-[#18181B] dark:text-[#ECEEF0]"
            >
              Loyiha nomi
            </label>
            <input
              ref={titleInputRef}
              id="new-project-title-input"
              type="text"
              value={title}
              disabled={isSubmitting}
              onChange={(e) => onChangeTitle(e.target.value)}
              placeholder="Masalan: Pomodoro Taymer yoki Vazifalar Ro'yxati"
              className="w-full px-3 py-2 rounded-xl bg-white dark:bg-[#141619] border border-[#DFE2E7] dark:border-[#2F333B] text-xs text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#71717A] dark:placeholder:text-[#7D7B73] focus:outline-none focus:border-[#C2C7D0] dark:focus:border-[#454A54] disabled:opacity-60"
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="new-project-desc-input"
              className="text-xs font-medium text-[#18181B] dark:text-[#ECEEF0]"
            >
              Loyiha vazifasi va imkoniyatlari
            </label>
            <textarea
              id="new-project-desc-input"
              value={description}
              disabled={isSubmitting}
              onChange={(e) => onChangeDescription(e.target.value)}
              rows={3}
              placeholder="Masalan: Boshlash, to'xtatish va tiklash tugmalari bor taymer..."
              className="w-full px-3 py-2 rounded-xl bg-white dark:bg-[#141619] border border-[#DFE2E7] dark:border-[#2F333B] text-xs text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#71717A] dark:placeholder:text-[#7D7B73] focus:outline-none focus:border-[#C2C7D0] dark:focus:border-[#454A54] resize-none leading-relaxed disabled:opacity-60"
            />
          </div>

          <div className="flex items-center justify-end gap-2 pt-2 border-t border-[#E4E6EA] dark:border-[#252930]">
            <button
              type="button"
              disabled={isSubmitting}
              onClick={onClose}
              className="px-3.5 py-2 rounded-xl bg-[#F4F5F7] dark:bg-[#141619] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] border border-[#E4E6EA] dark:border-[#2B2F36] disabled:opacity-40 text-xs font-medium text-[#52525B] dark:text-[#A1A7B3] transition-colors cursor-pointer"
            >
              Bekor qilish
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#18181B] dark:bg-[#ECEEF0] hover:bg-[#2B2F36] dark:hover:bg-[#D4D8DE] disabled:opacity-50 text-xs font-semibold text-[#FFFFFF] dark:text-[#141619] transition-colors cursor-pointer"
            >
              {isSubmitting && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              <span>
                {isSubmitting ? "Yaratilmoqda..." : "Yaratish va kod yozish"}
              </span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
