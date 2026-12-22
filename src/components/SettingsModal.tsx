import React, { useState, useEffect, useCallback, useRef } from "react";
import { X, RefreshCw } from "lucide-react";
import type {
  ChatRunMode,
  ModelStatusInfo,
  RuntimeBackendSettings,
  SystemDiagnostics,
  ThinkMode,
  UserProfile,
  WebConnectivityTestResult,
} from "../types/studio";
import {
  DEFAULT_RUNTIME_BACKEND_SETTINGS,
  EMPTY_USER_PROFILE,
  countPopulatedProfileFields,
  draftToProfilePayload,
  isProfileDraftDirty,
  isRuntimeSettingsDirty,
  normalizeWebSearchTimeout,
  profileToDraft,
  validateRuntimeSettingsDraft,
  type ProfileFormDraft,
} from "../utils/profileHelpers";
import { UI_LAYER_PRIORITY } from "../utils/uiLayerStack";
import {
  useAnimatedPresence,
  useEscapeLayer,
  useModalFocusTrap,
} from "../utils/useUiLayerHooks";

type SettingsTab = "model" | "search" | "prompt" | "profile" | "system";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  chatMode: ChatRunMode;
  thinkMode: ThinkMode;
  onChangeThinkMode: (mode: ThinkMode) => void;
  temperature: number;
  onChangeTemperature: (val: number) => void;
  webSearchEnabled?: boolean;
  onChangeWebSearchEnabled?: (enabled: boolean) => void;
  onProfileChange?: (profile: UserProfile) => void;
}

const TABS: { id: SettingsTab; label: string }[] = [
  { id: "model", label: "Model" },
  { id: "search", label: "Qidiruv" },
  { id: "prompt", label: "Ko'rsatma" },
  { id: "profile", label: "Profil" },
  { id: "system", label: "Tizim" },
];

const TEMPERATURE_PRESETS = [
  { value: 0.2, label: "0.2 · Kod" },
  { value: 0.3, label: "0.3 · Aniq" },
  { value: 0.6, label: "0.6 · Ijodiy" },
] as const;

const STANDARD_STYLES = [
  "",
  "Qisqa va aniq",
  "Batafsil va tushunarli",
  "Amaliy kodga yo'naltirilgan",
];

const STANDARD_LANGS = ["", "O'zbekcha", "Ruscha", "Inglizcha"];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  chatMode,
  thinkMode,
  onChangeThinkMode,
  temperature,
  onChangeTemperature,
  onChangeWebSearchEnabled,
  onProfileChange,
}) => {
  const onProfileChangeRef = useRef(onProfileChange);
  onProfileChangeRef.current = onProfileChange;
  const isFastMode = chatMode === "fast";

  const [activeTab, setActiveTab] = useState<SettingsTab>("model");
  const [modelStatus, setModelStatus] = useState<ModelStatusInfo | null>(null);
  const [diagnostics, setDiagnostics] = useState<SystemDiagnostics | null>(null);
  const [isLoadingDiag, setIsLoadingDiag] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);

  const [systemPrompt, setSystemPrompt] = useState("");
  const [savedPrompt, setSavedPrompt] = useState("");
  const [defaultPrompt, setDefaultPrompt] = useState("");
  const [isSavingPrompt, setIsSavingPrompt] = useState(false);
  const [promptFeedback, setPromptFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const [isClearingCache, setIsClearingCache] = useState(false);
  const [cacheFeedback, setCacheFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const [savedProfile, setSavedProfile] = useState<UserProfile>(EMPTY_USER_PROFILE);
  const [profileDraft, setProfileDraft] = useState<ProfileFormDraft>(() =>
    profileToDraft(EMPTY_USER_PROFILE),
  );
  const [isProfileBusy, setIsProfileBusy] = useState(false);
  const [profileFeedback, setProfileFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const [savedBackendSettings, setSavedBackendSettings] = useState<RuntimeBackendSettings>(
    DEFAULT_RUNTIME_BACKEND_SETTINGS,
  );
  const [backendDraft, setBackendDraft] = useState<RuntimeBackendSettings>(
    DEFAULT_RUNTIME_BACKEND_SETTINGS,
  );
  const [isSavingBackend, setIsSavingBackend] = useState(false);
  const [backendFeedback, setBackendFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const [isTestingWeb, setIsTestingWeb] = useState(false);
  const [webTestResult, setWebTestResult] = useState<WebConnectivityTestResult | null>(null);
  const [showUnsavedConfirm, setShowUnsavedConfirm] = useState(false);

  const cacheTimerRef = useRef<number | null>(null);
  const profileTimerRef = useRef<number | null>(null);
  const backendTimerRef = useRef<number | null>(null);
  const loadAbortRef = useRef<AbortController | null>(null);
  const modalPanelRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const cancelDiscardBtnRef = useRef<HTMLButtonElement | null>(null);
  const onChangeWebSearchEnabledRef = useRef(onChangeWebSearchEnabled);
  onChangeWebSearchEnabledRef.current = onChangeWebSearchEnabled;

  const { shouldRender, phase } = useAnimatedPresence(isOpen, 170);

  useEffect(() => {
    return () => {
      if (cacheTimerRef.current !== null) window.clearTimeout(cacheTimerRef.current);
      if (profileTimerRef.current !== null) window.clearTimeout(profileTimerRef.current);
      if (backendTimerRef.current !== null) window.clearTimeout(backendTimerRef.current);
      loadAbortRef.current?.abort();
    };
  }, []);

  const loadAllLiveData = useCallback(async () => {
    loadAbortRef.current?.abort();
    const controller = new AbortController();
    loadAbortRef.current = controller;
    setIsLoadingDiag(true);
    setDiagError(null);
    try {
      const fetchDiag = async (): Promise<Response> => {
        const res = await fetch("/api/system/diagnostics", {
          cache: "no-store",
          signal: controller.signal,
        });
        if (res.status === 429) {
          const waitSec = Math.min(3, Math.max(1, Number(res.headers.get("Retry-After") || "1")));
          await new Promise((resolve, reject) => {
            const t = window.setTimeout(resolve, waitSec * 1000);
            controller.signal.addEventListener(
              "abort",
              () => {
                window.clearTimeout(t);
                reject(new DOMException("Aborted", "AbortError"));
              },
              { once: true },
            );
          });
          return fetch("/api/system/diagnostics", {
            cache: "no-store",
            signal: controller.signal,
          });
        }
        return res;
      };

      const [statusRes, diagRes, promptRes, profileRes, runtimeSettingsRes] = await Promise.all([
        fetch("/api/status", { cache: "no-store", signal: controller.signal }),
        fetchDiag(),
        fetch("/api/settings/prompt", { cache: "no-store", signal: controller.signal }),
        fetch("/api/profile", { cache: "no-store", signal: controller.signal }),
        fetch("/api/settings", { cache: "no-store", signal: controller.signal }),
      ]);

      if (controller.signal.aborted) return;

      if (statusRes.ok) {
        const sData: ModelStatusInfo = await statusRes.json();
        if (!controller.signal.aborted) setModelStatus(sData);
      }
      if (diagRes.ok) {
        const dData: SystemDiagnostics = await diagRes.json();
        if (!controller.signal.aborted) setDiagnostics(dData);
      } else if (!controller.signal.aborted) {
        setDiagError(
          diagRes.status === 429
            ? "So'rovlar cheklangan, birozdan so'ng yangilang."
            : `Diagnostika olinmadi (${diagRes.status}).`,
        );
      }
      if (promptRes.ok) {
        const pData = await promptRes.json();
        if (!controller.signal.aborted) {
          const curP = typeof pData.prompt === "string" ? pData.prompt : "";
          const defP = typeof pData.default_prompt === "string" ? pData.default_prompt : "";
          setSystemPrompt(curP);
          setSavedPrompt(curP);
          setDefaultPrompt(defP);
        }
      }
      if (profileRes.ok) {
        const prData = await profileRes.json();
        if (!controller.signal.aborted && prData?.profile) {
          const nextProfile: UserProfile = { ...EMPTY_USER_PROFILE, ...prData.profile };
          setSavedProfile(nextProfile);
          setProfileDraft(profileToDraft(nextProfile));
          onProfileChangeRef.current?.(nextProfile);
        }
      }
      if (runtimeSettingsRes.ok) {
        const rtData: RuntimeBackendSettings = await runtimeSettingsRes.json();
        if (!controller.signal.aborted) {
          const mergedRt: RuntimeBackendSettings = {
            ...DEFAULT_RUNTIME_BACKEND_SETTINGS,
            ...rtData,
            web_search_timeout_sec: normalizeWebSearchTimeout(rtData.web_search_timeout_sec),
          };
          setSavedBackendSettings(mergedRt);
          setBackendDraft(mergedRt);
          onChangeWebSearchEnabledRef.current?.(Boolean(mergedRt.web_search_enabled));
        }
      }
    } catch (err: any) {
      if (err?.name === "AbortError" || controller.signal.aborted) return;
      setDiagError("Backend server bilan aloqa o'rnatilmadi.");
    } finally {
      if (loadAbortRef.current === controller) {
        setIsLoadingDiag(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!isOpen) {
      loadAbortRef.current?.abort();
      loadAbortRef.current = null;
      return;
    }
    setPromptFeedback(null);
    setProfileFeedback(null);
    setBackendFeedback(null);
    setWebTestResult(null);
    loadAllLiveData();
  }, [isOpen, loadAllLiveData]);

  const isPromptDirty = systemPrompt.trim() !== savedPrompt.trim();
  const isProfileDirty = isProfileDraftDirty(profileDraft, savedProfile);
  const isBackendDirty = isRuntimeSettingsDirty(backendDraft, savedBackendSettings);
  const hasUnsavedChanges = isPromptDirty || isProfileDirty || isBackendDirty;
  const isBusy = isSavingPrompt || isProfileBusy || isSavingBackend || isClearingCache;

  useEffect(() => {
    if (!isOpen || !hasUnsavedChanges) setShowUnsavedConfirm(false);
  }, [isOpen, hasUnsavedChanges]);

  const handleAttemptClose = useCallback(() => {
    if (isBusy) return;
    if (hasUnsavedChanges) {
      setShowUnsavedConfirm(true);
      window.setTimeout(() => cancelDiscardBtnRef.current?.focus(), 20);
      return;
    }
    onClose();
  }, [isBusy, hasUnsavedChanges, onClose]);

  useEscapeLayer("settings-modal", isOpen, UI_LAYER_PRIORITY.MODAL, () => {
    if (isBusy) return;
    if (showUnsavedConfirm) {
      setShowUnsavedConfirm(false);
      window.setTimeout(() => closeBtnRef.current?.focus(), 20);
      return;
    }
    handleAttemptClose();
  });

  useModalFocusTrap(isOpen, modalPanelRef, closeBtnRef);

  const handleSavePrompt = async (overrideText?: string) => {
    const nextPrompt = (overrideText !== undefined ? overrideText : systemPrompt).trim();
    if (!nextPrompt) {
      setPromptFeedback({ kind: "error", text: "Ko'rsatma bo'sh bo'lishi mumkin emas." });
      return;
    }
    setIsSavingPrompt(true);
    setPromptFeedback(null);
    try {
      const res = await fetch("/api/settings/prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: nextPrompt }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || "Saqlashda xatolik yuz berdi.");
      }
      const data = await res.json();
      const confirmed = typeof data.prompt === "string" ? data.prompt : nextPrompt;
      setSystemPrompt(confirmed);
      setSavedPrompt(confirmed);
      setPromptFeedback({ kind: "success", text: "Saqlandi." });
    } catch (err: any) {
      setPromptFeedback({ kind: "error", text: err?.message || "Saqlab bo'lmadi." });
    } finally {
      setIsSavingPrompt(false);
    }
  };

  const handleClearKvCache = async () => {
    setIsClearingCache(true);
    setCacheFeedback(null);
    try {
      const res = await fetch("/api/cache/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      setCacheFeedback(
        res.ok
          ? { kind: "success", text: "Kesh tozalandi." }
          : { kind: "error", text: `Xatolik (${res.status}).` },
      );
      if (cacheTimerRef.current !== null) window.clearTimeout(cacheTimerRef.current);
      cacheTimerRef.current = window.setTimeout(() => setCacheFeedback(null), 2600);
    } catch {
      setCacheFeedback({ kind: "error", text: "Keshni tozalab bo'lmadi." });
    } finally {
      setIsClearingCache(false);
    }
  };

  const setTimedProfileFeedback = (next: { kind: "success" | "error"; text: string }) => {
    setProfileFeedback(next);
    if (profileTimerRef.current !== null) window.clearTimeout(profileTimerRef.current);
    profileTimerRef.current = window.setTimeout(() => setProfileFeedback(null), 3200);
  };

  const handleSaveProfile = async (e?: React.FormEvent) => {
    e?.preventDefault();
    setIsProfileBusy(true);
    setProfileFeedback(null);
    try {
      const payload = draftToProfilePayload(profileDraft);
      const res = await fetch("/api/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Saqlashda xatolik (${res.status}).`);
      }
      const data = await res.json();
      const confirmed: UserProfile = { ...EMPTY_USER_PROFILE, ...(data.profile || payload) };
      setSavedProfile(confirmed);
      setProfileDraft(profileToDraft(confirmed));
      onProfileChangeRef.current?.(confirmed);
      setTimedProfileFeedback({ kind: "success", text: "Profil saqlandi." });
    } catch (err: any) {
      setTimedProfileFeedback({ kind: "error", text: err?.message || "Saqlab bo'lmadi." });
    } finally {
      setIsProfileBusy(false);
    }
  };

  const handleRebuildProfile = async () => {
    setIsProfileBusy(true);
    setProfileFeedback(null);
    try {
      const res = await fetch("/api/profile/rebuild", { method: "POST" });
      if (!res.ok) throw new Error(`Xatolik (${res.status}).`);
      const data = await res.json();
      const rebuilt: UserProfile = { ...EMPTY_USER_PROFILE, ...(data.profile || {}) };
      setSavedProfile(rebuilt);
      setProfileDraft(profileToDraft(rebuilt));
      onProfileChangeRef.current?.(rebuilt);
      setTimedProfileFeedback({ kind: "success", text: "Suhbatlardan yangilandi." });
    } catch (err: any) {
      setTimedProfileFeedback({ kind: "error", text: err?.message || "Yangilab bo'lmadi." });
    } finally {
      setIsProfileBusy(false);
    }
  };

  const handleResetProfile = async () => {
    setIsProfileBusy(true);
    setProfileFeedback(null);
    try {
      const res = await fetch("/api/profile", { method: "DELETE" });
      if (!res.ok) throw new Error(`Xatolik (${res.status}).`);
      const data = await res.json();
      const cleared: UserProfile = { ...EMPTY_USER_PROFILE, ...(data.profile || {}) };
      setSavedProfile(cleared);
      setProfileDraft(profileToDraft(cleared));
      onProfileChangeRef.current?.(cleared);
      setTimedProfileFeedback({ kind: "success", text: "Profil tozalandi." });
    } catch (err: any) {
      setTimedProfileFeedback({ kind: "error", text: err?.message || "Tozalab bo'lmadi." });
    } finally {
      setIsProfileBusy(false);
    }
  };

  const setTimedBackendFeedback = (fb: { kind: "success" | "error"; text: string }) => {
    setBackendFeedback(fb);
    if (backendTimerRef.current !== null) window.clearTimeout(backendTimerRef.current);
    backendTimerRef.current = window.setTimeout(() => setBackendFeedback(null), 3600);
  };

  const handleSaveBackendSettings = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const validation = validateRuntimeSettingsDraft(backendDraft);
    if (validation.ok === false) {
      setTimedBackendFeedback({ kind: "error", text: validation.error });
      return;
    }
    setIsSavingBackend(true);
    setBackendFeedback(null);
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(validation.payload),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Saqlashda xatolik (${res.status}).`);
      }
      const saved: RuntimeBackendSettings = await res.json();
      const merged: RuntimeBackendSettings = {
        ...DEFAULT_RUNTIME_BACKEND_SETTINGS,
        ...saved,
        web_search_timeout_sec: normalizeWebSearchTimeout(saved.web_search_timeout_sec),
      };
      setSavedBackendSettings(merged);
      setBackendDraft(merged);
      onChangeWebSearchEnabled?.(Boolean(merged.web_search_enabled));
      const warnList = Array.isArray(saved.warnings) ? saved.warnings.filter(Boolean) : [];
      if (warnList.length > 0) {
        setTimedBackendFeedback({ kind: "error", text: `Saqlandi: ${warnList[0]}` });
      } else if (saved.model_reload_triggered) {
        setTimedBackendFeedback({ kind: "success", text: "Saqlandi — model qayta yuklanmoqda." });
      } else {
        setTimedBackendFeedback({ kind: "success", text: "Sozlamalar saqlandi." });
      }
    } catch (err: any) {
      setTimedBackendFeedback({ kind: "error", text: err?.message || "Saqlab bo'lmadi." });
    } finally {
      setIsSavingBackend(false);
    }
  };

  const handleTestWebConnectivity = async () => {
    setIsTestingWeb(true);
    setWebTestResult(null);
    try {
      const res = await fetch("/api/settings/test-web", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          timeout_sec: normalizeWebSearchTimeout(backendDraft.web_search_timeout_sec),
        }),
      });
      const data: WebConnectivityTestResult = await res.json();
      setWebTestResult(data);
    } catch {
      setWebTestResult({
        ok: false,
        latency_ms: 0,
        host: "offline",
        status_text: "Aloqa yo'q",
        message: "Server bilan aloqa testini bajarib bo'lmadi.",
      });
    } finally {
      setIsTestingWeb(false);
    }
  };

  if (!shouldRender) return null;

  const populatedProfileCount = countPopulatedProfileFields(savedProfile);
  const statusLabel =
    modelStatus?.status === "ready"
      ? "Tayyor"
      : modelStatus?.status === "error"
        ? "Xatolik"
        : modelStatus?.is_downloading && modelStatus.download_percent != null
          ? `Yuklanmoqda ${Math.round(modelStatus.download_percent)}%`
          : "Yuklanmoqda";
  const statusTextColor =
    modelStatus?.status === "ready"
      ? "text-emerald-700 dark:text-emerald-400"
      : modelStatus?.status === "error"
        ? "text-rose-600 dark:text-rose-400"
        : "text-amber-700 dark:text-amber-400";

  const clampPct = (val: number | undefined) => Math.max(0, Math.min(100, Number(val || 0)));

  const inputClass =
    "w-full h-9 px-3 rounded-lg bg-white dark:bg-[#111214] border border-zinc-200 dark:border-zinc-800 text-[13px] text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 dark:placeholder:text-zinc-500 focus:outline-none focus:border-zinc-400 dark:focus:border-zinc-600 transition-colors";

  const primaryBtnClass =
    "h-8 px-3.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 text-[13px] font-medium hover:bg-zinc-800 dark:hover:bg-white transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap shrink-0";

  const secondaryBtnClass =
    "h-8 px-3 rounded-lg border border-zinc-200 dark:border-zinc-800 text-[13px] text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800/70 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap shrink-0";

  const rowClass = "py-4 border-b border-zinc-200/80 dark:border-zinc-800/80 last:border-b-0";

  const dirtyTabs: Record<SettingsTab, boolean> = {
    model: false,
    search: isBackendDirty,
    prompt: isPromptDirty,
    profile: isProfileDirty,
    system: false,
  };

  return (
    <div
      id="settings-modal-backdrop"
      data-phase={phase}
      className={`studio-modal-backdrop fixed inset-0 z-[60] flex items-center justify-center bg-black/35 dark:bg-black/65 backdrop-blur-[2px] p-3 sm:p-5 ${
        phase === "exiting" ? "pointer-events-none" : ""
      }`}
      onClick={(e) => {
        if (e.target === e.currentTarget && isOpen && !isBusy) handleAttemptClose();
      }}
    >
      <div
        ref={modalPanelRef}
        tabIndex={-1}
        id="settings-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        data-phase={phase}
        className="studio-modal-panel w-full max-w-3xl h-[min(640px,88vh)] flex flex-col bg-white dark:bg-[#16181C] border border-zinc-200 dark:border-zinc-800 rounded-xl overflow-hidden text-zinc-900 dark:text-zinc-100 shadow-2xl focus:outline-none"
      >
        {/* Header */}
        <div className="h-12 px-5 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between shrink-0">
          <h2 id="settings-modal-title" className="text-[14px] font-semibold tracking-tight">
            Sozlamalar
          </h2>
          <div className="flex items-center gap-1">
            <button
              id="settings-refresh-btn"
              type="button"
              onClick={loadAllLiveData}
              disabled={isLoadingDiag || isBusy}
              aria-label="Yangilash"
              title="Yangilash"
              className="h-8 w-8 rounded-lg flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors cursor-pointer disabled:opacity-40"
            >
              <RefreshCw className={`w-4 h-4 ${isLoadingDiag ? "animate-spin" : ""}`} />
            </button>
            <button
              ref={closeBtnRef}
              id="settings-close-btn"
              type="button"
              disabled={isBusy}
              onClick={handleAttemptClose}
              aria-label="Sozlamalarni yopish"
              title="Yopish (Esc)"
              className="h-8 w-8 rounded-lg flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors cursor-pointer disabled:opacity-40"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Unsaved confirm strip */}
        {showUnsavedConfirm && (
          <div
            id="settings-unsaved-confirm"
            role="alertdialog"
            className="px-5 py-2.5 border-b border-amber-500/25 bg-amber-50 dark:bg-amber-950/30 flex items-center justify-between gap-3 shrink-0"
          >
            <span className="text-[13px] text-amber-900 dark:text-amber-200">
              Saqlanmagan o'zgarishlar bor.
            </span>
            <div className="flex items-center gap-2">
              <button
                ref={cancelDiscardBtnRef}
                id="settings-unsaved-stay-btn"
                type="button"
                onClick={() => {
                  setShowUnsavedConfirm(false);
                  window.setTimeout(() => closeBtnRef.current?.focus(), 20);
                }}
                className={secondaryBtnClass}
              >
                Qaytish
              </button>
              <button
                id="settings-unsaved-discard-btn"
                type="button"
                onClick={() => {
                  setSystemPrompt(savedPrompt);
                  setProfileDraft(profileToDraft(savedProfile));
                  setBackendDraft(savedBackendSettings);
                  setShowUnsavedConfirm(false);
                  onClose();
                }}
                className="h-8 px-3 rounded-lg bg-rose-600 hover:bg-rose-700 text-[13px] font-medium text-white transition-colors cursor-pointer"
              >
                Yopish
              </button>
            </div>
          </div>
        )}

        {/* Body: Sidebar Nav + Content */}
        <div className="flex-1 flex flex-col sm:flex-row min-h-0 overflow-hidden">
          <nav
            aria-label="Sozlamalar bo'limlari"
            className="flex sm:flex-col gap-0.5 p-2 sm:p-3 sm:w-44 shrink-0 border-b sm:border-b-0 sm:border-r border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-[#121417] overflow-x-auto sm:overflow-y-auto"
          >
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`h-8 px-3 rounded-lg text-left text-[13px] whitespace-nowrap flex items-center justify-between gap-2 transition-colors cursor-pointer shrink-0 ${
                    active
                      ? "bg-zinc-200/80 dark:bg-zinc-800 text-zinc-900 dark:text-zinc-100 font-medium"
                      : "text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800/50"
                  }`}
                >
                  <span>{tab.label}</span>
                  {dirtyTabs[tab.id] && (
                    <span className="text-[11px] text-amber-600 dark:text-amber-400" aria-label="Saqlanmagan">
                      *
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex-1 overflow-y-auto px-5 sm:px-6 py-2">
            {/* MODEL TAB */}
            {activeTab === "model" && (
              <div>
                <div className={rowClass}>
                  <div className="flex items-start justify-between gap-4">
                    <div className="min-w-0">
                      <p className="text-[13px] font-medium text-zinc-900 dark:text-zinc-100">
                        {modelStatus?.model_name || "Qwen/Qwen3.5-2B (GGUF Q5_K_M)"}
                      </p>
                      <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5 tabular-nums">
                        <span id="settings-model-status" className={statusTextColor}>
                          {statusLabel}
                        </span>
                        <span aria-hidden="true"> · </span>
                        <span>{modelStatus?.acceleration || "llama.cpp CPU"}</span>
                        {modelStatus?.parameters ? (
                          <>
                            <span aria-hidden="true"> · </span>
                            <span>{modelStatus.parameters}</span>
                          </>
                        ) : null}
                      </p>
                    </div>
                    <button
                      id="settings-clear-cache-btn"
                      type="button"
                      onClick={handleClearKvCache}
                      disabled={isClearingCache}
                      className={secondaryBtnClass}
                    >
                      Keshni tozalash
                    </button>
                  </div>
                  {cacheFeedback && (
                    <p
                      className={`text-[12px] mt-2 ${
                        cacheFeedback.kind === "success"
                          ? "text-emerald-700 dark:text-emerald-400"
                          : "text-rose-600 dark:text-rose-400"
                      }`}
                    >
                      {cacheFeedback.text}
                    </p>
                  )}
                </div>

                <div className={rowClass}>
                  <div className="flex items-center justify-between gap-4 flex-wrap">
                    <div>
                      <p className="text-[13px] font-medium">Fikrlash rejimi</p>
                      <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        {isFastMode
                          ? "Tezkor rejimda ichki fikrlash yashirin."
                          : "Murakkab savol va kod tahlilida chuqur fikrlash ishlaydi."}
                      </p>
                    </div>
                    <div className="flex items-center gap-0.5 p-0.5 rounded-lg bg-zinc-100 dark:bg-zinc-900">
                      {(
                        [
                          { id: "auto", label: "Avto" },
                          { id: "on", label: "Yoqiq" },
                          { id: "off", label: "O'chiq" },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          disabled={isFastMode}
                          title={isFastMode ? "Tezkor rejimda fikrlash o'chirilgan" : undefined}
                          onClick={() => {
                            if (!isFastMode) onChangeThinkMode(opt.id);
                          }}
                          className={`h-7 px-3 rounded-md text-[12px] font-medium transition-colors whitespace-nowrap ${
                            isFastMode
                              ? "opacity-45 cursor-not-allowed text-zinc-500 dark:text-zinc-500"
                              : "cursor-pointer " +
                                (thinkMode === opt.id
                                  ? "bg-white dark:bg-zinc-800 text-zinc-900 dark:text-zinc-100 shadow-xs"
                                  : "text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-100")
                          }`}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className={rowClass}>
                  <div className="flex items-center justify-between gap-4 mb-3">
                    <div>
                      <p className="text-[13px] font-medium">Ijodkorlik (temperature)</p>
                      <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        Past qiymat aniq kod uchun, yuqori qiymat erkin matn uchun qulay.
                      </p>
                    </div>
                    <span className="text-[13px] font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                      {temperature.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="settings-temperature-slider"
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => onChangeTemperature(Number(e.target.value))}
                    className="w-full accent-zinc-900 dark:accent-zinc-100 cursor-pointer"
                  />
                  <div className="mt-2.5 flex items-center gap-1.5 flex-wrap">
                    {TEMPERATURE_PRESETS.map((preset) => {
                      const active = Math.abs(temperature - preset.value) < 0.02;
                      return (
                        <button
                          key={preset.value}
                          type="button"
                          onClick={() => onChangeTemperature(preset.value)}
                          className={`h-7 px-2.5 rounded-md text-[12px] transition-colors cursor-pointer whitespace-nowrap tabular-nums ${
                            active
                              ? "bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 font-medium"
                              : "text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* SEARCH & PATHS TAB */}
            {activeTab === "search" && (
              <form onSubmit={handleSaveBackendSettings}>
                <div className={rowClass}>
                  <div className="flex items-center justify-between gap-4">
                    <div>
                      <p className="text-[13px] font-medium">Internet qidiruvi</p>
                      <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        Yangilik va faktlarni tekshirish uchun tezkor qidiruv.
                      </p>
                    </div>
                    <button
                      id="settings-web-search-toggle"
                      type="button"
                      role="switch"
                      aria-checked={backendDraft.web_search_enabled}
                      onClick={() =>
                        setBackendDraft((prev) => ({
                          ...prev,
                          web_search_enabled: !prev.web_search_enabled,
                        }))
                      }
                      className={`w-10 h-6 rounded-full p-0.5 transition-colors cursor-pointer shrink-0 ${
                        backendDraft.web_search_enabled
                          ? "bg-zinc-900 dark:bg-zinc-100"
                          : "bg-zinc-300 dark:bg-zinc-700"
                      }`}
                    >
                      <span
                        className={`block w-5 h-5 rounded-full bg-white dark:bg-zinc-900 transition-transform ${
                          backendDraft.web_search_enabled ? "translate-x-4" : "translate-x-0"
                        }`}
                      />
                    </button>
                  </div>
                </div>

                <div className={rowClass}>
                  <div className="flex items-center justify-between gap-4 mb-2">
                    <p className="text-[13px] font-medium">Kutish chegarasi</p>
                    <span className="text-[13px] font-mono tabular-nums text-zinc-700 dark:text-zinc-300">
                      {normalizeWebSearchTimeout(backendDraft.web_search_timeout_sec).toFixed(1)} s
                    </span>
                  </div>
                  <input
                    id="settings-web-timeout-slider"
                    type="range"
                    min={2}
                    max={8}
                    step={0.5}
                    value={normalizeWebSearchTimeout(backendDraft.web_search_timeout_sec)}
                    onChange={(e) =>
                      setBackendDraft((prev) => ({
                        ...prev,
                        web_search_timeout_sec: normalizeWebSearchTimeout(e.target.value),
                      }))
                    }
                    className="w-full accent-zinc-900 dark:accent-zinc-100 cursor-pointer"
                  />
                  <div className="mt-3 flex items-center gap-3 flex-wrap">
                    <button
                      id="settings-test-web-btn"
                      type="button"
                      onClick={handleTestWebConnectivity}
                      disabled={isTestingWeb}
                      className={secondaryBtnClass}
                    >
                      {isTestingWeb ? "Tekshirilmoqda..." : "Aloqani tekshirish"}
                    </button>
                    {webTestResult && (
                      <span
                        className={`text-[12px] ${
                          webTestResult.ok
                            ? "text-emerald-700 dark:text-emerald-400"
                            : "text-rose-600 dark:text-rose-400"
                        }`}
                      >
                        {webTestResult.status_text}
                        {webTestResult.latency_ms > 0 ? ` · ${webTestResult.latency_ms} ms` : ""}
                      </span>
                    )}
                  </div>
                </div>

                <div className={rowClass}>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <label className="block">
                      <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                        GGUF model yo'li
                      </span>
                      <input
                        type="text"
                        value={backendDraft.model_path}
                        onChange={(e) =>
                          setBackendDraft((prev) => ({ ...prev, model_path: e.target.value }))
                        }
                        placeholder="Avto"
                        className={inputClass}
                      />
                    </label>
                    <label className="block">
                      <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                        Oflayn bilimlar bazasi (.db)
                      </span>
                      <input
                        type="text"
                        value={backendDraft.rag_db_path}
                        onChange={(e) =>
                          setBackendDraft((prev) => ({ ...prev, rag_db_path: e.target.value }))
                        }
                        placeholder="backend/offline_rag.db"
                        className={inputClass}
                      />
                    </label>
                  </div>
                  <div className="mt-4 flex items-center justify-between gap-3">
                    <span
                      className={`text-[12px] ${
                        backendFeedback?.kind === "error"
                          ? "text-rose-600 dark:text-rose-400"
                          : "text-emerald-700 dark:text-emerald-400"
                      }`}
                    >
                      {backendFeedback?.text || ""}
                    </span>
                    <button
                      id="settings-save-backend-btn"
                      type="submit"
                      disabled={isSavingBackend || !isBackendDirty}
                      className={primaryBtnClass}
                    >
                      {isSavingBackend ? "Saqlanmoqda..." : "Saqlash"}
                    </button>
                  </div>
                </div>
              </form>
            )}

            {/* SYSTEM PROMPT TAB */}
            {activeTab === "prompt" && (
              <div className="py-4 flex flex-col gap-3 h-full">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-[13px] font-medium">Asosiy tizim ko'rsatmasi</p>
                    <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                      Modelning fikrlash uslubi, tili va o'zini tutishi shu yerda belgilanadi.
                    </p>
                  </div>
                  <span className="text-[12px] font-mono tabular-nums text-zinc-400 shrink-0">
                    {systemPrompt.length} belgi
                  </span>
                </div>
                <textarea
                  id="settings-system-prompt-textarea"
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  rows={12}
                  spellCheck={false}
                  className="flex-1 min-h-[260px] w-full p-3 rounded-lg bg-zinc-50 dark:bg-[#111214] border border-zinc-200 dark:border-zinc-800 text-[12.5px] leading-relaxed font-mono text-zinc-900 dark:text-zinc-100 focus:outline-none focus:border-zinc-400 dark:focus:border-zinc-600 resize-none"
                />
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <span
                    className={`text-[12px] ${
                      promptFeedback?.kind === "error"
                        ? "text-rose-600 dark:text-rose-400"
                        : "text-emerald-700 dark:text-emerald-400"
                    }`}
                  >
                    {promptFeedback?.text || ""}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      id="settings-reset-prompt-btn"
                      type="button"
                      disabled={!defaultPrompt || isSavingPrompt}
                      onClick={() => handleSavePrompt(defaultPrompt)}
                      className={secondaryBtnClass}
                    >
                      Standartga qaytarish
                    </button>
                    <button
                      id="settings-save-prompt-btn"
                      type="button"
                      disabled={isSavingPrompt || !isPromptDirty}
                      onClick={() => handleSavePrompt()}
                      className={primaryBtnClass}
                    >
                      {isSavingPrompt ? "Saqlanmoqda..." : "Saqlash"}
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* PROFILE TAB */}
            {activeTab === "profile" && (
              <form onSubmit={handleSaveProfile} className="py-4 space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <p className="text-[13px] font-medium">Shaxsiy profil</p>
                    <p className="text-[12px] text-zinc-500 dark:text-zinc-400 mt-0.5 tabular-nums">
                      {populatedProfileCount > 0
                        ? `${populatedProfileCount} maydon to'ldirilgan`
                        : "Hozircha ma'lumot kiritilmagan"}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={handleRebuildProfile}
                      disabled={isProfileBusy}
                      className={secondaryBtnClass}
                    >
                      Suhbatlardan yangilash
                    </button>
                    <button
                      type="button"
                      onClick={handleResetProfile}
                      disabled={isProfileBusy}
                      className={secondaryBtnClass}
                    >
                      Tozalash
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <label className="block">
                    <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                      Ism
                    </span>
                    <input
                      type="text"
                      value={profileDraft.name}
                      onChange={(e) =>
                        setProfileDraft((p) => ({ ...p, name: e.target.value }))
                      }
                      placeholder="Masalan: Murod"
                      className={inputClass}
                    />
                  </label>
                  <label className="block">
                    <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                      Yo'nalish
                    </span>
                    <input
                      type="text"
                      value={profileDraft.role}
                      onChange={(e) =>
                        setProfileDraft((p) => ({ ...p, role: e.target.value }))
                      }
                      placeholder="Dasturchi, talaba..."
                      className={inputClass}
                    />
                  </label>
                  <label className="block">
                    <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                      Javob uslubi
                    </span>
                    <select
                      value={profileDraft.response_style || ""}
                      onChange={(e) =>
                        setProfileDraft((p) => ({ ...p, response_style: e.target.value }))
                      }
                      className={inputClass}
                    >
                      {STANDARD_STYLES.map((st) => (
                        <option key={st || "empty"} value={st}>
                          {st || "Tanlanmagan"}
                        </option>
                      ))}
                      {profileDraft.response_style &&
                        !STANDARD_STYLES.includes(profileDraft.response_style) && (
                          <option value={profileDraft.response_style}>
                            {profileDraft.response_style}
                          </option>
                        )}
                    </select>
                  </label>
                  <label className="block">
                    <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                      Til
                    </span>
                    <select
                      value={profileDraft.language_pref || ""}
                      onChange={(e) =>
                        setProfileDraft((p) => ({ ...p, language_pref: e.target.value }))
                      }
                      className={inputClass}
                    >
                      {STANDARD_LANGS.map((lang) => (
                        <option key={lang || "empty"} value={lang}>
                          {lang || "Avto"}
                        </option>
                      ))}
                      {profileDraft.language_pref &&
                        !STANDARD_LANGS.includes(profileDraft.language_pref) && (
                          <option value={profileDraft.language_pref}>
                            {profileDraft.language_pref}
                          </option>
                        )}
                    </select>
                  </label>
                </div>

                <label className="block">
                  <span className="block text-[12px] text-zinc-600 dark:text-zinc-400 mb-1.5">
                    Asosiy qiziqish va izohlar
                  </span>
                  <textarea
                    rows={3}
                    value={profileDraft.custom_notes}
                    onChange={(e) =>
                      setProfileDraft((p) => ({ ...p, custom_notes: e.target.value }))
                    }
                    placeholder="Masalan: TypeScript, Python, sodda tushuntirishlarni afzal ko'raman."
                    className="w-full p-3 rounded-lg bg-white dark:bg-[#111214] border border-zinc-200 dark:border-zinc-800 text-[13px] text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 focus:outline-none focus:border-zinc-400 dark:focus:border-zinc-600 resize-none"
                  />
                </label>

                <div className="flex items-center justify-between gap-3">
                  <span
                    className={`text-[12px] ${
                      profileFeedback?.kind === "error"
                        ? "text-rose-600 dark:text-rose-400"
                        : "text-emerald-700 dark:text-emerald-400"
                    }`}
                  >
                    {profileFeedback?.text || ""}
                  </span>
                  <button
                    type="submit"
                    disabled={isProfileBusy || !isProfileDirty}
                    className={primaryBtnClass}
                  >
                    {isProfileBusy ? "Saqlanmoqda..." : "Saqlash"}
                  </button>
                </div>
              </form>
            )}

            {/* SYSTEM TAB */}
            {activeTab === "system" && (
              <div>
                {diagError && (
                  <p className="py-3 text-[13px] text-rose-600 dark:text-rose-400">{diagError}</p>
                )}
                {diagnostics ? (
                  <>
                    <div className={rowClass}>
                      <div className="flex items-baseline justify-between gap-4 mb-2">
                        <span className="text-[13px] font-medium">Xotira (RAM)</span>
                        <span className="text-[12px] font-mono tabular-nums text-zinc-600 dark:text-zinc-400">
                          {diagnostics.ram.used_gb} / {diagnostics.ram.total_gb} GB ·{" "}
                          {clampPct(diagnostics.ram.percent).toFixed(0)}%
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-zinc-800 dark:bg-zinc-200 transition-all"
                          style={{ width: `${clampPct(diagnostics.ram.percent)}%` }}
                        />
                      </div>
                    </div>

                    <div className={rowClass}>
                      <div className="flex items-baseline justify-between gap-4 mb-2">
                        <span className="text-[13px] font-medium">Protsessor (CPU)</span>
                        <span className="text-[12px] font-mono tabular-nums text-zinc-600 dark:text-zinc-400">
                          {clampPct(diagnostics.cpu.percent).toFixed(0)}% ·{" "}
                          {diagnostics.cpu.cores} yadro
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-zinc-800 dark:bg-zinc-200 transition-all"
                          style={{ width: `${clampPct(diagnostics.cpu.percent)}%` }}
                        />
                      </div>
                    </div>

                    <div className={rowClass}>
                      <div className="flex items-baseline justify-between gap-4 mb-2">
                        <span className="text-[13px] font-medium">Disk</span>
                        <span className="text-[12px] font-mono tabular-nums text-zinc-600 dark:text-zinc-400">
                          {diagnostics.disk.used_gb} / {diagnostics.disk.total_gb} GB ·{" "}
                          {clampPct(diagnostics.disk.percent).toFixed(0)}%
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-zinc-800 dark:bg-zinc-200 transition-all"
                          style={{ width: `${clampPct(diagnostics.disk.percent)}%` }}
                        />
                      </div>
                    </div>

                    <div className={rowClass}>
                      <div className="flex items-baseline justify-between gap-4">
                        <span className="text-[13px] font-medium">Baza yo'li</span>
                        <span className="text-[12px] font-mono text-zinc-500 dark:text-zinc-400 truncate max-w-[340px]">
                          {savedBackendSettings.resolved_rag_db_path || "backend/offline_rag.db"}
                        </span>
                      </div>
                    </div>
                  </>
                ) : (
                  <p className="py-6 text-[13px] text-zinc-500 dark:text-zinc-400">
                    {isLoadingDiag ? "Yuklanmoqda..." : "Ma'lumot mavjud emas."}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
