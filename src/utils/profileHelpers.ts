import type { RuntimeBackendSettings, UserProfile } from "../types/studio";

export interface ProfileFormDraft {
  name: string;
  preferred_address: string;
  forbidden_addresses_text: string;
  role: string;
  tech_stack_text: string;
  response_style: string;
  language_pref: string;
  pinned_facts_text: string;
  custom_notes: string;
}

export const EMPTY_USER_PROFILE: UserProfile = {
  name: "",
  preferred_address: "",
  forbidden_addresses: [],
  role: "",
  tech_stack: [],
  response_style: "",
  language_pref: "",
  pinned_facts: [],
  custom_notes: "",
  updated_at: "",
};

function dedupeList(items: string[], maxItems: number): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of items) {
    const clean = raw.replace(/\s+/g, " ").trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
    if (out.length >= maxItems) break;
  }
  return out;
}

export function profileToDraft(profile?: Partial<UserProfile> | null): ProfileFormDraft {
  const p = profile || {};
  return {
    name: typeof p.name === "string" ? p.name : "",
    preferred_address: typeof p.preferred_address === "string" ? p.preferred_address : "",
    forbidden_addresses_text: Array.isArray(p.forbidden_addresses)
      ? p.forbidden_addresses.join(", ")
      : "",
    role: typeof p.role === "string" ? p.role : "",
    tech_stack_text: Array.isArray(p.tech_stack) ? p.tech_stack.join(", ") : "",
    response_style: typeof p.response_style === "string" ? p.response_style : "",
    language_pref: typeof p.language_pref === "string" ? p.language_pref : "",
    pinned_facts_text: Array.isArray(p.pinned_facts) ? p.pinned_facts.join("\n") : "",
    custom_notes: typeof p.custom_notes === "string" ? p.custom_notes : "",
  };
}

export function draftToProfilePayload(draft: ProfileFormDraft): Omit<UserProfile, "updated_at"> {
  const preferred = draft.preferred_address.replace(/\s+/g, " ").trim();
  const prefLow = preferred.toLowerCase();
  const forbidden = dedupeList(draft.forbidden_addresses_text.split(/[,;\n]+/), 8).filter(
    (item) => !prefLow || item.toLowerCase() !== prefLow,
  );
  const techStack = dedupeList(draft.tech_stack_text.split(/[,;\n]+/), 12);
  const pinnedFacts = dedupeList(draft.pinned_facts_text.split(/\n+/), 8);

  return {
    name: draft.name.replace(/\s+/g, " ").trim(),
    preferred_address: preferred,
    forbidden_addresses: forbidden,
    role: draft.role.replace(/\s+/g, " ").trim(),
    tech_stack: techStack,
    response_style: draft.response_style.replace(/\s+/g, " ").trim(),
    language_pref: draft.language_pref.replace(/\s+/g, " ").trim(),
    pinned_facts: pinnedFacts,
    custom_notes: draft.custom_notes.trim(),
  };
}

export function isProfileDraftDirty(
  draft: ProfileFormDraft,
  savedProfile: UserProfile,
): boolean {
  const current = draftToProfilePayload(draft);
  const saved = draftToProfilePayload(profileToDraft(savedProfile));
  return JSON.stringify(current) !== JSON.stringify(saved);
}

export function countPopulatedProfileFields(profile: UserProfile): number {
  let count = 0;
  if (profile.name.trim()) count += 1;
  if (profile.preferred_address.trim()) count += 1;
  if (profile.forbidden_addresses.length > 0) count += 1;
  if (profile.role.trim()) count += 1;
  if (profile.tech_stack.length > 0) count += 1;
  if (profile.response_style.trim()) count += 1;
  if (profile.language_pref.trim()) count += 1;
  if (profile.pinned_facts.length > 0) count += 1;
  if (profile.custom_notes.trim()) count += 1;
  return count;
}

export const DEFAULT_RUNTIME_BACKEND_SETTINGS: RuntimeBackendSettings = {
  web_search_enabled: true,
  web_search_timeout_sec: 3.0,
  min_web_timeout_sec: 2.0,
  max_web_timeout_sec: 8.0,
  model_path: "",
  rag_db_path: "",
  resolved_model_path: "",
  model_exists: false,
  resolved_rag_db_path: "",
  rag_db_exists: false,
};

export function normalizeWebSearchTimeout(raw: unknown): number {
  const num = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(num)) return 3.0;
  const clamped = Math.max(2.0, Math.min(8.0, num));
  return Math.round(clamped * 10) / 10;
}

export function validateRuntimeSettingsDraft(
  draft: Pick<RuntimeBackendSettings, "web_search_enabled" | "web_search_timeout_sec" | "model_path" | "rag_db_path">,
): { ok: true; payload: { web_search_enabled: boolean; web_search_timeout_sec: number; model_path: string; rag_db_path: string } } | { ok: false; error: string } {
  const modelPath = (draft.model_path || "").trim();
  const ragDbPath = (draft.rag_db_path || "").trim();
  if (modelPath && !modelPath.toLowerCase().endsWith(".gguf")) {
    return { ok: false, error: "Model fayl yo'li .gguf bilan tugashi kerak." };
  }
  if (ragDbPath && ![".db", ".sqlite", ".sqlite3"].some((ext) => ragDbPath.toLowerCase().endsWith(ext))) {
    return { ok: false, error: "RAG baza yo'li .db, .sqlite yoki .sqlite3 bilan tugashi kerak." };
  }
  return {
    ok: true,
    payload: {
      web_search_enabled: Boolean(draft.web_search_enabled),
      web_search_timeout_sec: normalizeWebSearchTimeout(draft.web_search_timeout_sec),
      model_path: modelPath,
      rag_db_path: ragDbPath,
    },
  };
}

export function isRuntimeSettingsDirty(
  draft: Pick<RuntimeBackendSettings, "web_search_enabled" | "web_search_timeout_sec" | "model_path" | "rag_db_path">,
  saved: Pick<RuntimeBackendSettings, "web_search_enabled" | "web_search_timeout_sec" | "model_path" | "rag_db_path">,
): boolean {
  return (
    Boolean(draft.web_search_enabled) !== Boolean(saved.web_search_enabled) ||
    normalizeWebSearchTimeout(draft.web_search_timeout_sec) !== normalizeWebSearchTimeout(saved.web_search_timeout_sec) ||
    (draft.model_path || "").trim() !== (saved.model_path || "").trim() ||
    (draft.rag_db_path || "").trim() !== (saved.rag_db_path || "").trim()
  );
}

export interface ProfileDisplayMeta {
  displayName: string;
  initial: string;
  role: string;
  hasCustomName: boolean;
}

export function getProfileDisplayMeta(
  profile?: Partial<UserProfile> | null,
): ProfileDisplayMeta {
  const rawName =
    typeof profile?.name === "string" ? profile.name.replace(/\s+/g, " ").trim() : "";
  const rawAddress =
    typeof profile?.preferred_address === "string"
      ? profile.preferred_address.replace(/\s+/g, " ").trim()
      : "";
  const role =
    typeof profile?.role === "string" ? profile.role.replace(/\s+/g, " ").trim() : "";

  const resolved = rawName || rawAddress;
  const displayName = resolved || "Foydalanuvchi";
  const cleanedForInitial = displayName.replace(/^[^\p{L}\p{N}]+/u, "") || displayName;
  const firstChar = Array.from(cleanedForInitial)[0] || "F";
  const initial = firstChar.toLocaleUpperCase("uz-UZ");

  return {
    displayName,
    initial,
    role,
    hasCustomName: Boolean(resolved),
  };
}


