export type SessionDateGroupKey = "today" | "yesterday" | "last7days" | "older";

export interface SessionDateGroup<T> {
  key: SessionDateGroupKey;
  label: string;
  items: T[];
}

const GROUP_META: ReadonlyArray<{ key: SessionDateGroupKey; label: string }> = [
  { key: "today", label: "Bugun" },
  { key: "yesterday", label: "Kecha" },
  { key: "last7days", label: "So'nggi 7 kun" },
  { key: "older", label: "Oldingi suhbatlar" },
];

export function parseSessionTimestamp(raw?: string | null): Date | null {
  if (!raw || typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  // SQLite CURRENT_TIMESTAMP produces "YYYY-MM-DD HH:MM:SS" in UTC without TZ suffix.
  const sqliteMatch = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?$/.test(trimmed);
  const normalized = sqliteMatch ? `${trimmed.replace(" ", "T")}Z` : trimmed;
  const parsed = new Date(normalized);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

export function groupSessionsByDate<T extends { updated_at?: string | null }>(
  sessions: readonly T[],
  now: Date = new Date(),
): SessionDateGroup<T>[] {
  if (!sessions.length) return [];

  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const yesterdayStart = todayStart - 86_400_000;
  const last7DaysStart = todayStart - 7 * 86_400_000;

  const buckets: Record<SessionDateGroupKey, T[]> = {
    today: [],
    yesterday: [],
    last7days: [],
    older: [],
  };

  for (const session of sessions) {
    const dt = parseSessionTimestamp(session.updated_at);
    if (!dt) {
      buckets.older.push(session);
      continue;
    }
    const ts = dt.getTime();
    if (ts >= todayStart) {
      buckets.today.push(session);
    } else if (ts >= yesterdayStart) {
      buckets.yesterday.push(session);
    } else if (ts >= last7DaysStart) {
      buckets.last7days.push(session);
    } else {
      buckets.older.push(session);
    }
  }

  return GROUP_META.filter((g) => buckets[g.key].length > 0).map((g) => ({
    key: g.key,
    label: g.label,
    items: buckets[g.key],
  }));
}
