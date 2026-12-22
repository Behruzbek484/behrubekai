import test from "node:test";
import assert from "node:assert/strict";
import { groupSessionsByDate, parseSessionTimestamp } from "./sessionGrouping.ts";

test("parseSessionTimestamp parses SQLite UTC and ISO strings safely", () => {
  const sqliteDt = parseSessionTimestamp("2026-12-21 08:30:00");
  assert.ok(sqliteDt);
  assert.equal(sqliteDt.toISOString(), "2026-12-21T08:30:00.000Z");

  const isoDt = parseSessionTimestamp("2026-12-20T12:15:00Z");
  assert.ok(isoDt);
  assert.equal(isoDt.toISOString(), "2026-12-20T12:15:00.000Z");

  assert.equal(parseSessionTimestamp(""), null);
  assert.equal(parseSessionTimestamp("not-a-date"), null);
  assert.equal(parseSessionTimestamp(null), null);
});

test("groupSessionsByDate buckets sessions into Uzbek chronological groups", () => {
  const now = new Date(2026, 11, 21, 15, 0, 0); // Dec 21, 2026 15:00 local
  const isoLocalOffset = (year: number, month: number, day: number, hour: number) =>
    new Date(year, month, day, hour, 0, 0).toISOString();

  const sessions = [
    { id: "today", updated_at: isoLocalOffset(2026, 11, 21, 9) },
    { id: "yesterday", updated_at: isoLocalOffset(2026, 11, 20, 18) },
    { id: "week", updated_at: isoLocalOffset(2026, 11, 16, 10) },
    { id: "old", updated_at: isoLocalOffset(2026, 10, 1, 10) },
    { id: "invalid", updated_at: "" },
  ];

  const groups = groupSessionsByDate(sessions, now);
  assert.deepEqual(
    groups.map((g) => ({ key: g.key, label: g.label, ids: g.items.map((x) => x.id) })),
    [
      { key: "today", label: "Bugun", ids: ["today"] },
      { key: "yesterday", label: "Kecha", ids: ["yesterday"] },
      { key: "last7days", label: "So'nggi 7 kun", ids: ["week"] },
      { key: "older", label: "Oldingi suhbatlar", ids: ["old", "invalid"] },
    ],
  );
});

test("groupSessionsByDate omits empty groups and handles empty input", () => {
  assert.deepEqual(groupSessionsByDate([], new Date()), []);
  const now = new Date(2026, 11, 21, 15, 0, 0);
  const groups = groupSessionsByDate(
    [{ id: "only-today", updated_at: new Date(2026, 11, 21, 12, 0, 0).toISOString() }],
    now,
  );
  assert.equal(groups.length, 1);
  assert.equal(groups[0].label, "Bugun");
});
