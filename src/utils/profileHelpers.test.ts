import test from "node:test";
import assert from "node:assert/strict";
import {
  EMPTY_USER_PROFILE,
  countPopulatedProfileFields,
  draftToProfilePayload,
  getProfileDisplayMeta,
  isProfileDraftDirty,
  profileToDraft,
} from "./profileHelpers";

test("profileToDraft and draftToProfilePayload round-trip cleanly with deduplication", () => {
  const draft = profileToDraft({
    name: "Murod",
    preferred_address: "Dear Murod",
    forbidden_addresses: ["Murod Dada"],
    role: "Backend dasturchi",
    tech_stack: ["Python", "React"],
    response_style: "Qisqa va aniq",
    language_pref: "O'zbekcha",
    pinned_facts: ["FastAPI ishlataman"],
    custom_notes: "Test yoz",
  });

  assert.equal(draft.forbidden_addresses_text, "Murod Dada");
  assert.equal(draft.tech_stack_text, "Python, React");

  const payload = draftToProfilePayload({
    ...draft,
    forbidden_addresses_text: "Murod Dada, dear murod, murod dada",
    tech_stack_text: "Python, python, TypeScript, React",
  });

  assert.deepEqual(payload.forbidden_addresses, ["Murod Dada"]);
  assert.deepEqual(payload.tech_stack, ["Python", "TypeScript", "React"]);
});

test("isProfileDraftDirty detects edits accurately", () => {
  const saved = {
    ...EMPTY_USER_PROFILE,
    name: "Murod",
    preferred_address: "Dear Murod",
    forbidden_addresses: ["Murod Dada"],
  };
  const draft = profileToDraft(saved);
  assert.equal(isProfileDraftDirty(draft, saved), false);

  assert.equal(
    isProfileDraftDirty({ ...draft, role: "Full-stack dasturchi" }, saved),
    true,
  );
  assert.equal(countPopulatedProfileFields(saved), 3);
});

test("getProfileDisplayMeta derives displayName, initial, and role without hardcoding", () => {
  const named = getProfileDisplayMeta({
    ...EMPTY_USER_PROFILE,
    name: "  azizbek  karimov ",
    role: "Senior muhandis",
  });
  assert.deepEqual(named, {
    displayName: "azizbek karimov",
    initial: "A",
    role: "Senior muhandis",
    hasCustomName: true,
  });

  const addressOnly = getProfileDisplayMeta({
    ...EMPTY_USER_PROFILE,
    name: "",
    preferred_address: "Ustoz",
  });
  assert.equal(addressOnly.displayName, "Ustoz");
  assert.equal(addressOnly.initial, "U");
  assert.equal(addressOnly.hasCustomName, true);

  const empty = getProfileDisplayMeta(EMPTY_USER_PROFILE);
  assert.equal(empty.displayName, "Foydalanuvchi");
  assert.equal(empty.initial, "F");
  assert.equal(empty.hasCustomName, false);
});

