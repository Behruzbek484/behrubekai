import test from "node:test";
import assert from "node:assert/strict";
import {
  createTurnNavState,
  onFinalProjectUpdated,
  onStreamLiveFileUpdate,
  onUserCloseWorkspace,
  onUserOpenWorkspace,
  onUserSelectArtifactTab,
  resolveActiveSidebarSection,
} from "../workspaceNavigation";

test("auto-opens workspace on first streamed file update and switches to code once", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  assert.equal(r1.shouldOpen, true);
  assert.equal(r1.targetTab, "code");
  assert.equal(r1.nextState.autoOpened, true);

  const r2 = onStreamLiveFileUpdate(r1.nextState, false);
  assert.equal(r2.shouldOpen, false);
  assert.equal(r2.targetTab, null);
});

test("keeps user in Chat if they close workspace mid-stream", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  assert.equal(r1.shouldOpen, true);

  const dismissed = onUserCloseWorkspace(r1.nextState, true);
  assert.equal(dismissed.userDismissed, true);

  const r2 = onStreamLiveFileUpdate(dismissed, false);
  assert.equal(r2.shouldOpen, false);
  assert.equal(r2.targetTab, null);

  const finalDecision = onFinalProjectUpdated(r2.nextState, true);
  assert.equal(finalDecision.shouldOpen, false);
  assert.equal(finalDecision.targetTab, null);
});

test("keeps user on Preview if they switch to Ko'rinish mid-stream", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  assert.equal(r1.targetTab, "code");

  const pinnedPreview = onUserSelectArtifactTab(r1.nextState, "preview", true);
  assert.equal(pinnedPreview.userPinnedTab, "preview");

  const r2 = onStreamLiveFileUpdate(pinnedPreview, false);
  assert.equal(r2.shouldOpen, false);
  assert.equal(r2.targetTab, null);

  const finalDecision = onFinalProjectUpdated(r2.nextState, true);
  assert.equal(finalDecision.shouldOpen, true);
  assert.equal(finalDecision.targetTab, null);
});

test("keeps user on Code at turn end if they explicitly chose Code mid-stream", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  const pinnedCode = onUserSelectArtifactTab(r1.nextState, "code", true);

  const finalDecision = onFinalProjectUpdated(pinnedCode, true);
  assert.equal(finalDecision.shouldOpen, true);
  assert.equal(finalDecision.targetTab, null);
});

test("final project_updated switches to preview when user neither dismissed nor pinned tab", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  const finalDecision = onFinalProjectUpdated(r1.nextState, true);
  assert.equal(finalDecision.shouldOpen, true);
  assert.equal(finalDecision.targetTab, "preview");
});

test("explicit user open after dismissing clears dismissal", () => {
  const s0 = createTurnNavState();
  const r1 = onStreamLiveFileUpdate(s0, false);
  const dismissed = onUserCloseWorkspace(r1.nextState, true);
  const reopened = onUserOpenWorkspace(dismissed, "preview", true);
  assert.equal(reopened.userDismissed, false);
  assert.equal(reopened.userPinnedTab, "preview");

  const r2 = onStreamLiveFileUpdate(reopened, false);
  assert.equal(r2.targetTab, null);
});

test("resolveActiveSidebarSection keeps code and projects mutually exclusive", () => {
  assert.equal(
    resolveActiveSidebarSection({
      isArtifactOpen: false,
      artifactTab: "preview",
      currentProjectId: null,
    }),
    "chat",
  );
  assert.equal(
    resolveActiveSidebarSection({
      isArtifactOpen: true,
      artifactTab: "code",
      currentProjectId: null,
    }),
    "code",
  );
  assert.equal(
    resolveActiveSidebarSection({
      isArtifactOpen: true,
      artifactTab: "code",
      currentProjectId: 42,
    }),
    "code",
  );
  assert.equal(
    resolveActiveSidebarSection({
      isArtifactOpen: true,
      artifactTab: "preview",
      currentProjectId: 42,
    }),
    "projects",
  );
  assert.equal(
    resolveActiveSidebarSection({
      isArtifactOpen: false,
      artifactTab: "code",
      currentProjectId: 42,
    }),
    "projects",
  );
});

