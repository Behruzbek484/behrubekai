import test from "node:test";
import assert from "node:assert/strict";
import {
  UI_LAYER_PRIORITY,
  computeFocusWrapIndex,
  createUiLayerManager,
} from "../uiLayerStack";

test("uiLayerManager dispatches Escape strictly to highest priority layer only", () => {
  const mgr = createUiLayerManager();
  const closed: string[] = [];

  mgr.register({
    id: "workspace",
    priority: UI_LAYER_PRIORITY.WORKSPACE,
    onEscape: () => closed.push("workspace"),
  });
  mgr.register({
    id: "mobile-sidebar",
    priority: UI_LAYER_PRIORITY.MOBILE_SIDEBAR,
    onEscape: () => closed.push("mobile-sidebar"),
  });
  const unregModal = mgr.register({
    id: "settings-modal",
    priority: UI_LAYER_PRIORITY.MODAL,
    onEscape: () => closed.push("settings-modal"),
  });

  assert.equal(mgr.getTopLayerId(), "settings-modal");
  assert.equal(mgr.handleEscape(), true);
  assert.deepEqual(closed, ["settings-modal"]);

  unregModal();
  assert.equal(mgr.getTopLayerId(), "mobile-sidebar");
  assert.equal(mgr.handleEscape(), true);
  assert.deepEqual(closed, ["settings-modal", "mobile-sidebar"]);
});

test("uiLayerManager breaks equal-priority ties in favor of most recently registered layer", () => {
  const mgr = createUiLayerManager();
  const closed: string[] = [];

  mgr.register({
    id: "popover-1",
    priority: UI_LAYER_PRIORITY.DROPDOWN,
    onEscape: () => closed.push("popover-1"),
  });
  mgr.register({
    id: "popover-2",
    priority: UI_LAYER_PRIORITY.DROPDOWN,
    onEscape: () => closed.push("popover-2"),
  });

  assert.equal(mgr.getTopLayerId(), "popover-2");
  mgr.handleEscape();
  assert.deepEqual(closed, ["popover-2"]);
});

test("notifyExclusiveMenuOpen instructs other menus to close while keeping opener intact", () => {
  const mgr = createUiLayerManager();
  const openState: Record<string, boolean> = {
    chatMode: true,
    snapshot: true,
    status: false,
  };

  mgr.subscribeExclusiveMenu((openedId) => {
    if (openedId !== "chatMode") openState.chatMode = false;
  });
  mgr.subscribeExclusiveMenu((openedId) => {
    if (openedId !== "snapshot") openState.snapshot = false;
  });
  mgr.subscribeExclusiveMenu((openedId) => {
    if (openedId !== "status") openState.status = false;
  });

  openState.status = true;
  mgr.notifyExclusiveMenuOpen("status");

  assert.deepEqual(openState, {
    chatMode: false,
    snapshot: false,
    status: true,
  });
});

test("computeFocusWrapIndex wraps Tab and Shift+Tab cleanly inside modal bounds", () => {
  assert.equal(computeFocusWrapIndex(0, 4, true), 3);
  assert.equal(computeFocusWrapIndex(3, 4, false), 0);
  assert.equal(computeFocusWrapIndex(1, 4, false), null);
  assert.equal(computeFocusWrapIndex(1, 4, true), null);
  assert.equal(computeFocusWrapIndex(-1, 4, false), 0);
  assert.equal(computeFocusWrapIndex(-1, 4, true), 3);
  assert.equal(computeFocusWrapIndex(0, 0, false), null);
});
