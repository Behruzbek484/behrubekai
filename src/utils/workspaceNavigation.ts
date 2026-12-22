import type { ArtifactTab, SidebarSection } from "../types/studio";

export interface TurnNavState {
  autoOpened: boolean;
  userDismissed: boolean;
  userPinnedTab: ArtifactTab | null;
}

export interface StreamNavDecision {
  nextState: TurnNavState;
  shouldOpen: boolean;
  targetTab: ArtifactTab | null;
}

export function createTurnNavState(): TurnNavState {
  return {
    autoOpened: false,
    userDismissed: false,
    userPinnedTab: null,
  };
}

export function onStreamLiveFileUpdate(
  state: TurnNavState,
  isDone: boolean,
): StreamNavDecision {
  if (state.userDismissed) {
    return {
      nextState: state,
      shouldOpen: false,
      targetTab: null,
    };
  }

  if (state.userPinnedTab !== null) {
    const shouldOpen = !state.autoOpened;
    return {
      nextState: shouldOpen ? { ...state, autoOpened: true } : state,
      shouldOpen,
      targetTab: null,
    };
  }

  if (!state.autoOpened) {
    return {
      nextState: {
        ...state,
        autoOpened: true,
      },
      shouldOpen: true,
      targetTab: isDone ? null : "code",
    };
  }

  return {
    nextState: state,
    shouldOpen: false,
    targetTab: null,
  };
}

export function onUserCloseWorkspace(
  state: TurnNavState,
  isGenerating: boolean,
): TurnNavState {
  if (!isGenerating) {
    return state;
  }
  return {
    ...state,
    userDismissed: true,
  };
}

export function onUserOpenWorkspace(
  state: TurnNavState,
  tab: ArtifactTab | null,
  isGenerating: boolean,
): TurnNavState {
  return {
    ...state,
    userDismissed: false,
    userPinnedTab: isGenerating ? (tab ?? state.userPinnedTab) : state.userPinnedTab,
  };
}

export function onUserSelectArtifactTab(
  state: TurnNavState,
  tab: ArtifactTab,
  isGenerating: boolean,
): TurnNavState {
  return {
    ...state,
    userDismissed: false,
    userPinnedTab: isGenerating ? tab : state.userPinnedTab,
  };
}

export function onFinalProjectUpdated(
  state: TurnNavState,
  hasPreviewableContent: boolean,
): StreamNavDecision {
  if (state.userDismissed) {
    return {
      nextState: state,
      shouldOpen: false,
      targetTab: null,
    };
  }

  if (state.userPinnedTab !== null) {
    return {
      nextState: { ...state, autoOpened: true },
      shouldOpen: true,
      targetTab: null,
    };
  }

  return {
    nextState: { ...state, autoOpened: true },
    shouldOpen: true,
    targetTab: hasPreviewableContent ? "preview" : null,
  };
}

export function resolveActiveSidebarSection(params: {
  isArtifactOpen: boolean;
  artifactTab: ArtifactTab;
  currentProjectId: number | null;
}): SidebarSection {
  if (params.isArtifactOpen && params.artifactTab === "code") {
    return "code";
  }
  if (params.currentProjectId !== null) {
    return "projects";
  }
  return "chat";
}

