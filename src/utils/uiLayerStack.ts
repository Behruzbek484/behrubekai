export const UI_LAYER_PRIORITY = {
  WORKSPACE: 20,
  DROPDOWN: 35,
  MOBILE_SIDEBAR: 40,
  MODAL: 50,
} as const;

export interface UiLayerEntry {
  id: string;
  priority: number;
  onEscape: () => void;
}

interface InternalLayerEntry extends UiLayerEntry {
  seq: number;
}

export interface UiLayerManager {
  register: (entry: UiLayerEntry) => () => void;
  handleEscape: () => boolean;
  getTopLayerId: () => string | null;
  getLayerCount: () => number;
  notifyExclusiveMenuOpen: (menuId: string) => void;
  subscribeExclusiveMenu: (listener: (openedMenuId: string) => void) => () => void;
}

export function createUiLayerManager(): UiLayerManager {
  let entries: InternalLayerEntry[] = [];
  let seqCounter = 0;
  const menuListeners = new Set<(openedMenuId: string) => void>();

  const register = (entry: UiLayerEntry): (() => void) => {
    const seq = ++seqCounter;
    entries = [...entries.filter((item) => item.id !== entry.id), { ...entry, seq }];
    return () => {
      entries = entries.filter((item) => !(item.id === entry.id && item.seq === seq));
    };
  };

  const getTopLayer = (): InternalLayerEntry | null => {
    if (entries.length === 0) return null;
    let top = entries[0];
    for (let i = 1; i < entries.length; i += 1) {
      const candidate = entries[i];
      if (
        candidate.priority > top.priority ||
        (candidate.priority === top.priority && candidate.seq > top.seq)
      ) {
        top = candidate;
      }
    }
    return top;
  };

  const handleEscape = (): boolean => {
    const top = getTopLayer();
    if (!top) return false;
    top.onEscape();
    return true;
  };

  const getTopLayerId = (): string | null => getTopLayer()?.id ?? null;
  const getLayerCount = (): number => entries.length;

  const notifyExclusiveMenuOpen = (menuId: string): void => {
    for (const listener of Array.from(menuListeners)) {
      listener(menuId);
    }
  };

  const subscribeExclusiveMenu = (
    listener: (openedMenuId: string) => void,
  ): (() => void) => {
    menuListeners.add(listener);
    return () => {
      menuListeners.delete(listener);
    };
  };

  return {
    register,
    handleEscape,
    getTopLayerId,
    getLayerCount,
    notifyExclusiveMenuOpen,
    subscribeExclusiveMenu,
  };
}

export const uiLayerManager = createUiLayerManager();

let globalEscapeBound = false;

export function ensureGlobalEscapeListener(): void {
  if (globalEscapeBound || typeof window === "undefined") return;
  globalEscapeBound = true;
  window.addEventListener("keydown", (event: KeyboardEvent) => {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    if (uiLayerManager.handleEscape()) {
      event.preventDefault();
      event.stopPropagation();
    }
  });
}

export function computeFocusWrapIndex(
  currentIndex: number,
  totalItems: number,
  shiftKey: boolean,
): number | null {
  if (totalItems <= 0) return null;
  if (currentIndex < 0 || currentIndex >= totalItems) {
    return shiftKey ? totalItems - 1 : 0;
  }
  if (shiftKey && currentIndex === 0) {
    return totalItems - 1;
  }
  if (!shiftKey && currentIndex === totalItems - 1) {
    return 0;
  }
  return null;
}

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(",");

export function getFocusableElements(container: HTMLElement): HTMLElement[] {
  const nodes = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR));
  return nodes.filter((el) => {
    if (el.getAttribute("aria-hidden") === "true") return false;
    return el.offsetParent !== null || el === document.activeElement;
  });
}

export function trapContainerTabFocus(
  container: HTMLElement,
  event: KeyboardEvent,
): void {
  if (event.key !== "Tab") return;
  const focusables = getFocusableElements(container);
  if (focusables.length === 0) {
    event.preventDefault();
    container.focus();
    return;
  }
  const active = document.activeElement as HTMLElement | null;
  const currentIdx = active ? focusables.indexOf(active) : -1;
  const targetIdx = computeFocusWrapIndex(currentIdx, focusables.length, event.shiftKey);
  if (targetIdx !== null) {
    event.preventDefault();
    focusables[targetIdx]?.focus();
  }
}

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
