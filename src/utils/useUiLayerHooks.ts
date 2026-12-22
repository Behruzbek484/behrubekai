import { useEffect, useRef, useState } from "react";
import {
  ensureGlobalEscapeListener,
  getFocusableElements,
  prefersReducedMotion,
  trapContainerTabFocus,
  uiLayerManager,
} from "./uiLayerStack";

export type PresencePhase = "entering" | "entered" | "exiting";

export function useAnimatedPresence(
  isOpen: boolean,
  durationMs = 170,
): { shouldRender: boolean; phase: PresencePhase } {
  const [shouldRender, setShouldRender] = useState(isOpen);
  const [phase, setPhase] = useState<PresencePhase>(isOpen ? "entered" : "entering");
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);

  const shouldRenderRef = useRef(isOpen);
  shouldRenderRef.current = shouldRender;

  useEffect(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    const effectiveDuration = prefersReducedMotion() ? 0 : durationMs;

    if (isOpen) {
      setShouldRender((prev) => (prev ? prev : true));
      if (effectiveDuration <= 0) {
        setPhase((prev) => (prev === "entered" ? prev : "entered"));
        return;
      }
      setPhase((prev) => (prev === "entering" ? prev : "entering"));
      rafRef.current = window.requestAnimationFrame(() => {
        rafRef.current = window.requestAnimationFrame(() => {
          setPhase((prev) => (prev === "entered" ? prev : "entered"));
        });
      });
    } else if (shouldRenderRef.current) {
      if (effectiveDuration <= 0) {
        setShouldRender(false);
        return;
      }
      setPhase((prev) => (prev === "exiting" ? prev : "exiting"));
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        setShouldRender(false);
      }, effectiveDuration);
    }
  }, [isOpen, durationMs]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  return { shouldRender, phase };
}

export function useEscapeLayer(
  id: string,
  active: boolean,
  priority: number,
  onEscape: () => void,
): void {
  const onEscapeRef = useRef(onEscape);
  onEscapeRef.current = onEscape;

  useEffect(() => {
    if (!active) return;
    ensureGlobalEscapeListener();
    return uiLayerManager.register({
      id,
      priority,
      onEscape: () => onEscapeRef.current(),
    });
  }, [id, active, priority]);
}

export function useExclusiveMenu(
  menuId: string,
  isOpen: boolean,
  onClose: () => void,
): void {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (isOpen) {
      uiLayerManager.notifyExclusiveMenuOpen(menuId);
    }
  }, [menuId, isOpen]);

  useEffect(() => {
    return uiLayerManager.subscribeExclusiveMenu((openedId) => {
      if (openedId !== menuId) {
        onCloseRef.current();
      }
    });
  }, [menuId]);
}

export function useModalFocusTrap(
  isOpen: boolean,
  containerRef: React.RefObject<HTMLElement | null>,
  preferredInitialRef?: React.RefObject<HTMLElement | null>,
): void {
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    if (isOpen && !wasOpenRef.current) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      wasOpenRef.current = true;
      uiLayerManager.notifyExclusiveMenuOpen("modal");

      const focusTimer = window.setTimeout(() => {
        const container = containerRef.current;
        if (!container) return;
        const preferred = preferredInitialRef?.current;
        if (preferred && !preferred.hasAttribute("disabled")) {
          preferred.focus();
          return;
        }
        if (container.contains(document.activeElement)) return;
        const focusables = getFocusableElements(container);
        if (focusables.length > 0) {
          focusables[0].focus();
        } else {
          container.focus();
        }
      }, 20);

      return () => window.clearTimeout(focusTimer);
    }

    if (!isOpen && wasOpenRef.current) {
      wasOpenRef.current = false;
      const prev = previousFocusRef.current;
      previousFocusRef.current = null;
      if (prev && prev.isConnected) {
        window.requestAnimationFrame(() => {
          if (prev.isConnected) prev.focus();
        });
      }
    }
  }, [isOpen, containerRef, preferredInitialRef]);

  useEffect(() => {
    if (!isOpen) return;
    const handleTab = (event: KeyboardEvent) => {
      const container = containerRef.current;
      if (!container) return;
      trapContainerTabFocus(container, event);
    };
    window.addEventListener("keydown", handleTab);
    return () => window.removeEventListener("keydown", handleTab);
  }, [isOpen, containerRef]);
}
