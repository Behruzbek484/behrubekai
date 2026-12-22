import type { PreviewDomReport, PreviewIssueItem } from "../types/studio";

export const PREVIEW_RUNTIME_BRIDGE_SCRIPT = `<script data-studio-runtime-bridge="1">
(function(){
  if (window.__STUDIO_RUNTIME_BRIDGE__) return;
  window.__STUDIO_RUNTIME_BRIDGE__ = true;
  function sendErr(kind, message, line, col) {
    try {
      window.parent.postMessage({
        type: "preview_runtime_error",
        kind: kind,
        message: String(message || "Noma'lum xato").slice(0, 600),
        line: typeof line === "number" ? line : undefined,
        col: typeof col === "number" ? col : undefined,
        source: "Preview"
      }, "*");
    } catch (_) {}
  }
  window.onerror = function(msg, src, line, col) {
    sendErr("error", msg + (src ? " (" + src + ")" : ""), line, col);
    return false;
  };
  window.addEventListener("unhandledrejection", function(ev) {
    var reason = ev && ev.reason ? (ev.reason.message || String(ev.reason)) : "Unhandled Promise rejection";
    sendErr("unhandledrejection", reason);
  });
  var origError = console.error;
  console.error = function() {
    try {
      var parts = Array.prototype.slice.call(arguments).map(function(arg) {
        if (arg instanceof Error) return arg.message || String(arg);
        if (typeof arg === "object" && arg !== null) {
          try { return JSON.stringify(arg); } catch (_) { return String(arg); }
        }
        return String(arg);
      });
      sendErr("console.error", parts.join(" "));
    } catch (_) {}
    if (origError) return origError.apply(console, arguments);
  };
})();
</script>`;

export const PREVIEW_DOM_INSPECTOR_SCRIPT = `<script data-studio-dom-inspector="1">
(function(){
  if (window.__STUDIO_DOM_INSPECTOR__) return;
  window.__STUDIO_DOM_INSPECTOR__ = true;

  function shortSel(el) {
    if (!el || !el.tagName) return "element";
    var tag = el.tagName.toLowerCase();
    if (el.id) return tag + "#" + String(el.id).slice(0, 32);
    var cls = typeof el.className === "string"
      ? el.className.trim().split(/\\s+/).filter(Boolean).slice(0, 2).join(".")
      : "";
    return cls ? (tag + "." + cls.slice(0, 36)) : tag;
  }

  function isVisible(el, rect) {
    if (!el || !rect) return false;
    if (rect.width <= 0 && rect.height <= 0) return false;
    try {
      var st = window.getComputedStyle(el);
      if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity || "1") === 0) {
        return false;
      }
    } catch (_) {}
    return true;
  }

  function runDomAudit() {
    try {
      var docEl = document.documentElement;
      var body = document.body;
      var vw = window.innerWidth || (docEl ? docEl.clientWidth : 0) || 0;
      var vh = window.innerHeight || (docEl ? docEl.clientHeight : 0) || 0;
      var sw = Math.max(docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
      var sh = Math.max(docEl ? docEl.scrollHeight : 0, body ? body.scrollHeight : 0);
      var bodyText = body ? String(body.innerText || "").replace(/\\s+/g, " ").trim() : "";
      var issues = [];

      var visualMediaCount = 0;
      var brokenImages = 0;
      var imgs = document.querySelectorAll("img");
      for (var i = 0; i < imgs.length; i++) {
        var img = imgs[i];
        var imgRect = img.getBoundingClientRect();
        var srcAttr = (img.getAttribute("src") || "").trim();
        if (srcAttr && img.complete && img.naturalWidth === 0) {
          brokenImages += 1;
          if (issues.length < 12) {
            issues.push({
              kind: "broken_image",
              severity: "error",
              selector: shortSel(img),
              message: "Rasm yuklanmadi (" + shortSel(img) + ", src=" + srcAttr.slice(0, 60) + ")"
            });
          }
        } else if (imgRect.width > 0 && imgRect.height > 0) {
          visualMediaCount += 1;
        }
      }

      var mediaEls = document.querySelectorAll("canvas, svg, video, iframe");
      for (var m = 0; m < mediaEls.length; m++) {
        var mr = mediaEls[m].getBoundingClientRect();
        if (mr.width > 4 && mr.height > 4) {
          visualMediaCount += 1;
        }
      }

      var allBodyEls = body ? body.querySelectorAll("div, main, section, header, article, form, table, ul, p, h1, h2, h3, button, input, canvas, svg") : [];
      var visibleCount = 0;
      for (var k = 0; k < allBodyEls.length && k < 160; k++) {
        var r = allBodyEls[k].getBoundingClientRect();
        if (r.width > 0 && r.height > 0) visibleCount += 1;
      }

      // 1) Blank / white screen detection
      if (bodyText.length === 0 && visualMediaCount === 0) {
        issues.push({
          kind: "blank_screen",
          severity: "error",
          selector: "body",
          message: "Preview oynasi bo'sh (ekranda ko'rinadigan matn yoki grafik element topilmadi)"
        });
      }

      // 2) Horizontal overflow detection
      if (vw > 0 && sw > vw + 4) {
        var offender = "";
        var maxRight = vw;
        var checkEls = body ? body.querySelectorAll("*") : [];
        for (var o = 0; o < checkEls.length && o < 180; o++) {
          var el = checkEls[o];
          if (el.tagName === "SCRIPT" || el.tagName === "STYLE") continue;
          var er = el.getBoundingClientRect();
          if (er.width > 0 && er.right > maxRight + 4) {
            maxRight = er.right;
            offender = shortSel(el);
          }
        }
        var diffPx = Math.round(sw - vw);
        issues.push({
          kind: "overflow",
          severity: diffPx >= 24 ? "error" : "warning",
          selector: offender || "body",
          message: "Gorizontal toshish (overflow): sahifa kengligi " + sw + "px > oyna " + vw + "px (+" + diffPx + "px" + (offender ? ", element: " + offender : "") + ")"
        });
      }

      // 3) Zero-size primary container or canvas
      var primaryRoots = document.querySelectorAll("#app, #root, main, canvas");
      for (var p = 0; p < primaryRoots.length && p < 6; p++) {
        var pr = primaryRoots[p];
        var prect = pr.getBoundingClientRect();
        try {
          var pst = window.getComputedStyle(pr);
          if (pst.display !== "none" && pst.visibility !== "hidden" && (prect.height === 0 || prect.width === 0)) {
            if (pr.tagName === "CANVAS" || pr.children.length > 0 || bodyText.length === 0) {
              issues.push({
                kind: "zero_size",
                severity: pr.tagName === "CANVAS" ? "error" : "warning",
                selector: shortSel(pr),
                message: shortSel(pr) + " konteyneri 0 o'lchamga ega (" + Math.round(prect.width) + "x" + Math.round(prect.height) + "px)"
              });
            }
          }
        } catch (_) {}
      }

      // 4) Interactive controls clipped off-screen or overlapping each other
      var interactives = document.querySelectorAll("button, a[href], input:not([type='hidden']), select, textarea");
      var visibleControls = [];
      var offscreenReported = 0;
      for (var c = 0; c < interactives.length && visibleControls.length < 30; c++) {
        var ctl = interactives[c];
        var cr = ctl.getBoundingClientRect();
        if (!isVisible(ctl, cr)) continue;
        visibleControls.push({ el: ctl, rect: cr });
        if (vw > 0 && (cr.right > vw + 6 || cr.left < -6) && offscreenReported < 2) {
          offscreenReported += 1;
          issues.push({
            kind: "offscreen",
            severity: "warning",
            selector: shortSel(ctl),
            message: "Interaktiv element ekrandan chiqib ketgan: " + shortSel(ctl)
          });
        }
      }

      var overlapReported = 0;
      for (var a = 0; a < visibleControls.length && overlapReported < 2; a++) {
        for (var b = a + 1; b < visibleControls.length && overlapReported < 2; b++) {
          var elA = visibleControls[a].el;
          var elB = visibleControls[b].el;
          if (elA.contains(elB) || elB.contains(elA)) continue;
          var rA = visibleControls[a].rect;
          var rB = visibleControls[b].rect;
          var ix = Math.max(0, Math.min(rA.right, rB.right) - Math.max(rA.left, rB.left));
          var iy = Math.max(0, Math.min(rA.bottom, rB.bottom) - Math.max(rA.top, rB.top));
          var inter = ix * iy;
          if (inter <= 0) continue;
          var minArea = Math.min(rA.width * rA.height, rB.width * rB.height);
          if (minArea > 0 && inter / minArea >= 0.4) {
            overlapReported += 1;
            issues.push({
              kind: "overlap",
              severity: "warning",
              selector: shortSel(elA) + " / " + shortSel(elB),
              message: "Elementlar bir-birining ustiga chiqib qolgan: " + shortSel(elA) + " va " + shortSel(elB)
            });
          }
        }
      }

      window.parent.postMessage({
        type: "preview_dom_report",
        report: {
          ok: issues.length === 0,
          viewportWidth: Math.round(vw),
          viewportHeight: Math.round(vh),
          scrollWidth: Math.round(sw),
          scrollHeight: Math.round(sh),
          textLength: bodyText.length,
          visibleElementCount: visibleCount,
          brokenImages: brokenImages,
          issues: issues.slice(0, 10),
          checkedAt: Date.now()
        }
      }, "*");
    } catch (_) {}
  }

  var auditTimer = null;
  function scheduleAudit(delayMs) {
    if (auditTimer !== null) clearTimeout(auditTimer);
    auditTimer = setTimeout(function() {
      auditTimer = null;
      runDomAudit();
    }, typeof delayMs === "number" ? delayMs : 280);
  }

  if (document.readyState === "complete") {
    scheduleAudit(180);
  } else {
    window.addEventListener("load", function() { scheduleAudit(220); });
    document.addEventListener("DOMContentLoaded", function() { scheduleAudit(320); });
  }
  window.addEventListener("resize", function() { scheduleAudit(250); });
  window.addEventListener("message", function(ev) {
    if (ev && ev.data && ev.data.type === "studio_run_dom_check") {
      runDomAudit();
    }
  });
  try {
    if (typeof MutationObserver === "function") {
      var obs = new MutationObserver(function() { scheduleAudit(450); });
      var startObs = function() {
        if (document.body) {
          obs.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["style", "class", "src"] });
        }
      };
      if (document.body) startObs();
      else document.addEventListener("DOMContentLoaded", startObs);
    }
  } catch (_) {}
})();
</script>`;

/**
 * Injects both the lightweight runtime error bridge and the DOM/layout inspector
 * into preview HTML documents without duplicating either script.
 */
export function injectPreviewInspectorBridge(html: string): string {
  if (!html) return html;
  const needsRuntime =
    !html.includes('data-studio-runtime-bridge="1"') &&
    !html.includes("preview_runtime_error");
  const needsDomInspector = !html.includes('data-studio-dom-inspector="1"');

  const scriptsToInject = [
    needsRuntime ? PREVIEW_RUNTIME_BRIDGE_SCRIPT : "",
    needsDomInspector ? PREVIEW_DOM_INSPECTOR_SCRIPT : "",
  ]
    .filter(Boolean)
    .join("\n");

  if (!scriptsToInject) return html;

  if (/<head[^>]*>/i.test(html)) {
    return html.replace(/<head[^>]*>/i, (match) => `${match}\n${scriptsToInject}`);
  }
  if (/<body[^>]*>/i.test(html)) {
    return html.replace(/<body[^>]*>/i, (match) => `${scriptsToInject}\n${match}`);
  }
  return `${scriptsToInject}\n${html}`;
}

const VALID_KINDS = new Set<PreviewIssueItem["kind"]>([
  "runtime",
  "blank_screen",
  "overflow",
  "overlap",
  "broken_image",
  "zero_size",
  "offscreen",
]);

export function normalizePreviewDomReport(raw: unknown): PreviewDomReport | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  const rawIssues = Array.isArray(obj.issues) ? obj.issues : [];
  const issues: PreviewIssueItem[] = [];

  for (const item of rawIssues) {
    if (!item || typeof item !== "object") continue;
    const it = item as Record<string, unknown>;
    const message = typeof it.message === "string" ? it.message.trim().slice(0, 260) : "";
    if (!message) continue;
    const rawKind = typeof it.kind === "string" ? (it.kind as PreviewIssueItem["kind"]) : "overflow";
    const kind: PreviewIssueItem["kind"] = VALID_KINDS.has(rawKind) ? rawKind : "overflow";
    const severity: PreviewIssueItem["severity"] = it.severity === "error" ? "error" : "warning";
    const selector = typeof it.selector === "string" && it.selector.trim() ? it.selector.trim().slice(0, 80) : undefined;
    issues.push({ kind, severity, message, selector });
    if (issues.length >= 10) break;
  }

  return {
    ok: issues.length === 0 && obj.ok !== false,
    viewportWidth: Number.isFinite(Number(obj.viewportWidth)) ? Number(obj.viewportWidth) : 0,
    viewportHeight: Number.isFinite(Number(obj.viewportHeight)) ? Number(obj.viewportHeight) : 0,
    scrollWidth: Number.isFinite(Number(obj.scrollWidth)) ? Number(obj.scrollWidth) : 0,
    scrollHeight: Number.isFinite(Number(obj.scrollHeight)) ? Number(obj.scrollHeight) : 0,
    textLength: Number.isFinite(Number(obj.textLength)) ? Number(obj.textLength) : 0,
    visibleElementCount: Number.isFinite(Number(obj.visibleElementCount)) ? Number(obj.visibleElementCount) : 0,
    brokenImages: Number.isFinite(Number(obj.brokenImages)) ? Number(obj.brokenImages) : 0,
    issues,
    checkedAt: Number.isFinite(Number(obj.checkedAt)) ? Number(obj.checkedAt) : Date.now(),
  };
}

export function mergePreviewIssues(
  domReport: PreviewDomReport | null,
  runtimeErrors: Array<{ text: string; line?: number }>,
): PreviewIssueItem[] {
  const merged: PreviewIssueItem[] = [];
  const seen = new Set<string>();

  for (const rt of runtimeErrors.slice(-6)) {
    const clean = (rt.text || "").replace(/\s+/g, " ").trim().slice(0, 240);
    if (!clean) continue;
    const key = `rt:${clean.toLowerCase()}:${rt.line ?? ""}`;
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push({
      kind: "runtime",
      severity: "error",
      message: rt.line ? `${clean} (qator ${rt.line})` : clean,
      line: rt.line,
    });
  }

  if (domReport?.issues) {
    for (const issue of domReport.issues) {
      const key = `${issue.kind}:${issue.message.toLowerCase()}`;
      if (seen.has(key)) continue;
      seen.add(key);
      merged.push(issue);
    }
  }

  return merged.slice(0, 12);
}

/**
 * Formats Preview runtime + DOM/layout findings into a compact diagnostic block
 * suitable for 4B LLM auto-fixing without wasting context tokens.
 */
export function formatPreviewReportForLlm(
  issues: PreviewIssueItem[],
  domReport: PreviewDomReport | null,
  maxChars = 650,
): string {
  if (!issues.length) return "";
  const lines: string[] = [];
  if (domReport && domReport.viewportWidth > 0) {
    lines.push(
      `Viewport: ${domReport.viewportWidth}x${domReport.viewportHeight}px | Scroll: ${domReport.scrollWidth}x${domReport.scrollHeight}px | Ko'rinadigan elementlar: ${domReport.visibleElementCount}`,
    );
  }
  for (const issue of issues.slice(0, 6)) {
    const tag = issue.severity === "error" ? "XATO" : "OGOHLANTIRISH";
    const sel = issue.selector ? ` [${issue.selector}]` : "";
    lines.push(`- (${tag}/${issue.kind})${sel}: ${issue.message}`);
  }
  const joined = lines.join("\n").trim();
  if (joined.length <= maxChars) return joined;
  return joined.slice(0, Math.max(80, maxChars - 3)).trimEnd() + "...";
}
