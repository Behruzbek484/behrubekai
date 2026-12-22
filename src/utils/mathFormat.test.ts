import assert from "node:assert/strict";
import test from "node:test";
import { formatCleanMath, tryParseMarkdownTable } from "./mathFormat";

test("formatCleanMath converts display and inline LaTeX cleanly", () => {
  assert.equal(formatCleanMath("$$\\frac{a+b}{2}$$"), "(a+b)/2");
  assert.equal(formatCleanMath("Natija: $x^2 + y^{10} \\approx 42$"), "Natija: x² + y¹⁰ ≈ 42");
  assert.equal(formatCleanMath("\\(a \\times b \\leq c\\)"), "a × b ≤ c");
  assert.equal(formatCleanMath("\\[\\sqrt{16} = 4\\]"), "√(16) = 4");
});

test("formatCleanMath preserves currency amounts", () => {
  assert.equal(formatCleanMath("Narxi $50 dan $100 gacha"), "Narxi $50 dan $100 gacha");
});

test("tryParseMarkdownTable parses header, separator, and body rows", () => {
  const lines = [
    "| Fayl | Holat |",
    "| --- | --- |",
    "| app.js | Tayyor |",
    "| style.css | Yangi |",
    "Tashqari matn",
  ];
  const parsed = tryParseMarkdownTable(lines, 0);
  assert.ok(parsed);
  assert.deepEqual(parsed.headers, ["Fayl", "Holat"]);
  assert.deepEqual(parsed.rows, [
    ["app.js", "Tayyor"],
    ["style.css", "Yangi"],
  ]);
  assert.equal(parsed.nextIndex, 4);
});

test("formatCleanMath leaves inline backtick code spans untouched", () => {
  const input = "Terminalda `$PATH + $HOME` va `$x^2$` yozing, lekin matematika $x^2 + 1$ o'zgarsin.";
  assert.equal(
    formatCleanMath(input),
    "Terminalda `$PATH + $HOME` va `$x^2$` yozing, lekin matematika x² + 1 o'zgarsin.",
  );
});

test("tryParseMarkdownTable preserves escaped pipes inside cells", () => {
  const lines = [
    "| Operator | Misol |",
    "| --- | --- |",
    "| OR | `a \\| b` |",
  ];
  const parsed = tryParseMarkdownTable(lines, 0);
  assert.ok(parsed);
  assert.deepEqual(parsed.rows, [["OR", "`a | b`"]]);
});
