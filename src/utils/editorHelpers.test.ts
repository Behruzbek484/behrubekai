import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHtml5Starter,
  expandEditorTabShortcut,
  formatWorkspaceCode,
  handleEditorAutoCloseKey,
  handleEditorEnterKey,
} from './editorHelpers.ts';

test('buildHtml5Starter creates clean HTML5 document with style.css and app.js linked', () => {
  const html = buildHtml5Starter('Valyuta Konvertori');
  assert.ok(html.startsWith('<!DOCTYPE html>'));
  assert.ok(html.includes('<title>Valyuta Konvertori</title>'));
  assert.ok(html.includes('<link rel="stylesheet" href="style.css" />'));
  assert.ok(html.includes('<script src="app.js" defer></script>'));
});

test('expandEditorTabShortcut expands ! to full HTML5 boilerplate and positions cursor inside <main>', () => {
  const res = expandEditorTabShortcut('!', 1, 1, 'index.html', 'Test Loyiha');
  assert.ok(res.value.includes('<!DOCTYPE html>'));
  assert.ok(res.value.includes('<title>Test Loyiha</title>'));
  assert.equal(res.selectionStart, res.selectionEnd);
  assert.equal(res.value.slice(res.selectionStart - 4, res.selectionStart), '    ');
});

test('expandEditorTabShortcut supports Emmet selectors, multipliers, siblings, text, attrs, and JS/CSS shortcuts', () => {
  const htmlRes = expandEditorTabShortcut('  section#hero.card', 19, 19, 'index.html');
  assert.equal(htmlRes.value, '  <section id="hero" class="card"></section>');
  assert.equal(htmlRes.value.slice(0, htmlRes.selectionStart), '  <section id="hero" class="card">');

  const multRes = expandEditorTabShortcut('  ul>li.row*3', 13, 13, 'index.html');
  assert.equal(
    multRes.value,
    '  <ul>\n    <li class="row"></li>\n    <li class="row"></li>\n    <li class="row"></li>\n  </ul>',
  );

  const flatMult = expandEditorTabShortcut('div.item*2', 10, 10, 'index.html');
  assert.equal(flatMult.value, '<div class="item"></div>\n<div class="item"></div>');

  const sibExpr = 'div.card>h2{Salom}+button.btn{Saqlash}';
  const sibRes = expandEditorTabShortcut(sibExpr, sibExpr.length, sibExpr.length, 'index.html');
  assert.equal(
    sibRes.value,
    '<div class="card">\n  <h2>Salom</h2>\n  <button class="btn">Saqlash</button>\n</div>',
  );

  const attrExpr = 'input[type=email]';
  const attrRes = expandEditorTabShortcut(attrExpr, attrExpr.length, attrExpr.length, 'index.html');
  assert.equal(attrRes.value, '<input type="email" />');

  const jsRes = expandEditorTabShortcut('clg', 3, 3, 'app.js');
  assert.equal(jsRes.value, 'console.log();');
  assert.equal(jsRes.selectionStart, 'console.log('.length);

  const fetchRes = expandEditorTabShortcut('fetchj', 6, 6, 'app.js');
  assert.ok(fetchRes.value.includes('await fetch('));

  const cssRes = expandEditorTabShortcut('card', 4, 4, 'style.css');
  assert.ok(cssRes.value.includes('border-radius: 14px;'));
});

test('handleEditorAutoCloseKey closes opening HTML tags on > and ignores void tags', () => {
  const divRes = handleEditorAutoCloseKey('<div class="box"', 16, 16, '>', 'index.html');
  assert.ok(divRes);
  assert.equal(divRes?.value, '<div class="box"></div>');
  assert.equal(divRes?.selectionStart, '<div class="box">'.length);

  const imgRes = handleEditorAutoCloseKey('<img src="a.png"', 16, 16, '>', 'index.html');
  assert.equal(imgRes, null);

  const emmetBrace = handleEditorAutoCloseKey('div.card>h2', 11, 11, '{', 'index.html');
  assert.equal(emmetBrace, null);
});

test('handleEditorEnterKey indents cleanly between HTML tags and braces', () => {
  const htmlEnter = handleEditorEnterKey('  <div></div>', 7, 7);
  assert.equal(htmlEnter.value, '  <div>\n    \n  </div>');
  assert.equal(htmlEnter.selectionStart, '  <div>\n    '.length);

  const jsEnter = handleEditorEnterKey('function f() {}', 14, 14);
  assert.equal(jsEnter.value, 'function f() {\n  \n}');
  assert.equal(jsEnter.selectionStart, 'function f() {\n  '.length);
});

test('formatWorkspaceCode formats JSON, JS, CSS, and HTML cleanly with 2-space indent', () => {
  const fmtJson = formatWorkspaceCode('{"a":1,"b":[2,3]}', 'data.json');
  assert.equal(fmtJson, '{\n  "a": 1,\n  "b": [\n    2,\n    3\n  ]\n}\n');

  const fmtJs = formatWorkspaceCode('function test() {\nconsole.log(1);\n}', 'app.js');
  assert.equal(fmtJs, 'function test() {\n  console.log(1);\n}');

  const fmtHtml = formatWorkspaceCode('<div>\n<p>Salom</p>\n</div>', 'index.html');
  assert.equal(fmtHtml, '<div>\n  <p>Salom</p>\n</div>');
});

test('expandEditorTabShortcut supports 3-level Emmet nesting, attr escaping, and .tsx/.scss shortcuts', () => {
  const deep = expandEditorTabShortcut('div.wrap>ul>li.item*2', 21, 21, 'index.html');
  assert.equal(
    deep.value,
    '<div class="wrap">\n  <ul>\n    <li class="item"></li>\n    <li class="item"></li>\n  </ul>\n</div>',
  );

  const attrEsc = expandEditorTabShortcut('a[title=a&b]', 12, 12, 'index.htm');
  assert.equal(attrEsc.value, '<a title="a&amp;b"></a>');

  const tsxRes = expandEditorTabShortcut('clg', 3, 3, 'App.tsx');
  assert.equal(tsxRes.value, 'console.log();');

  const scssRes = expandEditorTabShortcut('flexc', 5, 5, 'styles.scss');
  assert.ok(scssRes.value.includes('display: flex;'));
});

test('formatWorkspaceCode handles .jsx/.scss and ignores braces inside /* ... */ block comments', () => {
  const input = 'function demo() {\n/* {\n  still comment }\n*/\nconst x = 1;\n}';
  const formatted = formatWorkspaceCode(input, 'Card.jsx');
  assert.equal(
    formatted,
    'function demo() {\n  /* {\n  still comment }\n  */\n  const x = 1;\n}',
  );
});
