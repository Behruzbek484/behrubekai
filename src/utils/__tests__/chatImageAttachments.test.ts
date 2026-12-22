import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_IMAGE_ONLY_PROMPT,
  MAX_CHAT_IMAGES,
  MAX_CHAT_IMAGE_BYTES,
  buildChatImageRequestPayload,
  isSupportedChatImageFile,
  resolveMessageTextWithImages,
  validateChatImageFiles,
} from "../chatImageAttachments";

test("isSupportedChatImageFile accepts raster formats and blocks SVG/scripts", () => {
  assert.equal(isSupportedChatImageFile({ name: "photo.png", type: "image/png" }), true);
  assert.equal(isSupportedChatImageFile({ name: "shot.jpg", type: "image/jpeg" }), true);
  assert.equal(isSupportedChatImageFile({ name: "pic.webp", type: "image/webp" }), true);
  assert.equal(isSupportedChatImageFile({ name: "anim.gif", type: "" }), true);
  assert.equal(isSupportedChatImageFile({ name: "vector.svg", type: "image/svg+xml" }), false);
  assert.equal(isSupportedChatImageFile({ name: "script.js", type: "application/javascript" }), false);
});

test("validateChatImageFiles enforces 3-image cap, 6MB size limit, and format filter", () => {
  const files = [
    { name: "a.png", type: "image/png", size: 1024 },
    { name: "bad.svg", type: "image/svg+xml", size: 512 },
    { name: "huge.jpg", type: "image/jpeg", size: MAX_CHAT_IMAGE_BYTES + 10 },
    { name: "b.webp", type: "image/webp", size: 2048 },
    { name: "c.jpg", type: "image/jpeg", size: 2048 },
    { name: "d.png", type: "image/png", size: 2048 },
  ];
  const res = validateChatImageFiles(files, 0);
  assert.equal(res.accepted.length, MAX_CHAT_IMAGES);
  assert.deepEqual(
    res.accepted.map((f) => f.name),
    ["a.png", "b.webp", "c.jpg"],
  );
  assert.equal(res.errors.length, 3);

  const partial = validateChatImageFiles(
    [{ name: "e.png", type: "image/png", size: 500 }],
    MAX_CHAT_IMAGES,
  );
  assert.equal(partial.accepted.length, 0);
  assert.equal(partial.errors.length, 1);
});

test("buildChatImageRequestPayload and resolveMessageTextWithImages match backend OCR schema", () => {
  const payload = buildChatImageRequestPayload([
    {
      id: "1",
      filename: "screen.png",
      dataUrl: "data:image/png;base64,iVBORw0KGgo=",
      sizeBytes: 120,
      mimeType: "image/png",
    },
  ]);
  assert.deepEqual(payload, [
    {
      image_base64: "data:image/png;base64,iVBORw0KGgo=",
      filename: "screen.png",
      mode: "auto",
    },
  ]);

  assert.equal(resolveMessageTextWithImages("  Bu xatoni tushuntir ", 1), "Bu xatoni tushuntir");
  assert.equal(resolveMessageTextWithImages("   ", 1), DEFAULT_IMAGE_ONLY_PROMPT);
  assert.equal(resolveMessageTextWithImages("   ", 0), "");
});
