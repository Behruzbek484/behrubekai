import type { ChatAttachedImage } from "../types/studio";

export const MAX_CHAT_IMAGES = 3;
export const MAX_CHAT_IMAGE_BYTES = 6 * 1024 * 1024; // 6 MB (backend image_ocr.py bilan mos)
export const CHAT_IMAGE_ACCEPT =
  "image/png,image/jpeg,image/webp,image/gif,image/bmp";
export const DEFAULT_IMAGE_ONLY_PROMPT =
  "Rasmdagi matn va ma'lumotlarni o'qib tushuntir";

const ALLOWED_IMAGE_MIMES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/webp",
  "image/gif",
  "image/bmp",
]);

const ALLOWED_IMAGE_EXTS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".bmp",
]);

export interface FileLikeMeta {
  name?: string;
  type?: string;
  size: number;
}

export function getLowerExtension(filename: string): string {
  const clean = (filename || "").trim().toLowerCase();
  const dotIdx = clean.lastIndexOf(".");
  if (dotIdx <= 0 || dotIdx === clean.length - 1) return "";
  return clean.slice(dotIdx);
}

export function isSupportedChatImageFile(file: Pick<FileLikeMeta, "name" | "type">): boolean {
  const mime = (file.type || "").trim().toLowerCase();
  const ext = getLowerExtension(file.name || "");
  if (mime === "image/svg+xml" || ext === ".svg") {
    return false;
  }
  if (mime && ALLOWED_IMAGE_MIMES.has(mime)) {
    return true;
  }
  if (!mime && ext && ALLOWED_IMAGE_EXTS.has(ext)) {
    return true;
  }
  return Boolean(ext && ALLOWED_IMAGE_EXTS.has(ext) && mime.startsWith("image/"));
}

export function validateChatImageFiles<T extends FileLikeMeta>(
  incoming: readonly T[],
  existingCount: number,
  maxImages: number = MAX_CHAT_IMAGES,
  maxBytes: number = MAX_CHAT_IMAGE_BYTES,
): { accepted: T[]; errors: string[] } {
  const accepted: T[] = [];
  const errors: string[] = [];
  const safeExisting = Math.max(0, existingCount);
  let remaining = Math.max(0, maxImages - safeExisting);

  for (const file of incoming) {
    const label = (file.name || "rasm").trim() || "rasm";
    if (!isSupportedChatImageFile(file)) {
      errors.push(
        `«${label}» qo'llab-quvvatlanmaydi (faqat PNG, JPG, WEBP, GIF, BMP).`,
      );
      continue;
    }
    if (file.size <= 0) {
      errors.push(`«${label}» fayli bo'sh.`);
      continue;
    }
    if (file.size > maxBytes) {
      const limitMb = Math.round(maxBytes / (1024 * 1024));
      errors.push(`«${label}» hajmi ${limitMb} MB dan katta.`);
      continue;
    }
    if (remaining <= 0) {
      errors.push(`Bir xabarda ko'pi bilan ${maxImages} ta rasm yuborish mumkin.`);
      break;
    }
    accepted.push(file);
    remaining -= 1;
  }

  return { accepted, errors };
}

export function buildChatImageRequestPayload(
  images: readonly ChatAttachedImage[],
): Array<{ image_base64: string; filename: string; mode: "auto" }> {
  return images
    .filter((img) => Boolean(img.dataUrl && img.dataUrl.trim()))
    .slice(0, MAX_CHAT_IMAGES)
    .map((img, idx) => ({
      image_base64: img.dataUrl,
      filename: img.filename || `rasm_${idx + 1}.png`,
      mode: "auto" as const,
    }));
}

export function resolveMessageTextWithImages(
  rawText: string,
  imageCount: number,
): string {
  const trimmed = (rawText || "").trim();
  if (trimmed) return trimmed;
  if (imageCount > 0) return DEFAULT_IMAGE_ONLY_PROMPT;
  return "";
}
