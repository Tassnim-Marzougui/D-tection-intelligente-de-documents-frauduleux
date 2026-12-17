/**
 * DocGuard AI - PDF & Image Preprocessing Helper
 * Converts PDF documents (page 1) to high-resolution canvas/image blobs
 * so the existing FastAPI model can inspect documents regardless of source format.
 */

import * as pdfjsLib from "pdfjs-dist";

// Use cloudflare CDN or local worker for pdf.js worker
if (typeof window !== "undefined" && !pdfjsLib.GlobalWorkerOptions.workerSrc) {
  pdfjsLib.GlobalWorkerOptions.workerSrc = `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/${pdfjsLib.version}/pdf.worker.min.mjs`;
}

/**
 * Validates whether the given file is an allowed document or image
 */
export function validateFile(file) {
  if (!file) return { valid: false, error: "No file provided" };

  const validTypes = [
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/pdf",
  ];

  const ext = file.name ? file.name.split(".").pop().toLowerCase() : "";
  const isPdf = file.type === "application/pdf" || ext === "pdf";
  const isImage = validTypes.includes(file.type) || ["png", "jpg", "jpeg", "webp"].includes(ext);

  if (!isPdf && !isImage) {
    return {
      valid: false,
      error: `Unsupported file type (${file.type || ext}). Please upload PNG, JPG, or PDF.`,
    };
  }

  const maxMB = 20;
  if (file.size > maxMB * 1024 * 1024) {
    return {
      valid: false,
      error: `File size exceeds ${maxMB}MB limit (${(file.size / (1024 * 1024)).toFixed(1)}MB).`,
    };
  }

  return { valid: true, isPdf };
}

/**
 * Prepares file for preview & model processing
 * If PDF: extracts page 1 and renders to PNG blob
 * If image: creates object URL and returns original file
 */
export async function prepareFileForAnalysis(file) {
  const check = validateFile(file);
  if (!check.valid) throw new Error(check.error);

  if (check.isPdf) {
    return await renderPdfFirstPage(file);
  }

  // Standard Image
  return new Promise((resolve, reject) => {
    const previewUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({
        processedFile: file,
        previewUrl,
        width: img.naturalWidth,
        height: img.naturalHeight,
        originalName: file.name,
        isPdf: false,
      });
    };
    img.onerror = () => reject(new Error("Failed to decode image document"));
    img.src = previewUrl;
  });
}

/**
 * Render page 1 of PDF to high-res PNG Blob
 */
async function renderPdfFirstPage(file) {
  const arrayBuffer = await file.arrayBuffer();
  const loadingTask = pdfjsLib.getDocument({ data: arrayBuffer });
  const pdf = await loadingTask.promise;
  const page = await pdf.getPage(1);

  // Render at crisp 2x scale for forensic clarity
  const viewport = page.getViewport({ scale: 2.0 });
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  canvas.width = viewport.width;
  canvas.height = viewport.height;

  await page.render({ canvasContext: ctx, viewport }).promise;

  return new Promise((resolve) => {
    canvas.toBlob(
      (blob) => {
        const previewUrl = URL.createObjectURL(blob);
        const processedFile = new File(
          [blob],
          file.name.replace(/\.pdf$/i, ".png"),
          { type: "image/png" }
        );
        resolve({
          processedFile,
          previewUrl,
          width: canvas.width,
          height: canvas.height,
          originalName: file.name,
          isPdf: true,
          totalPages: pdf.numPages,
        });
      },
      "image/png",
      0.95
    );
  });
}
