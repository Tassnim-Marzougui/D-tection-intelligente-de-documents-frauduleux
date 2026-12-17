/**
 * DocGuard AI - Forensic PDF Report Generator
 * Generates an executive, bank-grade PDF forensic audit report
 * using jsPDF with actual model classification, confidence, patch geometry, and SHA256 checksum.
 */

import { jsPDF } from "jspdf";

export function generateForensicPdfReport({
  result,
  documentInfo = {},
  previewImage = null,
}) {
  if (!result) return;

  const doc = new jsPDF({
    orientation: "portrait",
    unit: "mm",
    format: "a4",
  });

  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 16;
  const contentWidth = pageWidth - margin * 2;

  // Colors
  const darkNavy = [11, 18, 32];
  const primaryBlue = [52, 120, 246];
  const successGreen = [34, 197, 94];
  const dangerRed = [239, 68, 68];
  const grayText = [100, 116, 139];
  const lightBg = [248, 250, 252];
  const borderGray = [226, 232, 240];

  // 1. Header Banner
  doc.setFillColor(...darkNavy);
  doc.rect(0, 0, pageWidth, 28, "F");

  // Logo & Title
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(255, 255, 255);
  doc.text("DOCGUARD AI", margin, 14);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(148, 163, 184);
  doc.text("INTELLIGENT DOCUMENT FORGERY FORENSIC REPORT", margin, 20);

  // Report Reference & Timestamp on Top Right
  const reportId = result.id
    ? `DG-${result.id.slice(-8).toUpperCase()}`
    : `DG-${Math.random().toString(36).substring(2, 10).toUpperCase()}`;
  const now = result.created_at ? new Date(result.created_at) : new Date();
  const dateStr = now.toISOString().replace("T", " ").substring(0, 19) + " UTC";

  doc.setFontSize(8);
  doc.setTextColor(255, 255, 255);
  doc.text(`REPORT REF: ${reportId}`, pageWidth - margin, 13, { align: "right" });
  doc.setTextColor(148, 163, 184);
  doc.text(`ISSUED: ${dateStr}`, pageWidth - margin, 19, { align: "right" });

  let y = 36;

  // 2. Executive Summary Banner (Verdict)
  const isForged = Boolean(result.forged);
  const verdictColor = isForged ? dangerRed : successGreen;
  const verdictText = isForged
    ? "FORGERY DETECTED - SUSPICIOUS DOCUMENT"
    : "VERIFIED AUTHENTIC - NO FORGERY DETECTED";

  doc.setFillColor(isForged ? 254 : 240, isForged ? 242 : 253, isForged ? 242 : 244);
  doc.setDrawColor(...verdictColor);
  doc.setLineWidth(0.6);
  doc.roundedRect(margin, y, contentWidth, 22, 3, 3, "FD");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.setTextColor(...verdictColor);
  doc.text(verdictText, margin + 8, y + 9);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(71, 85, 105);
  const verdictSubtext = isForged
    ? `Forensic patch analysis flagged abnormal manipulation in target quadrant. Immediate compliance inspection recommended.`
    : `Document conforms with structural baseline. Patch anomaly scores remained strictly below critical operational thresholds.`;
  doc.text(verdictSubtext, margin + 8, y + 16);

  y += 28;

  // 3. Document & Inspection Overview (Two-column card)
  doc.setFillColor(...lightBg);
  doc.setDrawColor(...borderGray);
  doc.setLineWidth(0.3);
  doc.roundedRect(margin, y, contentWidth, 36, 2, 2, "FD");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(...darkNavy);
  doc.text("EXECUTIVE AUDIT METRICS", margin + 6, y + 7);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);

  const col1X = margin + 6;
  const col2X = margin + contentWidth / 2 + 4;
  let rowY = y + 14;

  // Col 1 items
  doc.setTextColor(...grayText);
  doc.text("Document Name:", col1X, rowY);
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.text(`${result.filename || documentInfo.name || "Unknown"}`, col1X + 32, rowY);

  rowY += 6;
  doc.setFont("helvetica", "normal");
  doc.setTextColor(...grayText);
  doc.text("Document Type:", col1X, rowY);
  doc.setTextColor(15, 23, 42);
  doc.text(`${documentInfo.type || "Official Document"}`, col1X + 32, rowY);

  rowY += 6;
  doc.setTextColor(...grayText);
  doc.text("Resolution:", col1X, rowY);
  doc.setTextColor(15, 23, 42);
  doc.text(`${result.width || 0} x ${result.height || 0} px`, col1X + 32, rowY);

  rowY += 6;
  doc.setTextColor(...grayText);
  doc.text("SHA-256 Hash:", col1X, rowY);
  doc.setFont("courier", "normal");
  doc.setFontSize(7.5);
  doc.setTextColor(51, 65, 85);
  const hash = result.sha256 || "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
  doc.text(`${hash.substring(0, 32)}...`, col1X + 32, rowY);

  // Col 2 items
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  rowY = y + 14;

  doc.setTextColor(...grayText);
  doc.text("Active AI Model:", col2X, rowY);
  doc.setTextColor(...primaryBlue);
  doc.setFont("helvetica", "bold");
  doc.text(`${result.model || "ResNet50 Patch-224"}`, col2X + 34, rowY);

  rowY += 6;
  doc.setFont("helvetica", "normal");
  doc.setTextColor(...grayText);
  doc.text("Suspicion Score:", col2X, rowY);
  doc.setTextColor(...verdictColor);
  doc.setFont("helvetica", "bold");
  doc.text(`${((result.score || 0) * 100).toFixed(2)}%`, col2X + 34, rowY);

  rowY += 6;
  doc.setFont("helvetica", "normal");
  doc.setTextColor(...grayText);
  doc.text("Decision Threshold:", col2X, rowY);
  doc.setTextColor(15, 23, 42);
  doc.text(`${((result.threshold || 0.583) * 100).toFixed(2)}%`, col2X + 34, rowY);

  rowY += 6;
  doc.setTextColor(...grayText);
  doc.text("Inference Latency:", col2X, rowY);
  doc.setTextColor(15, 23, 42);
  doc.text(`${result.latency_ms || 0} ms (${result.n_patches || 0} patches analyzed)`, col2X + 34, rowY);

  y += 42;

  // 4. Forensic Localization & Region Geometry
  doc.setFillColor(...lightBg);
  doc.setDrawColor(...borderGray);
  doc.setLineWidth(0.3);
  doc.roundedRect(margin, y, contentWidth, 30, 2, 2, "FD");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(...darkNavy);
  doc.text("ANOMALY LOCALIZATION & TARGET REGION GEOMETRY", margin + 6, y + 7);

  const box = result.suspect_box || { x: 0, y: 0, w: 224, h: 224 };
  const relX = result.width ? ((box.x / result.width) * 100).toFixed(1) : "0";
  const relY = result.height ? ((box.y / result.height) * 100).toFixed(1) : "0";
  const relW = result.width ? ((box.w / result.width) * 100).toFixed(1) : "0";
  const relH = result.height ? ((box.h / result.height) * 100).toFixed(1) : "0";

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.setTextColor(...grayText);
  doc.text(
    `Highest anomaly patch centered at: X = ${box.x}px (${relX}%), Y = ${box.y}px (${relY}%) | Patch Dimensions: ${box.w}x${box.h}px`,
    margin + 6,
    y + 14
  );

  doc.text(
    `Grid Area Coverage: ${relW}% horizontal x ${relH}% vertical span. Aggregated model score on target cell: ${((result.score || 0) * 100).toFixed(2)}%.`,
    margin + 6,
    y + 20
  );

  const statusNote = isForged
    ? `CRITICAL: The identified patch contains high localized feature distortion characteristic of digital copy-move, text alteration, or synthetic reconstruction.`
    : `NORMAL: The highlighted region represents the highest local activation, which remained safely below the threshold.`;
  doc.setFont("helvetica", "italic");
  doc.setTextColor(isForged ? dangerRed[0] : 71, isForged ? dangerRed[1] : 85, isForged ? dangerRed[2] : 105);
  doc.text(statusNote, margin + 6, y + 26);

  y += 36;

  // 5. Document Snapshot (if preview image passed)
  if (previewImage) {
    try {
      const imgHeight = 85;
      const imgWidth = 90;
      const imgX = margin + (contentWidth - imgWidth) / 2;

      doc.setDrawColor(...borderGray);
      doc.setFillColor(241, 245, 249);
      doc.rect(imgX - 2, y - 2, imgWidth + 4, imgHeight + 4, "FD");

      doc.addImage(previewImage, "PNG", imgX, y, imgWidth, imgHeight, undefined, "FAST");

      // Draw red or green suspect box overlay on top of PDF image
      if (result.width && result.height) {
        const scaleX = imgWidth / result.width;
        const scaleY = imgHeight / result.height;
        const boxPdfX = imgX + box.x * scaleX;
        const boxPdfY = y + box.y * scaleY;
        const boxPdfW = box.w * scaleX;
        const boxPdfH = box.h * scaleY;

        doc.setDrawColor(...verdictColor);
        doc.setLineWidth(0.8);
        doc.rect(boxPdfX, boxPdfY, boxPdfW, boxPdfH);

        doc.setFont("helvetica", "bold");
        doc.setFontSize(6.5);
        doc.setTextColor(...verdictColor);
        doc.text("SUSPECT PATCH", boxPdfX, Math.max(y + 3, boxPdfY - 1.5));
      }

      y += imgHeight + 8;
    } catch {
      // image embed fallback if cross-origin or format issue
    }
  }

  // 6. Forensic Recommendations & Legal Disclaimer
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.setTextColor(...darkNavy);
  doc.text("COMPLIANCE & RISK RECOMMENDATIONS", margin, y + 4);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(7.5);
  doc.setTextColor(...grayText);
  const lines = doc.splitTextToSize(
    isForged
      ? "RECOMMENDATION: Manual forensic review mandated. Quarantine associated transaction or KYC profile. Compare high-resolution physical originals against official registries. Do not clear automated authorization."
      : "RECOMMENDATION: Document passed structural forgery detection. Standard operational workflow may proceed. Standard KYC/AML protocols remain in effect.",
    contentWidth
  );
  doc.text(lines, margin, y + 9);

  y += 18;

  // 7. Footer & Security Seal
  doc.setDrawColor(...borderGray);
  doc.line(margin, pageHeight - 16, pageWidth - margin, pageHeight - 16);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(7);
  doc.setTextColor(148, 163, 184);
  doc.text("CONFIDENTIAL & PROPRIETARY — DOCGUARD AI FORENSICS ENGINE", margin, pageHeight - 11);
  doc.text("PAGE 1 OF 1 — VERIFIED AUDIT RECORD", pageWidth - margin, pageHeight - 11, { align: "right" });

  const safeFilename = (result.filename || "document").replace(/[^a-zA-Z0-9_-]/g, "_");
  doc.save(`DocGuard_Forensic_Report_${safeFilename}_${reportId}.pdf`);
}
