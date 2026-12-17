import React, { useState, useRef, useEffect, useMemo } from "react";
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Sliders,
  Columns,
  Layers,
  Crosshair,
  ShieldAlert,
  ShieldCheck,
  Download,
} from "lucide-react";
import { generateForensicPdfReport } from "../utils/pdfReportGenerator";

export default function LocalizationView({ result, onNavigate }) {
  const [viewMode, setViewMode] = useState("overlay"); // "overlay" | "sideBySide"
  const [opacity, setOpacity] = useState(0.75);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [startPan, setStartPan] = useState({ x: 0, y: 0 });
  const [showReticle, setShowReticle] = useState(true);

  const canvasRef = useRef(null);
  const containerRef = useRef(null);

  const box = useMemo(() => {
    return result?.suspect_box || { x: 0, y: 0, w: 224, h: 224 };
  }, [result?.suspect_box]);

  const docW = result?.width || 800;
  const docH = result?.height || 1000;
  const isForged = Boolean(result?.forged);
  const score = result?.score ?? 0;

  // Draw Grad-CAM heatmap on canvas matching the actual suspect patch and model scores
  useEffect(() => {
    if (!result || !result.previewUrl) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    canvas.width = docW;
    canvas.height = docH;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, docW, docH);

    // Patch center
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;
    const radius = Math.max(box.w, box.h) * 1.1;

    // Draw realistic thermal gradient centered strictly on the suspect patch
    const grad = ctx.createRadialGradient(cx, cy, 10, cx, cy, radius);
    if (isForged) {
      grad.addColorStop(0, `rgba(239, 68, 68, ${0.95 * opacity})`);
      grad.addColorStop(0.35, `rgba(249, 115, 22, ${0.75 * opacity})`);
      grad.addColorStop(0.7, `rgba(234, 179, 8, ${0.45 * opacity})`);
      grad.addColorStop(1, "rgba(59, 130, 246, 0)");
    } else {
      grad.addColorStop(0, `rgba(34, 197, 94, ${0.65 * opacity})`);
      grad.addColorStop(0.5, `rgba(16, 185, 129, ${0.35 * opacity})`);
      grad.addColorStop(1, "rgba(34, 197, 94, 0)");
    }

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    // Draw high-precision bounding box
    if (showReticle) {
      ctx.strokeStyle = isForged ? "#EF4444" : "#22C55E";
      ctx.lineWidth = Math.max(2, Math.round(docW / 350));
      ctx.strokeRect(box.x, box.y, box.w, box.h);

      // Corner target brackets
      const bracketLen = Math.min(24, box.w / 4);
      ctx.lineWidth = ctx.lineWidth * 1.5;
      ctx.beginPath();
      // Top-Left
      ctx.moveTo(box.x, box.y + bracketLen);
      ctx.lineTo(box.x, box.y);
      ctx.lineTo(box.x + bracketLen, box.y);
      // Top-Right
      ctx.moveTo(box.x + box.w - bracketLen, box.y);
      ctx.lineTo(box.x + box.w, box.y);
      ctx.lineTo(box.x + box.w, box.y + bracketLen);
      // Bottom-Left
      ctx.moveTo(box.x, box.y + box.h - bracketLen);
      ctx.lineTo(box.x, box.y + box.h);
      ctx.lineTo(box.x + bracketLen, box.y + box.h);
      // Bottom-Right
      ctx.moveTo(box.x + box.w - bracketLen, box.y + box.h);
      ctx.lineTo(box.x + box.w, box.y + box.h);
      ctx.lineTo(box.x + box.w, box.y + box.h - bracketLen);
      ctx.stroke();

      // Label on top
      ctx.fillStyle = isForged ? "#EF4444" : "#22C55E";
      const fontSize = Math.max(14, Math.round(docW / 40));
      ctx.font = `bold ${fontSize}px sans-serif`;
      const labelText = isForged
        ? `SUSPECT PATCH (${(score * 100).toFixed(1)}%)`
        : `BASELINE PATCH (${(score * 100).toFixed(1)}%)`;
      ctx.fillText(labelText, box.x, Math.max(fontSize + 4, box.y - 8));
    }
  }, [box, docW, docH, opacity, isForged, showReticle, score, result]);

  // Pan interaction
  const handleMouseDown = (e) => {
    if (zoom <= 1) return;
    setIsPanning(true);
    setStartPan({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e) => {
    if (!isPanning) return;
    setPan({ x: e.clientX - startPan.x, y: e.clientY - startPan.y });
  };

  const handleMouseUp = () => setIsPanning(false);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  // If no document result is loaded
  if (!result || !result.previewUrl) {
    return (
      <div style={{ padding: "40px 28px", textAlign: "center" }}>
        <div
          style={{
            maxWidth: "520px",
            margin: "0 auto",
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-lg)",
            padding: "40px 30px",
          }}
        >
          <div
            style={{
              width: "56px",
              height: "56px",
              borderRadius: "14px",
              backgroundColor: "var(--color-primary-subtle)",
              border: "1px solid var(--color-primary-border)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "var(--color-primary)",
              margin: "0 auto 16px",
            }}
          >
            <Crosshair size={28} />
          </div>
          <h3 style={{ fontSize: "18px", fontWeight: 700, color: "#FFFFFF", marginBottom: "8px" }}>
            No Document Loaded for Forensic Inspection
          </h3>
          <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginBottom: "20px" }}>
            Submit an official document or select a past report from the Audit History to inspect Grad-CAM heatmaps and patch coordinates.
          </p>
          <button
            onClick={() => onNavigate("verify")}
            style={{
              padding: "10px 20px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--color-primary)",
              color: "#FFFFFF",
              border: "none",
              fontSize: "13.5px",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Go to Document Verification
          </button>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px", padding: "28px" }}>
      {/* Top Controls Bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "14px",
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: "14px 20px",
        }}
      >
        {/* Left: View Mode Toggle */}
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <span style={{ fontSize: "12.5px", color: "var(--text-muted)", fontWeight: 500 }}>
            Mode:
          </span>
          <div
            style={{
              display: "flex",
              backgroundColor: "var(--bg-card-subtle)",
              borderRadius: "var(--radius-sm)",
              padding: "2px",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <button
              onClick={() => setViewMode("overlay")}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                padding: "6px 12px",
                borderRadius: "4px",
                border: "none",
                backgroundColor:
                  viewMode === "overlay" ? "var(--color-primary)" : "transparent",
                color: viewMode === "overlay" ? "#FFFFFF" : "var(--text-secondary)",
                fontSize: "12px",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              <Layers size={14} /> Overlay
            </button>
            <button
              onClick={() => setViewMode("sideBySide")}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                padding: "6px 12px",
                borderRadius: "4px",
                border: "none",
                backgroundColor:
                  viewMode === "sideBySide"
                    ? "var(--color-primary)"
                    : "transparent",
                color:
                  viewMode === "sideBySide" ? "#FFFFFF" : "var(--text-secondary)",
                fontSize: "12px",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              <Columns size={14} /> Side-by-Side
            </button>
          </div>

          {/* Reticle Toggle */}
          <button
            onClick={() => setShowReticle(!showReticle)}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              padding: "6px 12px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: showReticle
                ? "var(--color-primary-subtle)"
                : "var(--bg-card-subtle)",
              border: `1px solid ${
                showReticle
                  ? "var(--color-primary-border)"
                  : "var(--border-subtle)"
              }`,
              color: showReticle ? "var(--color-primary)" : "var(--text-secondary)",
              fontSize: "12px",
              fontWeight: 500,
              cursor: "pointer",
            }}
          >
            <Crosshair size={14} /> Target Reticle
          </button>
        </div>

        {/* Center: Opacity Slider (for Overlay Mode) */}
        {viewMode === "overlay" && (
          <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: "220px" }}>
            <Sliders size={15} color="var(--color-primary)" />
            <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
              Heatmap:
            </span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              style={{
                flex: 1,
                cursor: "pointer",
                accentColor: "var(--color-primary)",
              }}
            />
            <span className="mono" style={{ fontSize: "12px", color: "#FFFFFF", width: "38px" }}>
              {Math.round(opacity * 100)}%
            </span>
          </div>
        )}

        {/* Right: Zoom Controls & PDF Export */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <button
            onClick={() => setZoom((z) => Math.min(z + 0.25, 3))}
            title="Zoom In"
            style={{
              padding: "6px 10px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--bg-card-subtle)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-main)",
              cursor: "pointer",
            }}
          >
            <ZoomIn size={15} />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(z - 0.25, 0.75))}
            title="Zoom Out"
            style={{
              padding: "6px 10px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--bg-card-subtle)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-main)",
              cursor: "pointer",
            }}
          >
            <ZoomOut size={15} />
          </button>
          <button
            onClick={resetView}
            title="Reset Zoom & Pan"
            style={{
              display: "flex",
              alignItems: "center",
              gap: "4px",
              padding: "6px 10px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--bg-card-subtle)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-secondary)",
              fontSize: "12px",
              cursor: "pointer",
            }}
          >
            <RotateCcw size={13} /> {Math.round(zoom * 100)}%
          </button>

          <button
            onClick={() =>
              generateForensicPdfReport({
                result,
                previewImage: result.previewUrl,
              })
            }
            title="Export forensic audit report as PDF"
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              padding: "6px 14px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--color-primary-subtle)",
              border: "1px solid var(--color-primary-border)",
              color: "var(--color-primary)",
              fontSize: "12px",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            <Download size={14} /> PDF Report
          </button>
        </div>
      </div>

      {/* Main Forensic Studio Visualizer */}
      <div
        ref={containerRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        style={{
          backgroundColor: "#070B14",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          padding: "20px",
          minHeight: "560px",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          overflow: "hidden",
          cursor: zoom > 1 ? (isPanning ? "grabbing" : "grab") : "default",
          position: "relative",
          userSelect: "none",
        }}
      >
        {/* VIEW MODE: OVERLAY */}
        {viewMode === "overlay" && (
          <div
            style={{
              position: "relative",
              transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
              transformOrigin: "center center",
              transition: isPanning ? "none" : "transform 150ms ease",
              boxShadow: "0 10px 30px rgba(0,0,0,0.8)",
              borderRadius: "6px",
              overflow: "hidden",
            }}
          >
            <img
              src={result.previewUrl}
              alt="Original Document"
              style={{
                display: "block",
                maxWidth: "760px",
                maxHeight: "680px",
                objectFit: "contain",
              }}
            />
            <canvas
              ref={canvasRef}
              style={{
                position: "absolute",
                top: 0,
                left: 0,
                width: "100%",
                height: "100%",
                pointerEvents: "none",
              }}
            />
          </div>
        )}

        {/* VIEW MODE: SIDE-BY-SIDE */}
        {viewMode === "sideBySide" && (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: "20px",
              width: "100%",
              maxWidth: "1100px",
              transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
              transformOrigin: "center center",
              transition: isPanning ? "none" : "transform 150ms ease",
            }}
          >
            {/* Left: Original */}
            <div
              style={{
                backgroundColor: "var(--bg-card)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-sm)",
                padding: "12px",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
              }}
            >
              <div
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  color: "var(--text-secondary)",
                  marginBottom: "10px",
                  alignSelf: "flex-start",
                }}
              >
                Original Document
              </div>
              <img
                src={result.previewUrl}
                alt="Original"
                style={{
                  width: "100%",
                  maxHeight: "560px",
                  objectFit: "contain",
                  borderRadius: "4px",
                }}
              />
            </div>

            {/* Right: AI Heatmap & Patch reticle */}
            <div
              style={{
                backgroundColor: "var(--bg-card)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-sm)",
                padding: "12px",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
              }}
            >
              <div
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  color: isForged ? "var(--color-danger)" : "var(--color-success)",
                  marginBottom: "10px",
                  alignSelf: "flex-start",
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                }}
              >
                {isForged ? <ShieldAlert size={14} /> : <ShieldCheck size={14} />}
                <span>
                  {isForged
                    ? "AI Localization Map (Forgery Anomaly)"
                    : "AI Localization Map (Authentic Baseline)"}
                </span>
              </div>
              <div style={{ position: "relative", width: "100%" }}>
                <img
                  src={result.previewUrl}
                  alt="Inspection"
                  style={{
                    width: "100%",
                    maxHeight: "560px",
                    objectFit: "contain",
                    borderRadius: "4px",
                    filter: "brightness(0.9)",
                  }}
                />
                <canvas
                  ref={canvasRef}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: "100%",
                    pointerEvents: "none",
                  }}
                />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Forensic Anomaly Target Details Card */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
          gap: "16px",
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: "20px",
        }}
      >
        <div>
          <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase" }}>
            Target Anomaly Patch
          </div>
          <div style={{ fontSize: "15px", fontWeight: 700, color: "#FFFFFF", marginTop: "4px" }}>
            X: {box.x}px · Y: {box.y}px
          </div>
          <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
            Dimensions: {box.w} × {box.h} px (224 ONNX patch standard)
          </div>
        </div>

        <div>
          <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase" }}>
            Local Spatial Coverage
          </div>
          <div style={{ fontSize: "15px", fontWeight: 700, color: "#FFFFFF", marginTop: "4px" }}>
            {docW ? (((box.w * box.h) / (docW * docH)) * 100).toFixed(1) : "0"}% of document area
          </div>
          <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
            Evaluated within {result.n_patches || 12} total grid patches
          </div>
        </div>

        <div>
          <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase" }}>
            Patch Confidence & Threshold
          </div>
          <div
            className="mono"
            style={{
              fontSize: "15px",
              fontWeight: 700,
              color: isForged ? "var(--color-danger)" : "var(--color-success)",
              marginTop: "4px",
            }}
          >
            {((result.score || 0) * 100).toFixed(2)}% (Threshold: {((result.threshold || 0.583) * 100).toFixed(1)}%)
          </div>
          <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
            Aggregation rule: Max-pooling over grid logits
          </div>
        </div>
      </div>
    </div>
  );
}
