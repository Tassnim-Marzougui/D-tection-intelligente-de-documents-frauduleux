import React from "react";
import {
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  Download,
  ScanEye,
  FileText,
  ExternalLink,
} from "lucide-react";
import { generateForensicPdfReport } from "../utils/pdfReportGenerator";

export default function ResultsView({ result, onNavigate }) {
  if (!result) {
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
            <FileText size={28} />
          </div>
          <h3 style={{ fontSize: "18px", fontWeight: 700, color: "#FFFFFF", marginBottom: "8px" }}>
            No Analysis Report Available
          </h3>
          <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginBottom: "20px" }}>
            Submit an official document for AI verification or select a scan from the history table to generate the forensic report.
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
            Analyze Document
          </button>
        </div>
      </div>
    );
  }

  const isForged = Boolean(result.forged);
  const score = result.score ?? 0;
  const threshold = result.threshold ?? 0.58337;

  // Clear distinction between suspicion score and model certainty
  const suspicionScorePct = (score * 100).toFixed(2);
  const thresholdPct = (threshold * 100).toFixed(1);
  const modelConfidencePct = isForged
    ? (score * 100).toFixed(2)
    : ((1 - score) * 100).toFixed(2);

  const box = result.suspect_box || { x: 0, y: 0, w: 224, h: 224 };
  const docW = result.width || 800;
  const docH = result.height || 1000;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px", padding: "28px" }}>
      {/* Top Action Bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "14px",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span style={{ fontSize: "12px", color: "var(--text-muted)" }}>Audit Record ID:</span>
            <span className="mono" style={{ fontSize: "12px", color: "var(--color-primary)", fontWeight: 600 }}>
              {result.id || "DG-SESSION-TEMP"}
            </span>
          </div>
          <h2 style={{ fontSize: "20px", fontWeight: 700, color: "#FFFFFF", marginTop: "2px" }}>
            Forensic Inspection Report: {result.filename || "Uploaded Document"}
          </h2>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <button
            onClick={() => onNavigate("localization")}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              padding: "9px 16px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-active)",
              color: "#FFFFFF",
              fontSize: "13px",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            <ScanEye size={15} color="var(--color-primary)" />
            <span>Open in Forensic Studio</span>
          </button>

          <button
            onClick={() =>
              generateForensicPdfReport({
                result,
                previewImage: result.previewUrl,
              })
            }
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              padding: "9px 18px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--color-primary)",
              color: "#FFFFFF",
              border: "none",
              fontSize: "13px",
              fontWeight: 600,
              cursor: "pointer",
              boxShadow: "var(--shadow-glow-blue)",
            }}
          >
            <Download size={15} />
            <span>Download PDF Report</span>
          </button>
        </div>
      </div>

      {/* Hero Executive Classification Banner */}
      <div
        style={{
          backgroundColor: isForged
            ? "rgba(239, 68, 68, 0.08)"
            : "rgba(34, 197, 94, 0.08)",
          border: `1px solid ${
            isForged ? "var(--color-danger-border)" : "var(--color-success-border)"
          }`,
          borderRadius: "var(--radius-lg)",
          padding: "24px 28px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "20px",
          boxShadow: isForged
            ? "var(--shadow-glow-danger)"
            : "var(--shadow-glow-success)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "18px" }}>
          <div
            style={{
              width: "52px",
              height: "52px",
              borderRadius: "14px",
              backgroundColor: isForged
                ? "var(--color-danger-subtle)"
                : "var(--color-success-subtle)",
              border: `1px solid ${
                isForged ? "var(--color-danger)" : "var(--color-success)"
              }`,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: isForged ? "var(--color-danger)" : "var(--color-success)",
              flexShrink: 0,
            }}
          >
            {isForged ? <ShieldAlert size={28} /> : <ShieldCheck size={28} />}
          </div>
          <div>
            <div
              style={{
                fontSize: "12px",
                fontWeight: 600,
                color: isForged ? "var(--color-danger)" : "var(--color-success)",
                textTransform: "uppercase",
                letterSpacing: "0.05em",
              }}
            >
              Primary AI Classification
            </div>
            <h1
              style={{
                fontSize: "24px",
                fontWeight: 800,
                color: "#FFFFFF",
                margin: "2px 0",
              }}
            >
              {isForged
                ? "SUSPICIOUS — LIKELY FORGERY DETECTED"
                : "AUTHENTIC — NO FORGERY DETECTED"}
            </h1>
            <p style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
              {isForged
                ? `The maximum patch anomaly score (${suspicionScorePct}%) exceeds the operational threshold (${thresholdPct}%).`
                : `All document regions conform with authentic document baseline (max score ${suspicionScorePct}% < threshold ${thresholdPct}%).`}
            </p>
          </div>
        </div>

        {/* Confidence Gauge */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "20px",
            backgroundColor: "rgba(11, 18, 32, 0.6)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "12px 20px",
          }}
        >
          <div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)", textTransform: "uppercase" }}>
              Model Verdict Certainty
            </div>
            <div
              className="mono"
              style={{
                fontSize: "22px",
                fontWeight: 700,
                color: isForged ? "var(--color-danger)" : "var(--color-success)",
              }}
            >
              {modelConfidencePct}%
            </div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
              {isForged ? "Confidence in tampering" : "Confidence in authenticity"}
            </div>
          </div>
        </div>
      </div>

      {/* Forensic Score Breakdown & Distinction Cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
          gap: "16px",
        }}
      >
        {/* Forgery Suspicion Score vs Threshold */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
          }}
        >
          <div style={{ fontSize: "12px", color: "var(--text-muted)", fontWeight: 500 }}>
            Forgery Suspicion Score
          </div>
          <div
            className="mono"
            style={{
              fontSize: "26px",
              fontWeight: 700,
              color: isForged ? "var(--color-danger)" : "var(--color-success)",
              marginTop: "8px",
            }}
          >
            {suspicionScorePct}%
          </div>
          <div style={{ marginTop: "10px" }}>
            <div
              style={{
                height: "6px",
                width: "100%",
                backgroundColor: "var(--bg-card-subtle)",
                borderRadius: "3px",
                position: "relative",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  height: "100%",
                  width: `${Math.min(score * 100, 100)}%`,
                  backgroundColor: isForged ? "var(--color-danger)" : "var(--color-success)",
                }}
              />
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "11px", marginTop: "4px", color: "var(--text-muted)" }}>
              <span>0% (Clean)</span>
              <span style={{ color: "var(--color-primary)" }}>Threshold: {thresholdPct}%</span>
              <span>100% (Tampered)</span>
            </div>
          </div>
        </div>

        {/* Patch Coverage Details */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
          }}
        >
          <div style={{ fontSize: "12px", color: "var(--text-muted)", fontWeight: 500 }}>
            Spatial Patch Analysis
          </div>
          <div style={{ fontSize: "26px", fontWeight: 700, color: "#FFFFFF", marginTop: "8px" }}>
            {result.n_patches || 12} Patches
          </div>
          <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "8px" }}>
            Resolution: {docW} × {docH} px <br />
            Patch size: {box.w} × {box.h} px (ResNet-50)
          </div>
        </div>

        {/* Inference Latency */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
          }}
        >
          <div style={{ fontSize: "12px", color: "var(--text-muted)", fontWeight: 500 }}>
            Processing Latency
          </div>
          <div style={{ fontSize: "26px", fontWeight: 700, color: "#FFFFFF", marginTop: "8px" }}>
            {result.latency_ms ? `${result.latency_ms} ms` : "--"}
          </div>
          <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "8px" }}>
            Throughput: {result.latency_ms && result.n_patches ? `${Math.round(result.n_patches / (result.latency_ms / 1000))} patches/sec` : "CPU Execution"}
            <br />
            Architecture: {result.model || "ResNet50 ONNX"}
          </div>
        </div>
      </div>

      {/* Visual Explanation & Document Snapshot */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1.3fr",
          gap: "20px",
        }}
      >
        {/* Left: Document Thumbnail with Bounding Box */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "12px",
            }}
          >
            <span style={{ fontSize: "13px", fontWeight: 600, color: "#FFFFFF" }}>
              Target Anomaly Localization
            </span>
            <button
              onClick={() => onNavigate("localization")}
              style={{
                background: "transparent",
                border: "none",
                color: "var(--color-primary)",
                fontSize: "12px",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                gap: "4px",
              }}
            >
              Open Full Studio <ExternalLink size={13} />
            </button>
          </div>

          <div
            style={{
              position: "relative",
              backgroundColor: "#050912",
              borderRadius: "var(--radius-sm)",
              overflow: "hidden",
              border: "1px solid var(--border-subtle)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              maxHeight: "360px",
            }}
          >
            {result.previewUrl ? (
              <div style={{ position: "relative", display: "inline-block" }}>
                <img
                  src={result.previewUrl}
                  alt="Inspection target"
                  style={{
                    maxHeight: "360px",
                    maxWidth: "100%",
                    display: "block",
                  }}
                />
                {/* Real Suspect Box mapped to natural image dimensions */}
                {docW > 0 && docH > 0 && (
                  <div
                    style={{
                      position: "absolute",
                      left: `${(box.x / docW) * 100}%`,
                      top: `${(box.y / docH) * 100}%`,
                      width: `${(box.w / docW) * 100}%`,
                      height: `${(box.h / docH) * 100}%`,
                      border: `2px solid ${isForged ? "var(--color-danger)" : "var(--color-success)"}`,
                      backgroundColor: isForged
                        ? "rgba(239, 68, 68, 0.25)"
                        : "rgba(34, 197, 94, 0.15)",
                      boxSizing: "border-box",
                      pointerEvents: "none",
                    }}
                  />
                )}
              </div>
            ) : (
              <div style={{ padding: "40px", color: "var(--text-muted)" }}>
                No preview available
              </div>
            )}
          </div>

          <div style={{ marginTop: "12px", fontSize: "11.5px", color: "var(--text-muted)" }}>
            Bounding box denotes peak logit patch ({box.x}, {box.y}, {box.w}x{box.h} px).
          </div>
        </div>

        {/* Right: Human Verification Recommendation & Forensic Audit Trail */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "16px",
          }}
        >
          {/* Recommendation Box */}
          <div
            style={{
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "20px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "10px" }}>
              <AlertTriangle
                size={18}
                color={isForged ? "var(--color-danger)" : "var(--color-success)"}
              />
              <h3 style={{ fontSize: "14.5px", fontWeight: 700, color: "#FFFFFF" }}>
                Recommendation for Human Examiner
              </h3>
            </div>

            <p style={{ fontSize: "13px", color: "var(--text-secondary)", lineHeight: 1.6 }}>
              {isForged ? (
                <span>
                  <b>Action Mandated:</b> Quarantine this document immediately. High-risk tampering was localized in the target region. Check physical security threads, guilloche background micro-patterns, and font baselines against certified templates. Do not authorize automated onboarding.
                </span>
              ) : (
                <span>
                  <b>Standard Clearance:</b> Document passed convolutional patch analysis without statistical anomalies above threshold. Standard KYC/compliance workflow may proceed.
                </span>
              )}
            </p>

            <div
              style={{
                marginTop: "14px",
                padding: "10px 14px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
                fontSize: "12px",
                color: "var(--text-muted)",
              }}
            >
              <b>Model Operating Characteristics:</b> The ResNet-50 patch model operates at a nominal false positive rate of ~6% with an estimated ~12% false negative rate on compressed scans. Human verification is a requisite secondary control.
            </div>
          </div>

          {/* Cryptographic & Forensic Audit Details */}
          <div
            style={{
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "20px",
            }}
          >
            <h3 style={{ fontSize: "14px", fontWeight: 600, color: "#FFFFFF", marginBottom: "12px" }}>
              Cryptographic Integrity Audit
            </h3>

            <div style={{ display: "flex", flexDirection: "column", gap: "10px", fontSize: "12.5px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ color: "var(--text-muted)" }}>SHA-256 Digest:</span>
                <span className="mono" style={{ color: "#FFFFFF", fontSize: "11px" }}>
                  {result.sha256 ? `${result.sha256.substring(0, 24)}...` : "Computed on save"}
                </span>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ color: "var(--text-muted)" }}>Analysis Timestamp:</span>
                <span style={{ color: "#FFFFFF" }}>
                  {result.created_at ? new Date(result.created_at).toUTCString() : "Live session"}
                </span>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ color: "var(--text-muted)" }}>Aggregation Method:</span>
                <span style={{ color: "var(--color-primary)" }}>
                  Global Max Logit (p_max &gt;= threshold)
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
