import React, { useState } from "react";
import {
  User,
  Cpu,
  Database,
  Moon,
  CheckCircle2,
} from "lucide-react";
import { API_BASE } from "../utils/api";

export default function SettingsView({ health }) {
  const [profile, setProfile] = useState({
    name: "Dr. Alexander Vance",
    email: "a.vance@docguard-forensics.internal",
    role: "Senior Document Forensic Examiner",
    department: "Financial Crime & Document Integrity Unit",
    institution: "DocGuard Forensic Systems",
  });

  const [saveSuccess, setSaveSuccess] = useState(false);

  const handleSave = (e) => {
    e.preventDefault();
    setSaveSuccess(true);
    setTimeout(() => setSaveSuccess(false), 2500);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px", padding: "28px" }}>
      {/* Header */}
      <div>
        <h2 style={{ fontSize: "20px", fontWeight: 700, color: "#FFFFFF" }}>
          System Configuration & AI Model Specifications
        </h2>
        <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "2px" }}>
          Review forensic examiner profile, active ONNX inference parameters, and operational endpoints.
        </p>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))",
          gap: "24px",
        }}
      >
        {/* Examiner Profile Card */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "24px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "18px" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "8px",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-primary)",
              }}
            >
              <User size={18} />
            </div>
            <div>
              <h3 style={{ fontSize: "15px", fontWeight: 600, color: "#FFFFFF" }}>
                Forensic Examiner Profile
              </h3>
              <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                Auditor identification embedded in official PDF certificates
              </p>
            </div>
          </div>

          <form onSubmit={handleSave} style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
            <div>
              <label style={{ display: "block", fontSize: "12px", color: "var(--text-secondary)", marginBottom: "5px" }}>
                Examiner Full Name
              </label>
              <input
                type="text"
                value={profile.name}
                onChange={(e) => setProfile({ ...profile, name: e.target.value })}
                style={{
                  width: "100%",
                  padding: "9px 12px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--bg-card-subtle)",
                  border: "1px solid var(--border-subtle)",
                  color: "#FFFFFF",
                  fontSize: "13px",
                  outline: "none",
                }}
              />
            </div>

            <div>
              <label style={{ display: "block", fontSize: "12px", color: "var(--text-secondary)", marginBottom: "5px" }}>
                Department & Division
              </label>
              <input
                type="text"
                value={profile.department}
                onChange={(e) => setProfile({ ...profile, department: e.target.value })}
                style={{
                  width: "100%",
                  padding: "9px 12px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--bg-card-subtle)",
                  border: "1px solid var(--border-subtle)",
                  color: "#FFFFFF",
                  fontSize: "13px",
                  outline: "none",
                }}
              />
            </div>

            <div>
              <label style={{ display: "block", fontSize: "12px", color: "var(--text-secondary)", marginBottom: "5px" }}>
                Organization / Lab
              </label>
              <input
                type="text"
                value={profile.institution}
                onChange={(e) => setProfile({ ...profile, institution: e.target.value })}
                style={{
                  width: "100%",
                  padding: "9px 12px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--bg-card-subtle)",
                  border: "1px solid var(--border-subtle)",
                  color: "#FFFFFF",
                  fontSize: "13px",
                  outline: "none",
                }}
              />
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", marginTop: "6px" }}>
              <button
                type="submit"
                style={{
                  padding: "8px 18px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--color-primary)",
                  color: "#FFFFFF",
                  border: "none",
                  fontSize: "13px",
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {saveSuccess ? "Profile Updated!" : "Save Profile"}
              </button>
            </div>
          </form>
        </div>

        {/* AI Model Architecture & Specs */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "24px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "18px" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "8px",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-primary)",
              }}
            >
              <Cpu size={18} />
            </div>
            <div>
              <h3 style={{ fontSize: "15px", fontWeight: 600, color: "#FFFFFF" }}>
                Active AI Model Architecture
              </h3>
              <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                Deep neural network specifications loaded from export/onnx
              </p>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "10px", fontSize: "13px" }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>Model Identifier:</span>
              <span className="mono" style={{ fontWeight: 600, color: "#FFFFFF" }}>
                {health?.model || "a2_neg3_r50"}
              </span>
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>Network Backbone:</span>
              <span style={{ color: "#FFFFFF", fontWeight: 500 }}>ResNet-50 (50 Convolutional Layers)</span>
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>Inference Framework:</span>
              <span style={{ color: "var(--color-primary)", fontWeight: 600 }}>ONNX Runtime (CPU)</span>
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>Patch Resolution:</span>
              <span className="mono" style={{ color: "#FFFFFF" }}>224 × 224 pixels</span>
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>Decision Threshold:</span>
              <span className="mono" style={{ color: "var(--color-primary)", fontWeight: 700 }}>
                {health?.threshold?.toFixed(6) || "0.583372"}
              </span>
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "8px 12px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--bg-card-subtle)",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>ROC-AUC Metric:</span>
              <span className="mono" style={{ color: "var(--color-success)", fontWeight: 700 }}>
                0.9716
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Application Specs & Theme Preferences Card */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))",
          gap: "24px",
        }}
      >
        {/* Theme Preferences */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "24px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "18px" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "8px",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-primary)",
              }}
            >
              <Moon size={18} />
            </div>
            <div>
              <h3 style={{ fontSize: "15px", fontWeight: 600, color: "#FFFFFF" }}>
                Theme & Interface Identity
              </h3>
              <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                Optimized for low-light forensic inspection and high contrast
              </p>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "12px 14px",
                backgroundColor: "var(--bg-card-subtle)",
                borderRadius: "var(--radius-sm)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div>
                <div style={{ fontWeight: 600, color: "#FFFFFF", fontSize: "13px" }}>
                  Dark Navy SaaS Forensic Palette
                </div>
                <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                  #0B1220 base with #111C2E sidebar and #3478F6 accents
                </div>
              </div>
              <span
                style={{
                  fontSize: "11px",
                  fontWeight: 600,
                  color: "var(--color-success)",
                  backgroundColor: "var(--color-success-subtle)",
                  border: "1px solid var(--color-success-border)",
                  padding: "2px 8px",
                  borderRadius: "10px",
                }}
              >
                ACTIVE
              </span>
            </div>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "12px 14px",
                backgroundColor: "var(--bg-card-subtle)",
                borderRadius: "var(--radius-sm)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div>
                <div style={{ fontWeight: 600, color: "#FFFFFF", fontSize: "13px" }}>
                  Typography Hierarchy
                </div>
                <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                  Inter Display & JetBrains Mono for cryptographic hashes
                </div>
              </div>
              <CheckCircle2 size={16} color="var(--color-success)" />
            </div>
          </div>
        </div>

        {/* Backend & Environment Configuration */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "24px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "18px" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "8px",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-primary)",
              }}
            >
              <Database size={18} />
            </div>
            <div>
              <h3 style={{ fontSize: "15px", fontWeight: 600, color: "#FFFFFF" }}>
                Backend & Service Diagnostics
              </h3>
              <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                FastAPI, MongoDB, and Prometheus connection endpoints
              </p>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "10px", fontSize: "13px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--border-subtle)" }}>
              <span style={{ color: "var(--text-secondary)" }}>API Endpoint URL:</span>
              <span className="mono" style={{ color: "#FFFFFF" }}>{API_BASE}</span>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--border-subtle)" }}>
              <span style={{ color: "var(--text-secondary)" }}>API Health Status:</span>
              <span style={{ color: health?.status === "ok" ? "var(--color-success)" : "var(--color-danger)", fontWeight: 600 }}>
                {health?.status === "ok" ? "READY (200 OK)" : "OFFLINE"}
              </span>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--border-subtle)" }}>
              <span style={{ color: "var(--text-secondary)" }}>MongoDB Persistence:</span>
              <span style={{ color: health?.mongo ? "var(--color-success)" : "var(--color-warning)", fontWeight: 600 }}>
                {health?.mongo ? "Connected & Active" : "Unavailable / In-Memory"}
              </span>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", padding: "8px 0" }}>
              <span style={{ color: "var(--text-secondary)" }}>Prometheus Metrics:</span>
              <span className="mono" style={{ color: "var(--color-primary)" }}>{API_BASE}/metrics</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
