import React from "react";
import {
  RefreshCw,
  PlusCircle,
  Activity,
  User,
} from "lucide-react";

export default function Header({
  activeTab,
  setActiveTab,
  health,
  onRefreshHistory,
  isRefreshing,
}) {
  const getTabMeta = () => {
    switch (activeTab) {
      case "dashboard":
        return {
          title: "Forensic Operations Dashboard",
          subtitle: "Real-time document verification statistics and forensic intelligence overview.",
        };
      case "verify":
        return {
          title: "Document Verification Engine",
          subtitle: "Upload official documents (PDF, PNG, JPG) for deep AI forgery detection.",
        };
      case "localization":
        return {
          title: "AI Forgery Localization & XAI Studio",
          subtitle: "Grad-CAM spatial heatmap, anomaly patch coordinates, and forensic comparative overlay.",
        };
      case "results":
        return {
          title: "Forensic Inspection Report",
          subtitle: "Comprehensive risk classification, suspicion scoring, and compliance audit trail.",
        };
      case "history":
        return {
          title: "Audit & Analysis History",
          subtitle: "Complete repository of examined documents with tamper verdicts and cryptographic hashes.",
        };
      case "settings":
        return {
          title: "System Configuration & Model Specs",
          subtitle: "Active ONNX inference parameters, classification threshold, and API runtime health.",
        };
      default:
        return { title: "DocGuard AI", subtitle: "" };
    }
  };

  const meta = getTabMeta();

  return (
    <header
      style={{
        height: "72px",
        padding: "0 28px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        borderBottom: "1px solid var(--border-subtle)",
        backgroundColor: "rgba(11, 18, 32, 0.8)",
        backdropFilter: "blur(12px)",
        position: "sticky",
        top: 0,
        zIndex: 40,
      }}
    >
      {/* Title & Breadcrumbs */}
      <div>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span style={{ fontSize: "12px", color: "var(--text-muted)" }}>
            DocGuard AI
          </span>
          <span style={{ fontSize: "12px", color: "var(--border-active)" }}>/</span>
          <span style={{ fontSize: "12px", color: "var(--color-primary)", fontWeight: 500 }}>
            {activeTab.charAt(0).toUpperCase() + activeTab.slice(1)}
          </span>
        </div>
        <h1
          style={{
            fontSize: "18px",
            fontWeight: 700,
            color: "#FFFFFF",
            letterSpacing: "-0.01em",
            marginTop: "1px",
          }}
        >
          {meta.title}
        </h1>
      </div>

      {/* Right Controls: Status Pill + Refresh + CTA + Profile */}
      <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
        {/* Backend & Model Indicator */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            padding: "6px 12px",
            borderRadius: "var(--radius-sm)",
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            fontSize: "12px",
          }}
        >
          <Activity
            size={14}
            color={health?.status === "ok" ? "var(--color-success)" : "var(--color-danger)"}
          />
          <span style={{ color: "var(--text-secondary)" }}>API:</span>
          <span
            style={{
              fontWeight: 600,
              color: health?.status === "ok" ? "var(--color-success)" : "var(--color-danger)",
            }}
          >
            {health?.status === "ok" ? "ONLINE" : "OFFLINE"}
          </span>

          <span style={{ color: "var(--border-active)" }}>|</span>

          <span style={{ color: "var(--text-secondary)" }}>Threshold:</span>
          <span className="mono" style={{ color: "#FFFFFF", fontWeight: 600 }}>
            {health?.threshold ? (health.threshold * 100).toFixed(1) + "%" : "58.3%"}
          </span>
        </div>

        {/* Refresh Button */}
        <button
          onClick={onRefreshHistory}
          disabled={isRefreshing}
          title="Refresh Data & History"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            width: "36px",
            height: "36px",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
            backgroundColor: "var(--bg-card)",
            color: "var(--text-secondary)",
            cursor: isRefreshing ? "not-allowed" : "pointer",
            transition: "all var(--transition-fast)",
          }}
          onMouseEnter={(e) => {
            if (!isRefreshing) {
              e.currentTarget.style.color = "#FFFFFF";
              e.currentTarget.style.borderColor = "var(--border-active)";
            }
          }}
          onMouseLeave={(e) => {
            if (!isRefreshing) {
              e.currentTarget.style.color = "var(--text-secondary)";
              e.currentTarget.style.borderColor = "var(--border-subtle)";
            }
          }}
        >
          <RefreshCw
            size={16}
            style={{
              animation: isRefreshing ? "spin 1s linear infinite" : "none",
            }}
          />
        </button>

        {/* Quick CTA Button: Analyze New Document */}
        {activeTab !== "verify" && (
          <button
            onClick={() => setActiveTab("verify")}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "8px",
              padding: "8px 16px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--color-primary)",
              color: "#FFFFFF",
              border: "none",
              fontWeight: 600,
              fontSize: "13px",
              cursor: "pointer",
              boxShadow: "var(--shadow-glow-blue)",
              transition: "background var(--transition-fast)",
            }}
            onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "var(--color-primary-hover)")}
            onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "var(--color-primary)")}
          >
            <PlusCircle size={16} />
            <span>Analyze New Document</span>
          </button>
        )}

        {/* User Profile Badge */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "9px",
            padding: "5px 10px 5px 6px",
            borderRadius: "20px",
            backgroundColor: "var(--bg-card-subtle)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <div
            style={{
              width: "28px",
              height: "28px",
              borderRadius: "50%",
              backgroundColor: "var(--color-primary-subtle)",
              border: "1px solid var(--color-primary-border)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "var(--color-primary)",
            }}
          >
            <User size={15} />
          </div>
          <div style={{ textAlign: "left" }}>
            <div style={{ fontSize: "12px", fontWeight: 600, color: "#FFFFFF", lineHeight: 1.1 }}>
              Forensic Examiner
            </div>
            <div style={{ fontSize: "10px", color: "var(--text-muted)" }}>
              Level 3 Compliance
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
