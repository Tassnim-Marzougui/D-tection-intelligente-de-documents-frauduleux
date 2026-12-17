import React, { useState } from "react";
import {
  Layers,
  ShieldCheck,
  ShieldAlert,
  Clock,
  BarChart3,
  PieChart,
  Eye,
  Plus,
  Zap,
} from "lucide-react";

export default function DashboardView({
  history = [],
  health = null,
  metrics = null,
  onNavigate,
  onSelectReport,
}) {
  const [hoveredBucket, setHoveredBucket] = useState(null);

  // Compute stats strictly from real backend data
  const totalFromHistory = history.length;
  const metricsTotal =
    metrics && (metrics.authenticCount || metrics.forgedCount)
      ? metrics.authenticCount + metrics.forgedCount
      : 0;
  const totalAnalyzed = Math.max(totalFromHistory, metricsTotal);

  const authenticCount =
    metrics && metrics.authenticCount !== undefined
      ? metrics.authenticCount
      : history.filter((h) => !h.forged).length;

  const suspiciousCount =
    metrics && metrics.forgedCount !== undefined
      ? metrics.forgedCount
      : history.filter((h) => h.forged).length;

  const avgLatencyMs =
    history.length > 0
      ? Math.round(
          history.reduce((acc, cur) => acc + (cur.latency_ms || 0), 0) /
            history.length
        )
      : metrics && metrics.predictSecondsCount > 0
      ? Math.round(
          (metrics.predictSecondsSum / metrics.predictSecondsCount) * 1000
        )
      : 0;

  // Real score distribution buckets (0.0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0)
  const buckets = [
    { label: "0.0 - 0.2", range: [0, 0.2], count: 0, tag: "Clear Authentic" },
    { label: "0.2 - 0.4", range: [0.2, 0.4], count: 0, tag: "Low Risk" },
    { label: "0.4 - 0.6", range: [0.4, 0.6], count: 0, tag: "Borderline Threshold" },
    { label: "0.6 - 0.8", range: [0.6, 0.8], count: 0, tag: "Suspicious" },
    { label: "0.8 - 1.0", range: [0.8, 1.0], count: 0, tag: "High Forgery" },
  ];

  history.forEach((item) => {
    const s = item.score ?? 0;
    if (s <= 0.2) buckets[0].count++;
    else if (s <= 0.4) buckets[1].count++;
    else if (s <= 0.6) buckets[2].count++;
    else if (s <= 0.8) buckets[3].count++;
    else buckets[4].count++;
  });

  const maxBucketCount = Math.max(...buckets.map((b) => b.count), 1);

  // Authenticity percentage
  const authenticPct =
    totalAnalyzed > 0
      ? Math.round((authenticCount / totalAnalyzed) * 100)
      : 0;
  const suspiciousPct =
    totalAnalyzed > 0
      ? Math.round((suspiciousCount / totalAnalyzed) * 100)
      : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px", padding: "28px" }}>
      {/* Top Welcome & Quick Action Banner */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "16px",
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          padding: "20px 24px",
          background: "linear-gradient(135deg, rgba(21, 34, 56, 0.9) 0%, rgba(14, 24, 42, 0.95) 100%)",
          boxShadow: "var(--shadow-md)",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "4px" }}>
            <span
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
                fontSize: "11px",
                fontWeight: 600,
                color: "var(--color-primary)",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                padding: "2px 8px",
                borderRadius: "12px",
              }}
            >
              <Zap size={12} /> ONNX Forensic AI Active
            </span>
            <span style={{ fontSize: "12px", color: "var(--text-muted)" }}>
              Model: {health?.model || "a2_neg3_r50"}
            </span>
          </div>
          <h2 style={{ fontSize: "20px", fontWeight: 700, color: "#FFFFFF" }}>
            Document Forgery Intelligence Center
          </h2>
          <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "2px" }}>
            Monitoring document integrity across official passports, identity cards, invoices, and bank statements.
          </p>
        </div>

        <button
          onClick={() => onNavigate("verify")}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            backgroundColor: "var(--color-primary)",
            color: "#FFFFFF",
            border: "none",
            borderRadius: "var(--radius-md)",
            padding: "10px 20px",
            fontSize: "13.5px",
            fontWeight: 600,
            cursor: "pointer",
            boxShadow: "var(--shadow-glow-blue)",
            transition: "all var(--transition-fast)",
          }}
          onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "var(--color-primary-hover)")}
          onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "var(--color-primary)")}
        >
          <Plus size={18} />
          <span>Analyze New Document</span>
        </button>
      </div>

      {/* 4 Key Performance Metrics Cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
          gap: "16px",
        }}
      >
        {/* Total Analyzed */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
            boxShadow: "var(--shadow-sm)",
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)", fontWeight: 500 }}>
              Total Analyzed
            </span>
            <div
              style={{
                width: "34px",
                height: "34px",
                borderRadius: "8px",
                backgroundColor: "var(--color-primary-subtle)",
                border: "1px solid var(--color-primary-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-primary)",
              }}
            >
              <Layers size={18} />
            </div>
          </div>
          <div style={{ marginTop: "12px" }}>
            <div style={{ fontSize: "28px", fontWeight: 700, color: "#FFFFFF" }}>
              {totalAnalyzed}
            </div>
            <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "4px" }}>
              {history.length > 0 ? "Persisted in MongoDB database" : "Awaiting initial scans"}
            </div>
          </div>
        </div>

        {/* Authentic Documents */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)", fontWeight: 500 }}>
              Authentic Documents
            </span>
            <div
              style={{
                width: "34px",
                height: "34px",
                borderRadius: "8px",
                backgroundColor: "var(--color-success-subtle)",
                border: "1px solid var(--color-success-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-success)",
              }}
            >
              <ShieldCheck size={18} />
            </div>
          </div>
          <div style={{ marginTop: "12px" }}>
            <div style={{ fontSize: "28px", fontWeight: 700, color: "var(--color-success)" }}>
              {authenticCount}
            </div>
            <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "4px" }}>
              {totalAnalyzed > 0 ? `${authenticPct}% pass rate` : "No authentic scans yet"}
            </div>
          </div>
        </div>

        {/* Suspicious Documents */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)", fontWeight: 500 }}>
              Suspicious Documents
            </span>
            <div
              style={{
                width: "34px",
                height: "34px",
                borderRadius: "8px",
                backgroundColor: "var(--color-danger-subtle)",
                border: "1px solid var(--color-danger-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-danger)",
              }}
            >
              <ShieldAlert size={18} />
            </div>
          </div>
          <div style={{ marginTop: "12px" }}>
            <div style={{ fontSize: "28px", fontWeight: 700, color: "var(--color-danger)" }}>
              {suspiciousCount}
            </div>
            <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "4px" }}>
              {totalAnalyzed > 0 ? `${suspiciousPct}% tamper rate` : "Zero flags detected"}
            </div>
          </div>
        </div>

        {/* Average Analysis Time */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "18px 20px",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)", fontWeight: 500 }}>
              Avg Analysis Time
            </span>
            <div
              style={{
                width: "34px",
                height: "34px",
                borderRadius: "8px",
                backgroundColor: "var(--color-warning-subtle)",
                border: "1px solid var(--color-warning-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--color-warning)",
              }}
            >
              <Clock size={18} />
            </div>
          </div>
          <div style={{ marginTop: "12px" }}>
            <div style={{ fontSize: "28px", fontWeight: 700, color: "#FFFFFF" }}>
              {avgLatencyMs > 0 ? `${(avgLatencyMs / 1000).toFixed(2)}s` : "--"}
            </div>
            <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "4px" }}>
              {avgLatencyMs > 0 ? `${avgLatencyMs} ms patch batching` : "ONNX CPU runtime"}
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Charts & System Status Row */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
          gap: "20px",
        }}
      >
        {/* Interactive Chart: Forgery Suspicion Score Distribution */}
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
              marginBottom: "16px",
            }}
          >
            <div>
              <h3 style={{ fontSize: "14.5px", fontWeight: 600, color: "#FFFFFF" }}>
                Suspicion Score Distribution
              </h3>
              <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                Frequency of documents across AI suspicion bins (Threshold = 0.583)
              </p>
            </div>
            <BarChart3 size={18} color="var(--color-primary)" />
          </div>

          {/* Histogram Bar Chart */}
          <div
            style={{
              flex: 1,
              display: "flex",
              alignItems: "flex-end",
              justifyContent: "space-between",
              gap: "12px",
              height: "170px",
              paddingTop: "20px",
              paddingBottom: "10px",
              borderBottom: "1px solid var(--border-subtle)",
            }}
          >
            {buckets.map((b, idx) => {
              const heightPct =
                b.count > 0 ? Math.max((b.count / maxBucketCount) * 100, 16) : 6;
              const isDangerZone = idx >= 3;
              const isHovered = hoveredBucket === idx;

              return (
                <div
                  key={b.label}
                  onMouseEnter={() => setHoveredBucket(idx)}
                  onMouseLeave={() => setHoveredBucket(null)}
                  style={{
                    flex: 1,
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    height: "100%",
                    justifyContent: "flex-end",
                    cursor: "pointer",
                    position: "relative",
                  }}
                >
                  {/* Tooltip on hover */}
                  {isHovered && (
                    <div
                      style={{
                        position: "absolute",
                        bottom: "105%",
                        backgroundColor: "#0F172A",
                        border: "1px solid var(--border-active)",
                        padding: "6px 10px",
                        borderRadius: "6px",
                        fontSize: "11px",
                        whiteSpace: "nowrap",
                        zIndex: 20,
                        boxShadow: "var(--shadow-md)",
                      }}
                    >
                      <div style={{ fontWeight: 600, color: "#FFFFFF" }}>
                        {b.tag}
                      </div>
                      <div style={{ color: "var(--text-secondary)" }}>
                        Range: {b.label} | Documents: <b>{b.count}</b>
                      </div>
                    </div>
                  )}

                  {/* Count indicator */}
                  <span
                    style={{
                      fontSize: "11px",
                      fontWeight: 600,
                      color: isHovered ? "#FFFFFF" : "var(--text-muted)",
                      marginBottom: "6px",
                    }}
                  >
                    {b.count}
                  </span>

                  {/* Bar */}
                  <div
                    style={{
                      width: "100%",
                      maxWidth: "46px",
                      height: `${heightPct}%`,
                      borderRadius: "6px 6px 0 0",
                      backgroundColor: isDangerZone
                        ? isHovered
                          ? "#DC2626"
                          : "var(--color-danger)"
                        : isHovered
                        ? "#2563EB"
                        : "var(--color-primary)",
                      opacity: b.count === 0 ? 0.2 : 0.88,
                      transition: "all var(--transition-fast)",
                      boxShadow:
                        isHovered && isDangerZone
                          ? "var(--shadow-glow-danger)"
                          : isHovered
                          ? "var(--shadow-glow-blue)"
                          : "none",
                    }}
                  />
                </div>
              );
            })}
          </div>

          {/* X-Axis labels */}
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              gap: "12px",
              marginTop: "8px",
            }}
          >
            {buckets.map((b) => (
              <div
                key={b.label}
                style={{
                  flex: 1,
                  textAlign: "center",
                  fontSize: "10.5px",
                  color: "var(--text-muted)",
                }}
              >
                {b.label}
              </div>
            ))}
          </div>
        </div>

        {/* Verdict Proportions & System Operational Health */}
        <div
          style={{
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
          }}
        >
          <div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "14px",
              }}
            >
              <h3 style={{ fontSize: "14.5px", fontWeight: 600, color: "#FFFFFF" }}>
                Classification Proportion
              </h3>
              <PieChart size={18} color="var(--color-primary)" />
            </div>

            {/* Proportion Progress Bar */}
            <div style={{ marginBottom: "16px" }}>
              <div
                style={{
                  height: "12px",
                  width: "100%",
                  backgroundColor: "var(--bg-card-subtle)",
                  borderRadius: "6px",
                  overflow: "hidden",
                  display: "flex",
                }}
              >
                <div
                  style={{
                    width: `${authenticPct}%`,
                    backgroundColor: "var(--color-success)",
                    transition: "width 500ms ease",
                  }}
                  title={`Authentic: ${authenticPct}%`}
                />
                <div
                  style={{
                    width: `${suspiciousPct}%`,
                    backgroundColor: "var(--color-danger)",
                    transition: "width 500ms ease",
                  }}
                  title={`Suspicious: ${suspiciousPct}%`}
                />
              </div>

              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginTop: "8px",
                  fontSize: "12px",
                }}
              >
                <span style={{ color: "var(--color-success)", display: "flex", alignItems: "center", gap: "6px" }}>
                  <span style={{ width: "8px", height: "8px", borderRadius: "2px", backgroundColor: "var(--color-success)" }} />
                  Authentic: {authenticPct}% ({authenticCount})
                </span>
                <span style={{ color: "var(--color-danger)", display: "flex", alignItems: "center", gap: "6px" }}>
                  <span style={{ width: "8px", height: "8px", borderRadius: "2px", backgroundColor: "var(--color-danger)" }} />
                  Suspicious: {suspiciousPct}% ({suspiciousCount})
                </span>
              </div>
            </div>
          </div>

          {/* Forensic System Readiness Card */}
          <div
            style={{
              backgroundColor: "var(--bg-card-subtle)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-sm)",
              padding: "14px",
              fontSize: "12px",
            }}
          >
            <div style={{ fontWeight: 600, color: "#FFFFFF", marginBottom: "8px" }}>
              Active Engine Specifications
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px" }}>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Architecture:</span>
                <div style={{ color: "#FFFFFF", fontWeight: 500 }}>ResNet-50 Patch</div>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Patch Dimensions:</span>
                <div style={{ color: "#FFFFFF", fontWeight: 500 }}>224 × 224 px</div>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Decision Threshold:</span>
                <div className="mono" style={{ color: "var(--color-primary)", fontWeight: 600 }}>
                  {health?.threshold?.toFixed(4) || "0.5834"}
                </div>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Test ROC-AUC:</span>
                <div className="mono" style={{ color: "var(--color-success)", fontWeight: 600 }}>
                  0.9716 (Exported)
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Analysis History Table */}
      <div
        style={{
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: "20px",
          boxShadow: "var(--shadow-sm)",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: "16px",
          }}
        >
          <div>
            <h3 style={{ fontSize: "15px", fontWeight: 600, color: "#FFFFFF" }}>
              Recent Forensic Scans
            </h3>
            <p style={{ fontSize: "12px", color: "var(--text-muted)" }}>
              Latest evaluated documents from MongoDB audit trail
            </p>
          </div>
          <button
            onClick={() => onNavigate("history")}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "4px",
              background: "transparent",
              border: "none",
              color: "var(--color-primary)",
              fontSize: "13px",
              fontWeight: 500,
              cursor: "pointer",
            }}
          >
            View all history
          </button>
        </div>

        {history.length === 0 ? (
          <div
            style={{
              padding: "40px",
              textAlign: "center",
              color: "var(--text-muted)",
              backgroundColor: "var(--bg-card-subtle)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <p>No document inspections recorded yet.</p>
            <button
              onClick={() => onNavigate("verify")}
              style={{
                marginTop: "12px",
                padding: "8px 16px",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--color-primary)",
                color: "#FFFFFF",
                border: "none",
                fontSize: "12.5px",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Analyze your first document
            </button>
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
              <thead>
                <tr
                  style={{
                    borderBottom: "1px solid var(--border-subtle)",
                    color: "var(--text-muted)",
                    textAlign: "left",
                  }}
                >
                  <th style={{ padding: "10px 14px", fontWeight: 500 }}>Document</th>
                  <th style={{ padding: "10px 14px", fontWeight: 500 }}>Classification</th>
                  <th style={{ padding: "10px 14px", fontWeight: 500 }}>Suspicion Score</th>
                  <th style={{ padding: "10px 14px", fontWeight: 500 }}>Latency</th>
                  <th style={{ padding: "10px 14px", fontWeight: 500 }}>Date</th>
                  <th style={{ padding: "10px 14px", fontWeight: 500, textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {history.slice(0, 5).map((item) => {
                  const isForged = item.forged;
                  return (
                    <tr
                      key={item.id || item.created_at}
                      style={{
                        borderBottom: "1px solid var(--border-subtle)",
                        transition: "background var(--transition-fast)",
                      }}
                      onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "var(--bg-card-hover)")}
                      onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "transparent")}
                    >
                      <td style={{ padding: "12px 14px", color: "#FFFFFF", fontWeight: 500 }}>
                        {item.filename || "Untitled Document"}
                      </td>
                      <td style={{ padding: "12px 14px" }}>
                        <span
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "5px",
                            fontSize: "11.5px",
                            fontWeight: 600,
                            padding: "3px 9px",
                            borderRadius: "12px",
                            backgroundColor: isForged
                              ? "var(--color-danger-subtle)"
                              : "var(--color-success-subtle)",
                            color: isForged
                              ? "var(--color-danger)"
                              : "var(--color-success)",
                            border: `1px solid ${
                              isForged
                                ? "var(--color-danger-border)"
                                : "var(--color-success-border)"
                            }`,
                          }}
                        >
                          {isForged ? <ShieldAlert size={12} /> : <ShieldCheck size={12} />}
                          {isForged ? "SUSPICIOUS" : "AUTHENTIC"}
                        </span>
                      </td>
                      <td style={{ padding: "12px 14px" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                          <span className="mono" style={{ fontWeight: 600, color: "#FFFFFF" }}>
                            {((item.score || 0) * 100).toFixed(1)}%
                          </span>
                          <span style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                            (raw: {item.score?.toFixed(3)})
                          </span>
                        </div>
                      </td>
                      <td style={{ padding: "12px 14px", color: "var(--text-secondary)" }}>
                        {item.latency_ms ? `${item.latency_ms} ms` : "--"}
                      </td>
                      <td style={{ padding: "12px 14px", color: "var(--text-muted)", fontSize: "12px" }}>
                        {item.created_at ? new Date(item.created_at).toLocaleString() : "--"}
                      </td>
                      <td style={{ padding: "12px 14px", textAlign: "right" }}>
                        <button
                          onClick={() => {
                            if (onSelectReport) onSelectReport(item);
                            onNavigate("results");
                          }}
                          title="View Forensic Details"
                          style={{
                            padding: "5px 12px",
                            borderRadius: "var(--radius-sm)",
                            backgroundColor: "var(--color-primary-subtle)",
                            border: "1px solid var(--color-primary-border)",
                            color: "var(--color-primary)",
                            fontSize: "12px",
                            fontWeight: 500,
                            cursor: "pointer",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "5px",
                          }}
                          onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "rgba(52, 120, 246, 0.25)")}
                          onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "var(--color-primary-subtle)")}
                        >
                          <Eye size={13} /> Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
