import React from "react";
import {
  ShieldAlert,
  LayoutDashboard,
  FileCheck2,
  ScanEye,
  FileText,
  History,
  Settings,
  ChevronLeft,
  ChevronRight,
  Database,
  Cpu,
} from "lucide-react";

export default function Sidebar({
  activeTab,
  setActiveTab,
  collapsed,
  setCollapsed,
  health,
  historyCount = 0,
}) {
  const navItems = [
    {
      id: "dashboard",
      label: "Dashboard",
      icon: LayoutDashboard,
      badge: null,
    },
    {
      id: "verify",
      label: "Document Verification",
      icon: FileCheck2,
      badge: "Scan",
    },
    {
      id: "localization",
      label: "Forensic Studio",
      icon: ScanEye,
      badge: "XAI",
    },
    {
      id: "results",
      label: "Analysis Report",
      icon: FileText,
      badge: null,
    },
    {
      id: "history",
      label: "Audit History",
      icon: History,
      badge: historyCount > 0 ? historyCount : null,
    },
    {
      id: "settings",
      label: "System Settings",
      icon: Settings,
      badge: null,
    },
  ];

  return (
    <aside
      style={{
        width: collapsed ? "76px" : "260px",
        minWidth: collapsed ? "76px" : "260px",
        backgroundColor: "var(--bg-sidebar)",
        borderRight: "1px solid var(--border-subtle)",
        display: "flex",
        flexDirection: "column",
        height: "100vh",
        position: "sticky",
        top: 0,
        zIndex: 50,
        transition: "width 200ms cubic-bezier(0.4, 0, 0.2, 1)",
      }}
    >
      {/* Brand Header */}
      <div
        style={{
          height: "68px",
          display: "flex",
          alignItems: "center",
          justifyContent: collapsed ? "center" : "space-between",
          padding: collapsed ? "0" : "0 20px",
          borderBottom: "1px solid var(--border-subtle)",
        }}
      >
        <div
          onClick={() => setActiveTab("dashboard")}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "12px",
            cursor: "pointer",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              width: "38px",
              height: "38px",
              borderRadius: "10px",
              backgroundColor: "var(--color-primary-subtle)",
              border: "1px solid var(--color-primary-border)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "var(--color-primary)",
              boxShadow: "var(--shadow-glow-blue)",
              flexShrink: 0,
            }}
          >
            <ShieldAlert size={22} />
          </div>

          {!collapsed && (
            <div style={{ whiteSpace: "nowrap" }}>
              <div
                style={{
                  fontSize: "16px",
                  fontWeight: 700,
                  color: "#FFFFFF",
                  letterSpacing: "-0.02em",
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                }}
              >
                DocGuard <span style={{ color: "var(--color-primary)", fontSize: "12px", padding: "1px 6px", borderRadius: "4px", backgroundColor: "var(--color-primary-subtle)", border: "1px solid var(--color-primary-border)" }}>AI</span>
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                Forensic System v0.1
              </div>
            </div>
          )}
        </div>

        {!collapsed && (
          <button
            onClick={() => setCollapsed(true)}
            title="Collapse Sidebar"
            style={{
              background: "transparent",
              border: "none",
              color: "var(--text-muted)",
              cursor: "pointer",
              padding: "6px",
              borderRadius: "6px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
            onMouseEnter={(e) => (e.currentTarget.style.color = "var(--text-main)")}
            onMouseLeave={(e) => (e.currentTarget.style.color = "var(--text-muted)")}
          >
            <ChevronLeft size={18} />
          </button>
        )}
      </div>

      {/* Navigation List */}
      <nav
        style={{
          flex: 1,
          padding: "16px 10px",
          display: "flex",
          flexDirection: "column",
          gap: "6px",
          overflowY: "auto",
        }}
      >
        {collapsed && (
          <button
            onClick={() => setCollapsed(false)}
            title="Expand Sidebar"
            style={{
              background: "transparent",
              border: "none",
              color: "var(--text-muted)",
              cursor: "pointer",
              padding: "10px",
              borderRadius: "8px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: "8px",
            }}
            onMouseEnter={(e) => (e.currentTarget.style.color = "var(--text-main)")}
            onMouseLeave={(e) => (e.currentTarget.style.color = "var(--text-muted)")}
          >
            <ChevronRight size={18} />
          </button>
        )}

        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;

          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              title={collapsed ? item.label : undefined}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "12px",
                width: "100%",
                padding: collapsed ? "12px 0" : "11px 14px",
                justifyContent: collapsed ? "center" : "flex-start",
                borderRadius: "var(--radius-md)",
                border: isActive
                  ? "1px solid var(--border-active)"
                  : "1px solid transparent",
                backgroundColor: isActive
                  ? "var(--bg-card)"
                  : "transparent",
                color: isActive ? "#FFFFFF" : "var(--text-secondary)",
                fontWeight: isActive ? 600 : 400,
                cursor: "pointer",
                transition: "all var(--transition-fast)",
                position: "relative",
              }}
              onMouseEnter={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = "var(--bg-card-subtle)";
                  e.currentTarget.style.color = "var(--text-main)";
                }
              }}
              onMouseLeave={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = "transparent";
                  e.currentTarget.style.color = "var(--text-secondary)";
                }
              }}
            >
              {isActive && (
                <div
                  style={{
                    position: "absolute",
                    left: "2px",
                    top: "8px",
                    bottom: "8px",
                    width: "3px",
                    borderRadius: "4px",
                    backgroundColor: "var(--color-primary)",
                  }}
                />
              )}

              <Icon
                size={19}
                color={isActive ? "var(--color-primary)" : "currentColor"}
                style={{ flexShrink: 0 }}
              />

              {!collapsed && (
                <span
                  style={{
                    flex: 1,
                    textAlign: "left",
                    fontSize: "13.5px",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {item.label}
                </span>
              )}

              {!collapsed && item.badge && (
                <span
                  style={{
                    fontSize: "10px",
                    fontWeight: 600,
                    padding: "2px 7px",
                    borderRadius: "10px",
                    backgroundColor:
                      isActive
                        ? "var(--color-primary-subtle)"
                        : "rgba(255,255,255,0.06)",
                    color:
                      isActive ? "var(--color-primary)" : "var(--text-muted)",
                    border: `1px solid ${
                      isActive
                        ? "var(--color-primary-border)"
                        : "var(--border-subtle)"
                    }`,
                  }}
                >
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* System Status Mini Widget */}
      <div
        style={{
          padding: collapsed ? "12px 8px" : "14px 16px",
          borderTop: "1px solid var(--border-subtle)",
          backgroundColor: "rgba(11, 18, 32, 0.4)",
        }}
      >
        {!collapsed ? (
          <div>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                marginBottom: "8px",
              }}
            >
              <span
                style={{
                  fontSize: "11px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--text-muted)",
                }}
              >
                Inference Engine
              </span>
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "5px",
                  fontSize: "11px",
                  color:
                    health?.status === "ok"
                      ? "var(--color-success)"
                      : "var(--color-danger)",
                  fontWeight: 600,
                }}
              >
                <span
                  style={{
                    width: "6px",
                    height: "6px",
                    borderRadius: "50%",
                    backgroundColor:
                      health?.status === "ok"
                        ? "var(--color-success)"
                        : "var(--color-danger)",
                    boxShadow:
                      health?.status === "ok"
                        ? "0 0 8px var(--color-success)"
                        : "0 0 8px var(--color-danger)",
                  }}
                />
                {health?.status === "ok" ? "READY" : "OFFLINE"}
              </span>
            </div>

            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "5px",
                fontSize: "11.5px",
                color: "var(--text-secondary)",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "7px",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                <Cpu size={13} color="var(--color-primary)" />
                <span style={{ color: "#E2E8F0" }}>{health?.model || "ResNet50-Patch224"}</span>
              </div>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "7px",
                }}
              >
                <Database size={13} color={health?.mongo ? "var(--color-success)" : "var(--color-warning)"} />
                <span>MongoDB: {health?.mongo ? "Connected" : "Not connected"}</span>
              </div>
            </div>
          </div>
        ) : (
          <div
            title={`Status: ${health?.status || "Unknown"} | Model: ${health?.model || "a2_neg3_r50"}`}
            style={{
              display: "flex",
              justifyContent: "center",
              cursor: "pointer",
            }}
            onClick={() => setActiveTab("settings")}
          >
            <span
              style={{
                width: "10px",
                height: "10px",
                borderRadius: "50%",
                backgroundColor:
                  health?.status === "ok"
                    ? "var(--color-success)"
                    : "var(--color-danger)",
                boxShadow:
                  health?.status === "ok"
                    ? "0 0 8px var(--color-success)"
                    : "0 0 8px var(--color-danger)",
              }}
            />
          </div>
        )}
      </div>
    </aside>
  );
}
