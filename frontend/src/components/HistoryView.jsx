import React, { useState, useMemo } from "react";
import {
  Search,
  ShieldCheck,
  ShieldAlert,
  Eye,
  Download,
  ChevronLeft,
  ChevronRight,
  Database,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import { generateForensicPdfReport } from "../utils/pdfReportGenerator";

export default function HistoryView({
  history = [],
  onSelectReport,
  onNavigate,
  onRefresh,
  isRefreshing,
}) {
  const [search, setSearch] = useState("");
  const [filterVerdict, setFilterVerdict] = useState("all"); // "all" | "authentic" | "forged"
  const [sortBy, setSortBy] = useState("date_desc"); // "date_desc" | "date_asc" | "score_desc" | "score_asc" | "latency"
  const [page, setPage] = useState(1);
  const pageSize = 10;

  // Filter and sort items
  const filteredItems = useMemo(() => {
    let result = [...history];

    // Search query
    if (search.trim()) {
      const q = search.toLowerCase().trim();
      result = result.filter(
        (item) =>
          (item.filename && item.filename.toLowerCase().includes(q)) ||
          (item.id && item.id.toLowerCase().includes(q)) ||
          (item.sha256 && item.sha256.toLowerCase().includes(q))
      );
    }

    // Verdict filter
    if (filterVerdict === "authentic") {
      result = result.filter((item) => !item.forged);
    } else if (filterVerdict === "forged") {
      result = result.filter((item) => item.forged);
    }

    // Sorting
    result.sort((a, b) => {
      if (sortBy === "date_desc") {
        return new Date(b.created_at || 0) - new Date(a.created_at || 0);
      } else if (sortBy === "date_asc") {
        return new Date(a.created_at || 0) - new Date(b.created_at || 0);
      } else if (sortBy === "score_desc") {
        return (b.score || 0) - (a.score || 0);
      } else if (sortBy === "score_asc") {
        return (a.score || 0) - (b.score || 0);
      } else if (sortBy === "latency") {
        return (b.latency_ms || 0) - (a.latency_ms || 0);
      }
      return 0;
    });

    return result;
  }, [history, search, filterVerdict, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filteredItems.length / pageSize));
  const currentPage = Math.min(page, totalPages);
  const pageItems = filteredItems.slice(
    (currentPage - 1) * pageSize,
    currentPage * pageSize
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px", padding: "28px" }}>
      {/* Header & Controls */}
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
          <h2 style={{ fontSize: "20px", fontWeight: 700, color: "#FFFFFF" }}>
            Forensic Audit & Analysis History
          </h2>
          <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "2px" }}>
            All inspected documents, classification logs, and cryptographic verification receipts.
          </p>
        </div>

        <button
          onClick={onRefresh}
          disabled={isRefreshing}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            padding: "8px 16px",
            borderRadius: "var(--radius-sm)",
            backgroundColor: "var(--bg-card)",
            border: "1px solid var(--border-subtle)",
            color: "var(--text-main)",
            fontSize: "12.5px",
            fontWeight: 500,
            cursor: isRefreshing ? "not-allowed" : "pointer",
          }}
        >
          <RefreshCw
            size={14}
            style={{ animation: isRefreshing ? "spin 1s linear infinite" : "none" }}
          />
          <span>Refresh Database</span>
        </button>
      </div>

      {/* Filter and Search Bar */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "12px",
          alignItems: "center",
          justifyContent: "space-between",
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: "14px 18px",
        }}
      >
        {/* Search Input */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            backgroundColor: "var(--bg-card-subtle)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-sm)",
            padding: "7px 12px",
            minWidth: "260px",
            flex: 1,
          }}
        >
          <Search size={16} color="var(--text-muted)" />
          <input
            type="text"
            placeholder="Search by document name, record ID, or hash..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            style={{
              background: "transparent",
              border: "none",
              color: "#FFFFFF",
              fontSize: "13px",
              outline: "none",
              width: "100%",
            }}
          />
        </div>

        {/* Verdict Filter Buttons */}
        <div style={{ display: "flex", gap: "6px" }}>
          {[
            { id: "all", label: `All (${history.length})` },
            {
              id: "authentic",
              label: `Authentic (${history.filter((h) => !h.forged).length})`,
            },
            {
              id: "forged",
              label: `Suspicious (${history.filter((h) => h.forged).length})`,
            },
          ].map((btn) => (
            <button
              key={btn.id}
              onClick={() => {
                setFilterVerdict(btn.id);
                setPage(1);
              }}
              style={{
                padding: "6px 12px",
                borderRadius: "var(--radius-sm)",
                border: "none",
                backgroundColor:
                  filterVerdict === btn.id
                    ? "var(--color-primary)"
                    : "var(--bg-card-subtle)",
                color: filterVerdict === btn.id ? "#FFFFFF" : "var(--text-secondary)",
                fontSize: "12px",
                fontWeight: 600,
                cursor: "pointer",
                transition: "all var(--transition-fast)",
              }}
            >
              {btn.label}
            </button>
          ))}
        </div>

        {/* Sort Select */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <SlidersHorizontal size={14} color="var(--text-muted)" />
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            style={{
              backgroundColor: "var(--bg-card-subtle)",
              border: "1px solid var(--border-subtle)",
              color: "#FFFFFF",
              borderRadius: "var(--radius-sm)",
              padding: "6px 10px",
              fontSize: "12px",
              outline: "none",
              cursor: "pointer",
            }}
          >
            <option value="date_desc">Newest First</option>
            <option value="date_asc">Oldest First</option>
            <option value="score_desc">Highest Suspicion</option>
            <option value="score_asc">Lowest Suspicion</option>
            <option value="latency">Highest Latency</option>
          </select>
        </div>
      </div>

      {/* History Table Card */}
      <div
        style={{
          backgroundColor: "var(--bg-card)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          overflow: "hidden",
        }}
      >
        {history.length === 0 ? (
          <div
            style={{
              padding: "60px 20px",
              textAlign: "center",
              color: "var(--text-muted)",
            }}
          >
            <Database size={36} color="var(--border-active)" style={{ margin: "0 auto 12px" }} />
            <h4 style={{ fontSize: "16px", color: "#FFFFFF", marginBottom: "4px" }}>
              MongoDB History Empty or Offline
            </h4>
            <p style={{ fontSize: "13px", maxWidth: "420px", margin: "0 auto 16px" }}>
              Upload and analyze official documents in the Verification Engine to populate the forensic audit ledger.
            </p>
            <button
              onClick={() => onNavigate("verify")}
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
              Verify First Document
            </button>
          </div>
        ) : filteredItems.length === 0 ? (
          <div style={{ padding: "40px", textAlign: "center", color: "var(--text-muted)" }}>
            No documents matched your search filter "{search}".
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
              <thead>
                <tr
                  style={{
                    backgroundColor: "var(--bg-card-subtle)",
                    borderBottom: "1px solid var(--border-subtle)",
                    color: "var(--text-muted)",
                    textAlign: "left",
                  }}
                >
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Document Name</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Verdict</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Suspicion Score</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Patches & Dimensions</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Latency</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600 }}>Timestamp</th>
                  <th style={{ padding: "12px 16px", fontWeight: 600, textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {pageItems.map((item) => {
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
                      {/* Document Name & ID */}
                      <td style={{ padding: "12px 16px" }}>
                        <div style={{ fontWeight: 600, color: "#FFFFFF" }}>
                          {item.filename || "Uploaded File"}
                        </div>
                        {item.id && (
                          <div className="mono" style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                            ID: {item.id}
                          </div>
                        )}
                      </td>

                      {/* Verdict Badge */}
                      <td style={{ padding: "12px 16px" }}>
                        <span
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "5px",
                            fontSize: "11px",
                            fontWeight: 700,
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

                      {/* Suspicion Score */}
                      <td style={{ padding: "12px 16px" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                          <span
                            className="mono"
                            style={{
                              fontWeight: 700,
                              color: isForged ? "var(--color-danger)" : "var(--color-success)",
                            }}
                          >
                            {((item.score || 0) * 100).toFixed(2)}%
                          </span>
                          <span style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                            (thr: {((item.threshold || 0.583) * 100).toFixed(1)}%)
                          </span>
                        </div>
                      </td>

                      {/* Dimensions */}
                      <td style={{ padding: "12px 16px", color: "var(--text-secondary)" }}>
                        <div>{item.n_patches || "--"} patches</div>
                        <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                          {item.width && item.height ? `${item.width} × ${item.height} px` : "--"}
                        </div>
                      </td>

                      {/* Latency */}
                      <td style={{ padding: "12px 16px", color: "var(--text-secondary)" }}>
                        {item.latency_ms ? `${item.latency_ms} ms` : "--"}
                      </td>

                      {/* Date */}
                      <td style={{ padding: "12px 16px", color: "var(--text-muted)", fontSize: "12px" }}>
                        {item.created_at ? new Date(item.created_at).toLocaleString() : "--"}
                      </td>

                      {/* Actions */}
                      <td style={{ padding: "12px 16px", textAlign: "right" }}>
                        <div style={{ display: "inline-flex", gap: "6px" }}>
                          <button
                            onClick={() => {
                              onSelectReport(item);
                              onNavigate("results");
                            }}
                            title="View Forensic Details"
                            style={{
                              padding: "5px 10px",
                              borderRadius: "var(--radius-sm)",
                              backgroundColor: "var(--color-primary-subtle)",
                              border: "1px solid var(--color-primary-border)",
                              color: "var(--color-primary)",
                              fontSize: "12px",
                              fontWeight: 500,
                              cursor: "pointer",
                              display: "inline-flex",
                              alignItems: "center",
                              gap: "4px",
                            }}
                          >
                            <Eye size={13} /> Inspect
                          </button>

                          <button
                            onClick={() => generateForensicPdfReport({ result: item })}
                            title="Download PDF Certificate"
                            style={{
                              padding: "5px 9px",
                              borderRadius: "var(--radius-sm)",
                              backgroundColor: "var(--bg-card-subtle)",
                              border: "1px solid var(--border-subtle)",
                              color: "var(--text-secondary)",
                              cursor: "pointer",
                            }}
                          >
                            <Download size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination Bar */}
        {filteredItems.length > pageSize && (
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              padding: "12px 18px",
              borderTop: "1px solid var(--border-subtle)",
              backgroundColor: "var(--bg-card-subtle)",
              fontSize: "12.5px",
              color: "var(--text-secondary)",
            }}
          >
            <div>
              Showing {(currentPage - 1) * pageSize + 1} to{" "}
              {Math.min(currentPage * pageSize, filteredItems.length)} of {filteredItems.length} records
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <button
                onClick={() => setPage((p) => Math.max(p - 1, 1))}
                disabled={currentPage === 1}
                style={{
                  padding: "5px 10px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--bg-card)",
                  border: "1px solid var(--border-subtle)",
                  color: currentPage === 1 ? "var(--text-muted)" : "var(--text-main)",
                  cursor: currentPage === 1 ? "not-allowed" : "pointer",
                  display: "flex",
                  alignItems: "center",
                }}
              >
                <ChevronLeft size={16} />
              </button>

              <span style={{ fontWeight: 600, color: "#FFFFFF" }}>
                {currentPage} / {totalPages}
              </span>

              <button
                onClick={() => setPage((p) => Math.min(p + 1, totalPages))}
                disabled={currentPage === totalPages}
                style={{
                  padding: "5px 10px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--bg-card)",
                  border: "1px solid var(--border-subtle)",
                  color: currentPage === totalPages ? "var(--text-muted)" : "var(--text-main)",
                  cursor: currentPage === totalPages ? "not-allowed" : "pointer",
                  display: "flex",
                  alignItems: "center",
                }}
              >
                <ChevronRight size={16} />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
