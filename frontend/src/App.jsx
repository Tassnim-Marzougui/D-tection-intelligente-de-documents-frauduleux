import React, { useState, useEffect, useCallback } from "react";
import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import DashboardView from "./components/DashboardView";
import VerificationView from "./components/VerificationView";
import LocalizationView from "./components/LocalizationView";
import ResultsView from "./components/ResultsView";
import HistoryView from "./components/HistoryView";
import SettingsView from "./components/SettingsView";
import { getHealth, getHistory, getMetrics } from "./utils/api";

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [collapsed, setCollapsed] = useState(false);
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [currentResult, setCurrentResult] = useState(null);

  // Load system health, history, and prometheus metrics
  const refreshAllData = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const [hData, histData, mData] = await Promise.all([
        getHealth(),
        getHistory(100),
        getMetrics(),
      ]);
      setHealth(hData);
      if (histData && Array.isArray(histData.items) && histData.items.length > 0) {
        setHistory(histData.items);
      }
      if (mData) {
        setMetrics(mData);
      }
    } catch {
      // ignore
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    // Initial fetch on mount
    let isMounted = true;
    (async () => {
      try {
        const [hData, histData, mData] = await Promise.all([
          getHealth(),
          getHistory(100),
          getMetrics(),
        ]);
        if (!isMounted) return;
        setHealth(hData);
        if (histData && Array.isArray(histData.items) && histData.items.length > 0) {
          setHistory(histData.items);
        }
        if (mData) {
          setMetrics(mData);
        }
      } catch {
        // ignore
      }
    })();

    // Poll system health every 30 seconds
    const interval = setInterval(refreshAllData, 30000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, [refreshAllData]);

  // Handle successful prediction from VerificationView
  const handleAnalysisSuccess = (result) => {
    const enriched = {
      ...result,
      created_at: result.created_at || new Date().toISOString(),
      id: result.id || `REC-${Math.random().toString(36).substring(2, 9).toUpperCase()}`,
    };
    setCurrentResult(enriched);

    // Ensure it immediately populates local history and dashboard charts
    setHistory((prev) => [
      enriched,
      ...prev.filter((p) => p.id !== enriched.id && p.sha256 !== enriched.sha256),
    ]);

    // Also trigger refresh in case MongoDB wrote it
    refreshAllData();

    // Navigate automatically to the analysis report
    setActiveTab("results");
  };

  // Select a historical report for detailed inspection
  const handleSelectReport = (item) => {
    setCurrentResult(item);
  };

  return (
    <div
      style={{
        display: "flex",
        minHeight: "100vh",
        backgroundColor: "var(--bg-main)",
        color: "var(--text-main)",
      }}
    >
      {/* Collapsible SaaS Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        collapsed={collapsed}
        setCollapsed={setCollapsed}
        health={health}
        historyCount={history.length}
      />

      {/* Main Content Area */}
      <div
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          minWidth: 0,
          overflowX: "hidden",
        }}
      >
        {/* Sticky Top Header Bar */}
        <Header
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          health={health}
          onRefreshHistory={refreshAllData}
          isRefreshing={isRefreshing}
        />

        {/* Tab Router Content */}
        <main style={{ flex: 1 }}>
          {activeTab === "dashboard" && (
            <DashboardView
              history={history}
              health={health}
              metrics={metrics}
              onNavigate={setActiveTab}
              onSelectReport={handleSelectReport}
            />
          )}

          {activeTab === "verify" && (
            <VerificationView
              onAnalysisSuccess={handleAnalysisSuccess}
              _health={health}
              currentResult={currentResult}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "localization" && (
            <LocalizationView
              result={currentResult}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "results" && (
            <ResultsView
              result={currentResult}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "history" && (
            <HistoryView
              history={history}
              onSelectReport={handleSelectReport}
              onNavigate={setActiveTab}
              onRefresh={refreshAllData}
              isRefreshing={isRefreshing}
            />
          )}

          {activeTab === "settings" && (
            <SettingsView
              health={health}
            />
          )}
        </main>
      </div>
    </div>
  );
}
