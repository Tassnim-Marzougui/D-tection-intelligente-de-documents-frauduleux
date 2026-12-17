/**
 * DocGuard AI - API Client
 * Wraps FastAPI backend endpoints (/predict, /history, /health, /metrics)
 */

export const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

/**
 * Check backend health and model status
 */
export async function getHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    if (!res.ok) throw new Error(`Health status ${res.status}`);
    return await res.json();
  } catch (err) {
    return {
      status: "unreachable",
      model: "Unknown",
      threshold: 0.583,
      mongo: false,
      error: err.message,
    };
  }
}

/**
 * Fetch analysis history from MongoDB
 * @param {number} limit
 */
export async function getHistory(limit = 100) {
  try {
    const res = await fetch(`${API_BASE}/history?limit=${limit}`, { cache: "no-store" });
    if (!res.ok) {
      if (res.status === 503) return { items: [], mongoAvailable: false };
      throw new Error(`Failed to fetch history (${res.status})`);
    }
    const data = await res.json();
    return { items: Array.isArray(data) ? data : [], mongoAvailable: true };
  } catch (err) {
    return { items: [], mongoAvailable: false, error: err.message };
  }
}

/**
 * Fetch Prometheus runtime metrics from /metrics
 */
export async function getMetrics() {
  try {
    const res = await fetch(`${API_BASE}/metrics`, { cache: "no-store" });
    if (!res.ok) return null;
    const text = await res.text();
    return parsePrometheusMetrics(text);
  } catch {
    return null;
  }
}

/**
 * Parse plain-text Prometheus metrics into structured stats
 */
function parsePrometheusMetrics(text) {
  const result = {
    authenticCount: 0,
    forgedCount: 0,
    predictSecondsSum: 0,
    predictSecondsCount: 0,
    nPatchesSum: 0,
    nPatchesCount: 0,
  };

  const lines = text.split("\n");
  for (const line of lines) {
    if (line.startsWith("#") || !line.trim()) continue;

    if (line.includes('docguard_predictions_total{verdict="authentic"}')) {
      result.authenticCount = parseFloat(line.split(/\s+/)[1]) || 0;
    } else if (line.includes('docguard_predictions_total{verdict="forged"}')) {
      result.forgedCount = parseFloat(line.split(/\s+/)[1]) || 0;
    } else if (line.startsWith("docguard_predict_seconds_sum")) {
      result.predictSecondsSum = parseFloat(line.split(/\s+/)[1]) || 0;
    } else if (line.startsWith("docguard_predict_seconds_count")) {
      result.predictSecondsCount = parseFloat(line.split(/\s+/)[1]) || 0;
    } else if (line.startsWith("docguard_n_patches_sum")) {
      result.nPatchesSum = parseFloat(line.split(/\s+/)[1]) || 0;
    } else if (line.startsWith("docguard_n_patches_count")) {
      result.nPatchesCount = parseFloat(line.split(/\s+/)[1]) || 0;
    }
  }

  return result;
}

/**
 * Send image to /predict
 * @param {File|Blob} file
 * @param {string} filename
 */
export async function predictDocument(file, filename) {
  const formData = new FormData();
  formData.append("file", file, filename || file.name || "document.png");

  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    let detail = `Error ${res.status}`;
    try {
      const json = await res.json();
      detail = json.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  return await res.json();
}
