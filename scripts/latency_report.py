"""Latence par image à partir de l'historique de l'API (temps d'inférence seul)."""
import httpx
import pandas as pd

h = pd.DataFrame(httpx.get("http://127.0.0.1:8000/history", params={"limit": 200}, timeout=30).json())
print(h.latency_ms.describe(percentiles=[.5, .9, .95, .99]).round(0).to_string())
print("\n10 requêtes les plus lentes :")
print(h.sort_values("latency_ms", ascending=False)[["filename", "width", "height", "n_patches", "latency_ms"]]
      .head(10).to_string(index=False))
print("\nLatence par nombre de patchs :")
print(h.groupby(pd.cut(h.n_patches, [0, 10, 25, 50, 100, 300]), observed=True)
        .latency_ms.agg(["count", "median", "max"]).round(0).to_string())
