"""Rapport de dérive : référence = jeu de test, courant = dernières prédictions de l'API.

Usage :
  python scripts/drift_report.py                 # 200 dernières prédictions
  python scripts/drift_report.py --limit 40      # seulement les 40 dernières
  python scripts/drift_report.py --api https://mon-api.example.com

Sortie : reports/drift_summary.csv, reports/drift.json, reports/drift_scores.png
et, dans GitHub Actions, la variable de sortie `drift_detected` (true/false).
"""
import argparse
import json
import os
from pathlib import Path

import httpx
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from docguard_ai.monitoring.drift import drift_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--api", default="http://127.0.0.1:8000")
ap.add_argument("--limit", type=int, default=200)
ap.add_argument("--min-n", type=int, default=30)
ap.add_argument("--out", default="reports")
a = ap.parse_args()


def set_output(drift: bool) -> None:
    """Signale le résultat au workflow GitHub Actions (étape `Retrain if drift`)."""
    val = str(drift).lower()
    print(f"drift_detected={val}")
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"drift_detected={val}\n")


def detect_drift(tab: pd.DataFrame) -> bool:
    """Dérive sur le score uniquement (évite les faux positifs sur width/height).

    Adapte selon les colonnes réelles de drift_table (voir le print du tableau).
    """
    t = tab
    for col in ("feature", "variable", "name"):
        if col in tab.columns:
            t = tab[tab[col] == "score"]
            break
    if "drift" in t.columns:
        return bool(t["drift"].any())
    if "p_value" in t.columns:
        return bool((t["p_value"] < 0.05).any())
    if "psi" in t.columns:
        return bool((t["psi"] > 0.2).any())
    return False


# ---------------------------------------------------------------- référence : jeu de test
ref = pd.read_csv("export/scam-a/a2_neg3_r50/test_scores_a2_neg3_r50.csv")
idx = pd.read_csv("cache/index_test.csv")[["sample_id", "width", "height"]]
ref = (ref.merge(idx, on="sample_id", how="left")
          .rename(columns={"score_max": "score"})[["score", "width", "height"]].dropna())

# ---------------------------------------------------------------- courant : historique de l'API
hist = httpx.get(f"{a.api}/history", params={"limit": a.limit}, timeout=30).json()
cur = pd.DataFrame(hist)[["score", "width", "height"]] if hist else pd.DataFrame()
if len(cur) < a.min_n:
    set_output(False)
    print(f"{len(cur)} prédictions seulement (minimum {a.min_n}) : pas assez de trafic, on ne conclut pas.")
    raise SystemExit(0)

# ---------------------------------------------------------------- tests statistiques
tab = drift_table(ref, cur, ["score", "width", "height"])
print(tab.round(4).to_string(index=False))

out = Path(a.out)
out.mkdir(exist_ok=True)
tab.to_csv(out / "drift_summary.csv", index=False)
(out / "drift.json").write_text(json.dumps(tab.to_dict("records"), indent=2))

drift_detected = detect_drift(tab)
set_output(drift_detected)

# ---------------------------------------------------------------- graphique
thr = httpx.get(f"{a.api}/health", timeout=30).json().get("threshold", 0.5)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(ref["score"], bins=20, range=(0, 1), density=True, alpha=0.5, label=f"référence (test, n={len(ref)})")
ax.hist(cur["score"], bins=20, range=(0, 1), density=True, alpha=0.5, label=f"courant (n={len(cur)})")
ax.axvline(thr, color="k", ls="--", lw=1, label=f"seuil {thr:.3f}")
ax.set_xlabel("score d'image")
ax.set_ylabel("densité")
ax.set_title("Dérive de la distribution des scores")
ax.legend()
fig.savefig(out / "drift_scores.png", dpi=120, bbox_inches="tight")

print(f"\nscore moyen : référence {ref['score'].mean():.3f}, courant {cur['score'].mean():.3f} | "
      f"part au-dessus du seuil : référence {(ref['score'] >= thr).mean():.2f}, "
      f"courant {(cur['score'] >= thr).mean():.2f}")
print("Graphique :", out / "drift_scores.png")
print("Tableau   :", out / "drift_summary.csv")
