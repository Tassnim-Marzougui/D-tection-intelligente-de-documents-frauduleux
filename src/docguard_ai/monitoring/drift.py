"""Dérive des scores et des entrées : test de Kolmogorov-Smirnov et PSI."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_ALERT = 0.2      # règle usuelle : PSI supérieur à 0,2 = changement notable
KS_ALPHA = 0.01
MIN_N_PSI = 200      # en dessous, le PSI est trop bruité : seul le KS décide


def psi(ref, cur, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    enough = len(cur) >= MIN_N_PSI
    for c in cols:
        ks = ks_2samp(ref[c], cur[c])
        p = psi(ref[c], cur[c])
        rows.append({"feature": c, "n_ref": len(ref), "n_cur": len(cur), "ks": float(ks.statistic),
                     "p_value": float(ks.pvalue), "psi": p,
                     "drift": bool(ks.pvalue < KS_ALPHA and (p > PSI_ALERT or not enough))})
    return pd.DataFrame(rows)
