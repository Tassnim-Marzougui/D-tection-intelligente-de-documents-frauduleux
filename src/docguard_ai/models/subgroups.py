"""AUC par sous-groupe avec intervalle bootstrap par paire."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _auc(sf, sa):
    return roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(sa))], np.r_[sf, sa])


def subgroup_table(scores_csv, index_csv, thr, score_col="score_max",
                   min_pairs=30, n_boot=300, seed=0) -> pd.DataFrame:
    sc, ix = pd.read_csv(scores_csv), pd.read_csv(index_csv)
    meta = ix[ix.label == 1][["pair_id", "doc_type", "source_dataset", "language",
                              "tamper_area_ratio", "width", "height"]].set_index("pair_id")
    f = sc[sc.label == 1].set_index("pair_id")[score_col].rename("sf")
    a = sc[sc.label == 0].set_index("pair_id")[score_col].rename("sa")
    d = meta.join(f).join(a).dropna().reset_index()
    d["tamper_size"] = pd.qcut(d.tamper_area_ratio, 4, labels=["Q1 (plus petite)", "Q2", "Q3", "Q4 (plus grande)"])
    d["resolution"] = pd.qcut(d.width * d.height / 1e6, 3, labels=["basse", "moyenne", "haute"])
    d["lang_group"] = np.where(d.language.isin(["en", "id"]), d.language, "autres")
    rng = np.random.default_rng(seed)

    def row(name, s):
        sf, sa = s.sf.values, s.sa.values
        boots = [_auc(sf[i], sa[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(n_boot))]
        return {"groupe": name, "n_paires": len(s), "auc": _auc(sf, sa),
                "ic95_bas": np.percentile(boots, 2.5), "ic95_haut": np.percentile(boots, 97.5),
                "rappel": float((sf >= thr).mean()), "faux_positifs": float((sa >= thr).mean()),
                "surface_mediane_%": float(s.tamper_area_ratio.median() * 100)}

    rows = [row("tout", d)]
    for col in ["doc_type", "source_dataset", "lang_group", "tamper_size", "resolution"]:
        for v, s in d.groupby(col, observed=True):
            if len(s) >= min_pairs:
                rows.append(row(f"{col}={v}", s))
    return pd.DataFrame(rows)


def plot_subgroups(tab: pd.DataFrame, out_path):
    t = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(t) + 1))
    ax.errorbar(t.auc, range(len(t)), xerr=[t.auc - t.ic95_bas, t.ic95_haut - t.auc], fmt="o", capsize=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(t.groupe, t.n_paires)], fontsize=8)
    ax.axvline(0.5, ls="--", c="k", lw=0.8)
    ax.axvline(float(tab.auc.iloc[0]), ls=":", c="C1")
    ax.set_xlabel("AUC par image (IC 95 % bootstrap par paire)")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
