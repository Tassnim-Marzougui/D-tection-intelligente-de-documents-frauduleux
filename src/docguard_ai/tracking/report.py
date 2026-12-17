"""Génère docs/experiments.md à partir des runs exportés (run.json)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SECTIONS = {
    "scam-ml": ["cv_accuracy_mean", "cv_roc_auc_mean", "test_accuracy", "test_f1", "test_roc_auc"],
    "scam-a": ["p_mode", "p_n_neg", "p_aug", "p_wd", "val_image_auc_max",
               "test_auc", "test_accuracy", "test_f1", "best_epoch", "train_seconds"],
    "scam-b": ["p_mode", "val_image_auc_max", "test_auc", "test_accuracy", "test_f1"],
}


def collect(export_root) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(export_root).glob("*/*/run.json")):
        r = json.loads(f.read_text())
        rows.append({"experiment": r["experiment"], "run": r["run_name"],
                     **{f"p_{k}": v for k, v in r["params"].items()}, **r["metrics"]})
    df = pd.DataFrame(rows)
    if "p_mode" in df.columns:                    # valeurs par défaut des premiers runs
        patch = df["p_mode"] == "patch"
        for col, default in (("p_n_neg", "1"), ("p_aug", "False")):
            if col not in df.columns:
                df[col] = None
            df.loc[patch & df[col].isna(), col] = default
    return df


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.4f}"
    return str(v)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in r) + " |")
    return "\n".join(lines)


def build(export_root, out_md) -> Path:
    df = collect(export_root)
    lines = ["# Journal d'expériences", "",
             f"Généré automatiquement depuis `export/` ({len(df)} runs). Ne pas éditer à la main.", ""]
    if not df.empty:
        for exp, cols in SECTIONS.items():
            sub = df[df["experiment"] == exp]
            if sub.empty:
                continue
            cols = ["run"] + [c for c in cols if c in sub.columns]
            lines += [f"## {exp}", "", _md(sub[cols]), ""]
    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
