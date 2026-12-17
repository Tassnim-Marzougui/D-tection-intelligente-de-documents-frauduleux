"""Export d'un run Kaggle (params, métriques, fichiers, modèle) pour import dans MLflow en local."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib


def export_run(out_root, experiment, run_name, params, metrics, tags=None,
               files=None, history_df=None, model=None):
    d = Path(out_root) / experiment / run_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(
        {"experiment": experiment, "run_name": run_name,
         "params": {k: str(v) for k, v in params.items()},
         "metrics": {k: float(v) for k, v in metrics.items()},
         "tags": tags or {}}, indent=2))
    for f in files or []:
        shutil.copy(f, d / Path(f).name)
    if history_df is not None:
        history_df.to_csv(d / "history.csv", index=False)
    if model is not None:
        joblib.dump(model, d / "model.joblib")
    return d
