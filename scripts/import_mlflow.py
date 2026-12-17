"""Importe les runs exportés (run.json) dans MLflow. Idempotent."""
import argparse
import json
import math
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

LIGHT = {".csv", ".json", ".png", ".md"}


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export")
    ap.add_argument("--uri", default="sqlite:///mlflow.db")
    ap.add_argument("--with-weights", action="store_true")
    a = ap.parse_args()
    mlflow.set_tracking_uri(a.uri)
    client = MlflowClient()

    for f in sorted(Path(a.export).glob("*/*/run.json")):
        if "onnx" in f.parts:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        mlflow.set_experiment(r["experiment"])
        exp = client.get_experiment_by_name(r["experiment"])
        if client.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{r['run_name']}'"):
            print("déjà importé :", r["run_name"])
            continue
        with mlflow.start_run(run_name=r["run_name"]):
            mlflow.log_params({k: str(v) for k, v in r["params"].items()})
            mlflow.log_metrics({k: float(v) for k, v in r["metrics"].items() if num(v)})
            mlflow.set_tags({**{k: str(v) for k, v in (r.get("tags") or {}).items()}, "source": "kaggle_export"})
            h = f.parent / "history.csv"
            if h.exists():
                df = pd.read_csv(h)
                for step, row in df.iterrows():
                    mlflow.log_metrics({f"epoch_{c}": float(v) for c, v in row.items() if num(v)}, step=step)
            for p in sorted(f.parent.iterdir()):
                if p.is_file() and (p.suffix in LIGHT or (a.with_weights and p.suffix in {".pt", ".joblib"})):
                    mlflow.log_artifact(str(p))
        print("importé :", r["experiment"], "/", r["run_name"])


if __name__ == "__main__":
    main()
