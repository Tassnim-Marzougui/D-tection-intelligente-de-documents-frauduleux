"""Attache export/onnx/<exp>/<run>/ au run MLflow correspondant (dossier artifacts 'onnx')."""
import argparse
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", default="export/onnx")
ap.add_argument("--uri", default="sqlite:///mlflow.db")
a = ap.parse_args()

mlflow.set_tracking_uri(a.uri)
c = MlflowClient()
for d in sorted(Path(a.onnx).glob("*/*/model.onnx")):
    exp_name, run_name = d.parent.parent.name, d.parent.name
    exp = c.get_experiment_by_name(exp_name)
    runs = c.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'") if exp else []
    if not runs:
        print("run MLflow introuvable (lance import_mlflow.py) :", exp_name, run_name)
        continue
    rid = runs[0].info.run_id
    if [x.path for x in c.list_artifacts(rid, "onnx")]:
        print("déjà attaché :", run_name)
        continue
    c.log_artifacts(rid, str(d.parent), artifact_path="onnx")
    print("attaché :", exp_name, "/", run_name)
