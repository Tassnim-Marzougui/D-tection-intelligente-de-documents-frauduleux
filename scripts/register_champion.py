import argparse

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

ap = argparse.ArgumentParser()
ap.add_argument("--run-name", default="a2_neg3_r50")
ap.add_argument("--experiment", default="scam-a")
ap.add_argument("--onnx-dir", default="export/onnx/scam-a/a2_neg3_r50")
ap.add_argument("--model-name", default="docguard-detector")
ap.add_argument("--uri", default="sqlite:///mlflow.db")
a = ap.parse_args()

mlflow.set_tracking_uri(a.uri)
c = MlflowClient()
exp = c.get_experiment_by_name(a.experiment)
runs = c.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{a.run_name}'")
if not runs:
    raise SystemExit("run introuvable : lance d'abord import_mlflow.py")
run = runs[0]
c.log_artifacts(run.info.run_id, a.onnx_dir, artifact_path="onnx")
try:
    c.create_registered_model(a.model_name)
except MlflowException:
    pass                                   # existe déjà
mv = c.create_model_version(a.model_name, f"{run.info.artifact_uri}/onnx", run.info.run_id)
c.set_registered_model_alias(a.model_name, "champion", mv.version)
print(f"{a.model_name} v{mv.version} -> alias 'champion' (run {run.info.run_id[:8]})")
