"""Flow Prefect : dérive -> (ré)entraînement -> export ONNX -> promotion conditionnelle."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[3]
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27018")
MLFLOW_URI = os.getenv("MLFLOW_URI", "sqlite:///mlflow.db")
REF = ROOT / "export/scam-a/a2_neg3_r50/test_scores_a2_neg3_r50.csv"


def _run(*args):
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


@task(retries=2, retry_delay_seconds=5)
def fetch_recent_scores(limit: int = 500) -> list[float]:
    from pymongo import MongoClient
    col = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)["docguard"]["predictions"]
    return [float(d["score"]) for d in col.find({}, {"score": 1}).sort("created_at", -1).limit(limit)]


@task
def drift_check(recent: list[float], min_n: int = 30, alpha: float = 0.01) -> dict:
    from scipy.stats import ks_2samp
    if len(recent) < min_n:
        return {"enough_data": False, "n": len(recent), "drift": False}
    ref = pd.read_csv(REF)["score_max"].values
    stat, p = ks_2samp(ref, recent)
    return {"enough_data": True, "n": len(recent), "ks": float(stat),
            "p_value": float(p), "drift": bool(p < alpha)}


@task
def retrain(run_name: str) -> bool:
    cmd = os.getenv("RETRAIN_CMD")
    if not cmd:
        get_run_logger().warning(
            "RETRAIN_CMD non défini : l'entraînement GPU se fait sur Kaggle, étape sautée.")
        return False
    subprocess.run(cmd, shell=True, check=True, cwd=ROOT)
    return True


@task
def ensure_onnx(run_name: str):
    if not list((ROOT / "export/onnx").glob(f"*/{run_name}/model.onnx")):
        _run("scripts/export_onnx.py", "--only", run_name)
    _run("scripts/import_mlflow.py")
    _run("scripts/log_onnx_mlflow.py")


@task
def promote(run_name: str, experiment: str = "scam-a", model: str = "docguard-detector",
            margin: float = 0.01) -> str:
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(MLFLOW_URI)
    c = MlflowClient()
    exp = c.get_experiment_by_name(experiment)
    runs = c.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'")
    if not runs:
        raise ValueError(f"run MLflow introuvable : {run_name}")
    new = runs[0]
    champ = c.get_model_version_by_alias(model, "champion")
    if new.info.run_id == champ.run_id:
        return "déjà champion"
    champ_auc = c.get_run(champ.run_id).data.metrics["test_auc"]
    new_auc = new.data.metrics["test_auc"]
    mv = c.create_model_version(model, f"{new.info.artifact_uri}/onnx", new.info.run_id)
    c.set_registered_model_alias(model, "challenger", mv.version)
    if new_auc >= champ_auc + margin:
        c.set_registered_model_alias(model, "champion", mv.version)
        return f"promu champion v{mv.version} (AUC {new_auc:.4f} contre {champ_auc:.4f})"
    return (f"refusé : AUC {new_auc:.4f} < {champ_auc:.4f} + {margin}, "
            f"v{mv.version} reste challenger, le champion est conservé")


@flow(name="docguard-continuous-training")
def ct_flow(candidate_run: str = "a2_neg3_aug_wd_r50", force: bool = False) -> dict:
    log = get_run_logger()
    drift = drift_check(fetch_recent_scores())
    log.info(f"dérive : {drift}")
    if not (drift["drift"] or force):
        return {"action": "aucune", **drift}
    retrain(candidate_run)
    ensure_onnx(candidate_run)
    verdict = promote(candidate_run)
    log.info(verdict)
    return {"action": verdict, **drift}


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--serve" in args:
        ct_flow.serve(name="docguard-ct-hebdo", cron="0 3 * * 0")
    else:
        cand = args[args.index("--candidate") + 1] if "--candidate" in args else "a2_neg3_aug_wd_r50"
        print(ct_flow(candidate_run=cand, force="--force" in args))
