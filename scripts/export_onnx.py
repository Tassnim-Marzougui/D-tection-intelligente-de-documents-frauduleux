"""Exporte TOUS les modèles déjà entraînés en ONNX (aucun entraînement).

export/scam-a/*  -> ResNet50 (patchs 224, ou image entière pour a1)
export/scam-b/*  -> ViT (timm)
export/scam-ml/* -> scikit-learn / XGBoost (features tabulaires)

Sortie : export/onnx/<experiment>/<run>/model.onnx + model_config.json
         export/onnx/onnx_summary.csv
"""
import argparse
import json
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

TORCH_TOL = 5e-3


# ---------------------------------------------------------------- PyTorch
def build_resnet50(single_linear=False):
    from torchvision.models import resnet50
    m = resnet50(weights=None)
    m.fc = (torch.nn.Linear(2048, 1) if single_linear
            else torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(2048, 1)))
    return m


def build_timm(arch):
    import timm
    return timm.create_model(arch, pretrained=False, num_classes=1)


def load_torch(run: Path, name: str, rj: dict):
    arch = rj["params"].get("model", "resnet50")
    state = torch.load(run / f"{name}.pt", map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if arch == "resnet50":
        for single in (False, True):          # tête Dropout+Linear, sinon Linear seule
            m = build_resnet50(single)
            try:
                m.load_state_dict(state)
                return m.eval(), arch
            except RuntimeError:
                continue
        raise RuntimeError("state_dict incompatible avec ResNet50 (tête Dropout+Linear ou Linear)")
    m = build_timm(arch)
    m.load_state_dict(state)
    return m.eval(), arch


def input_size(name: str, rj: dict) -> int:
    p = rj["params"]
    for k in ("img_size", "size", "image_size", "resize"):
        if k in p:
            try:
                return int(p[k])
            except (TypeError, ValueError):
                pass
    return 384 if "384" in name else 224


def export_torch(model, out: Path, size: int, opset=17):
    torch.onnx.export(model, torch.randn(2, 3, size, size), str(out),
                      input_names=["input"], output_names=["logit"],
                      dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
                      opset_version=opset, do_constant_folding=True, dynamo=False)


def parity_torch(model, onnx_path: Path, size: int) -> float:
    import onnxruntime as ort
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
        None, {"input": x.numpy()})[0]
    return float(np.abs(ref - got).max())


# ---------------------------------------------------------------- scikit-learn / XGBoost
def register_xgboost():
    try:
        from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
            convert_xgboost,
        )
        from skl2onnx import update_registered_converter
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes,
        )
        from xgboost import XGBClassifier
        update_registered_converter(
            XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes,
            convert_xgboost, options={"nocl": [True, False], "zipmap": [True, False, "columns"]})
    except ImportError:
        pass


def n_features_of(model, fallback_csv: Path):
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "steps") and hasattr(model.steps[0][1], "n_features_in_"):
        return int(model.steps[0][1].n_features_in_)
    if fallback_csv.exists():
        d = pd.read_csv(fallback_csv, nrows=5).select_dtypes("number")
        return d.shape[1]
    raise RuntimeError("nombre de features introuvable")


def export_sklearn(run: Path, out: Path, features_csv: Path):
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    register_xgboost()
    model = joblib.load(run / "model.joblib")
    if isinstance(model, dict):                       # au cas où le joblib serait un dict
        model = model.get("model") or model.get("pipeline") or next(iter(model.values()))
    n = n_features_of(model, features_csv)
    onx = convert_sklearn(model, initial_types=[("features", FloatTensorType([None, n]))],
                          options={"zipmap": False}, target_opset=17)
    out.write_bytes(onx.SerializeToString())

    # parité sur données aléatoires : accord des classes + écart des probabilités
    x = np.random.default_rng(0).normal(size=(256, n)).astype(np.float32)
    outs = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"features": x})
    agree = float((outs[0].ravel() == model.predict(x)).mean())
    pdiff = float("nan")
    if hasattr(model, "predict_proba") and len(outs) > 1:
        pdiff = float(np.abs(outs[1] - model.predict_proba(x)).max())
    return n, agree, pdiff


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export")
    ap.add_argument("--out", default="export/onnx")
    ap.add_argument("--features", default="data/features/features.csv")
    ap.add_argument("--only", nargs="*", help="noms de runs à exporter (par défaut : tous)")
    a = ap.parse_args()

    root, out_root = Path(a.export), Path(a.out)
    rows = []
    for f in sorted(root.glob("*/*/run.json")):
        run = f.parent
        rj = json.loads(f.read_text(encoding="utf-8"))
        exp, name = rj["experiment"], rj["run_name"]
        if a.only and name not in a.only:
            continue
        out = out_root / exp / name
        out.mkdir(parents=True, exist_ok=True)
        row = {"experiment": exp, "run": name, "status": "OK", "detail": ""}
        try:
            thr = rj["metrics"].get("threshold")
            if exp == "scam-ml":
                n, agree, pdiff = export_sklearn(run, out / "model.onnx", Path(a.features))
                cfg = {"model": name, "kind": "tabular", "n_features": n, "threshold": thr}
                row["detail"] = f"{n} features, accord classes {agree:.3f}, ecart proba max {pdiff:.2e}"
                if agree < 0.99:
                    row["status"] = "WARN"
            else:
                model, arch = load_torch(run, name, rj)
                size = input_size(name, rj)
                export_torch(model, out / "model.onnx", size)
                diff = parity_torch(model, out / "model.onnx", size)
                kind = "whole" if "whole" in name else "patch"
                cfg = {"model": name, "arch": arch, "kind": kind, "input_size": size,
                       "aggregation": "max" if kind == "patch" else None, "threshold": thr}
                row["detail"] = f"{arch}, entree {size}x{size}, ecart max {diff:.2e}"
                if diff >= TORCH_TOL:
                    row["status"] = "WARN"
            cfg["test_auc"] = rj["metrics"].get("test_auc", rj["metrics"].get("test_roc_auc"))
            (out / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            row["size_mb"] = round((out / "model.onnx").stat().st_size / 1e6, 1)
        except Exception as e:
            row["status"] = "ECHEC"
            row["detail"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
        print(f"[{row['status']:5s}] {exp}/{name} : {row['detail']}")

    out_root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "onnx_summary.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
