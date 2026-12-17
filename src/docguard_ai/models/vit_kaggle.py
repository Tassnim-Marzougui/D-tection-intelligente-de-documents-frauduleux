"""ViT fine-tuné sur les mêmes patchs que le champion ResNet50 (même protocole, même seed)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from docguard_ai.models import cnn_kaggle as ck
from docguard_ai.vision import patch_variants as pv

DEFAULT_CFG = dict(name="vit_s16_neg3", arch="vit_small_patch16_224", epochs=8, freeze=1, patience=3,
                   lr_head=1e-3, lr_body=5e-5, wd=1e-4, n_neg=3, aug=False, seed=42, batch=64, drop=0.1)


def best_f1_threshold(y, s) -> float:
    """Seuil maximisant le F1 (à appeler sur la validation uniquement)."""
    y, s = np.asarray(y), np.asarray(s)
    grid = np.unique(s)
    return float(grid[int(np.argmax([f1_score(y, s >= g) for g in grid]))])


def build_model(arch: str, pretrained: bool = True, drop: float = 0.1):
    import timm  # import tardif : les tests locaux n'ont pas besoin de timm
    return timm.create_model(arch, pretrained=pretrained, num_classes=1, drop_rate=drop)


def predict_max(model, index_csv, root, device, workers=4):
    s, y = ck.predict_images_grid(model, ck.GridDS(index_csv, root, 224, 224), device, workers)
    return np.asarray(s["max"]), np.asarray(y)


def scores_frame(index_csv, y, s) -> pd.DataFrame:
    """Scores par image avec pair_id, même format que test_scores_a2_neg3_r50.csv."""
    d = pd.read_csv(index_csv)
    if len(d) != len(y) or not (d.label.values == np.asarray(y)).all():
        raise ValueError("l'ordre des prédictions ne correspond pas à l'index : pair_id non fiable")
    return pd.DataFrame({"pair_id": d.pair_id.values, "label": np.asarray(y), "score_max": np.asarray(s)})


def train_vit(cfg: dict, data_root, cache, export, device="cuda", workers=4) -> dict:
    c = {**DEFAULT_CFG, **cfg}
    cache, export = Path(cache), Path(export)
    idx_train, idx_val, idx_test = (cache / f"index_{k}.csv" for k in ("train", "val", "test"))
    out = export / "scam-b" / c["name"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(c["seed"]); np.random.seed(c["seed"])

    model = build_model(c["arch"], True, c["drop"]).to(device)
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": head, "lr": c["lr_head"]}, {"params": body, "lr": c["lr_body"]}],
                            weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()

    train_ds = pv.make_patch_ds(n_neg=c["n_neg"], aug=c["aug"])(idx_train, data_root, 224, True, c["seed"])
    best, best_ep, bad, t0, hist = -1.0, 0, 0, time.time(), []
    for ep in range(c["epochs"]):
        train_ds.epoch = ep
        for p in body:
            p.requires_grad_(ep >= c["freeze"])
        dl = DataLoader(train_ds, batch_size=c["batch"], shuffle=True, num_workers=workers, drop_last=True)
        model.train(); tot = 0.0
        for x, t in dl:
            x, t = x.to(device), t.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = lossf(model(x).squeeze(1).float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        sv, yv = predict_max(model, idx_val, data_root, device, workers)
        auc = float(roc_auc_score(yv, sv))
        hist.append({"epoch": ep, "train_loss": tot / len(dl), "val_image_auc": auc})
        print(f"epoch {ep}  loss {tot / len(dl):.4f}  val_image_auc {auc:.4f}")
        if auc > best:
            best, best_ep, bad = auc, ep, 0
            torch.save(model.state_dict(), out / f"{c['name']}.pt")
        else:
            bad += 1
            if bad >= c["patience"]:
                break

    model.load_state_dict(torch.load(out / f"{c['name']}.pt", map_location=device)); model.eval()
    sv, yv = predict_max(model, idx_val, data_root, device, workers)
    thr = best_f1_threshold(yv, sv)
    st, yt = predict_max(model, idx_test, data_root, device, workers)
    m = {"val_image_auc_max": float(best), "test_auc": float(roc_auc_score(yt, st)),
         "test_accuracy": float(accuracy_score(yt, st >= thr)), "test_f1": float(f1_score(yt, st >= thr)),
         "threshold": thr, "best_epoch": best_ep, "train_seconds": time.time() - t0}
    scores_frame(idx_test, yt, st).to_csv(out / f"test_scores_{c['name']}.csv", index=False)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    params = {"mode": "patch", "model": c["arch"], "n_neg": c["n_neg"], "aug": c["aug"],
              "wd": c["wd"], "seed": c["seed"], "lr_head": c["lr_head"], "lr_body": c["lr_body"]}
    (out / "run.json").write_text(json.dumps({"experiment": "scam-b", "run_name": c["name"],
                                              "params": params, "metrics": m, "tags": {}}, indent=2))
    return {"model": model, "metrics": m, "out": out, "cfg": c}
