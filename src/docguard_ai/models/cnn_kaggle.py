"""ResNet50 (transfer learning) : image entière (A1) ou patchs pleine résolution (A2)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

from docguard_ai.tracking.kaggle_export import export_run

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ utilitaires
def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def read_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def pad_to(img: np.ndarray, P: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h >= P and w >= P:
        return img
    return cv2.copyMakeBorder(img, 0, max(0, P - h), 0, max(0, P - w),
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def patch_origin(rng, bbox, W: int, H: int, P: int):
    """Coin haut-gauche d'un patch PxP contenant un point tiré dans la bbox."""
    x1, y1, x2, y2 = bbox
    cx, cy = int(rng.integers(x1, x2 + 1)), int(rng.integers(y1, y2 + 1))
    ox = int(np.clip(cx - P // 2, 0, max(0, W - P)))
    oy = int(np.clip(cy - P // 2, 0, max(0, H - P)))
    return ox, oy


# ------------------------------------------------------------------ datasets
class WholeDS(Dataset):
    """A1 : image entière depuis le cache (N,S,S,3)."""

    def __init__(self, split, cache_dir, size):
        self.X = np.load(Path(cache_dir) / f"X_{split}_{size}.npy", mmap_mode="r")
        self.y = np.load(Path(cache_dir) / f"y_{split}.npy")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return to_tensor(np.asarray(self.X[i])), torch.tensor(float(self.y[i]))


class PatchDS(Dataset):
    """A2 : 2 items par paire = positif (falsifié) + négatif (authentique, 50 % même endroit)."""

    def __init__(self, index_csv, root, P=224, train=True, seed=42):
        d = pd.read_csv(index_csv)
        self.d = d[d.label == 1].reset_index(drop=True)
        self.root, self.P, self.train, self.seed, self.epoch = Path(root), P, train, seed, 0

    def __len__(self):
        return 2 * len(self.d)

    def __getitem__(self, i):
        r = self.d.iloc[i // 2]
        pos = i % 2 == 0
        rng = np.random.default_rng([self.seed, self.epoch if self.train else 0, i])
        W, H = int(r.width), int(r.height)
        ox, oy = patch_origin(rng, (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2), W, H, self.P)
        if not pos and rng.random() < 0.5:   # négatif "facile" : ailleurs dans l'authentique
            ox = int(rng.integers(0, max(1, W - self.P + 1)))
            oy = int(rng.integers(0, max(1, H - self.P + 1)))
        img = pad_to(read_rgb(self.root / (r.path if pos else r.counterpart_path)), self.P)
        return to_tensor(img[oy:oy + self.P, ox:ox + self.P]), torch.tensor(1.0 if pos else 0.0)


class GridDS(Dataset):
    """Inférence A2 : toute l'image découpée en grille de patchs."""

    def __init__(self, index_csv, root, P=224, stride=224):
        self.d, self.root, self.P, self.s = pd.read_csv(index_csv), Path(root), P, stride

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        r = self.d.iloc[i]
        img = pad_to(read_rgb(self.root / r.path), self.P)
        H, W = img.shape[:2]
        ys, xs = list(range(0, H - self.P + 1, self.s)), list(range(0, W - self.P + 1, self.s))
        if ys[-1] != H - self.P:
            ys.append(H - self.P)
        if xs[-1] != W - self.P:
            xs.append(W - self.P)
        return torch.stack([to_tensor(img[y:y + self.P, x:x + self.P]) for y in ys for x in xs]), int(r.label)


# ------------------------------------------------------------------ modèle
def set_trainable(m, flag: bool):
    for n, p in m.named_parameters():
        if not n.startswith("fc."):
            p.requires_grad = flag


def build_model(freeze_backbone: bool):
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))
    set_trainable(m, not freeze_backbone)
    return m


def _train_mode(m, frozen: bool):
    m.train()
    if frozen:  # backbone gelé : on fige aussi les statistiques BatchNorm
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()


# ------------------------------------------------------------------ prédiction
@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            z = model(x.to(device, non_blocking=True)).squeeze(1)
        ps.append(torch.sigmoid(z.float()).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def predict_images_grid(model, ds, device, workers, topk=3):
    model.eval()
    loader = DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers)
    smax, stopk, ys = [], [], []
    for patches, y in loader:
        probs = []
        for i in range(0, len(patches), 64):
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                z = model(patches[i:i + 64].to(device)).squeeze(1)
            probs.append(torch.sigmoid(z.float()).cpu())
        p = torch.cat(probs).numpy()
        smax.append(p.max())
        stopk.append(np.sort(p)[-topk:].mean())
        ys.append(int(y))
    return {"max": np.array(smax), f"top{topk}": np.array(stopk)}, np.array(ys)


# ------------------------------------------------------------------ entraînement
def train(model, train_ds, val_ds, cfg, device):
    g = torch.Generator().manual_seed(cfg["seed"])
    tl = DataLoader(train_ds, batch_size=cfg["bs"], shuffle=True, num_workers=cfg["workers"],
                    pin_memory=device == "cuda", drop_last=True, generator=g)
    vl = DataLoader(val_ds, batch_size=cfg["bs"] * 2, shuffle=False, num_workers=cfg["workers"])
    head = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    back = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": back, "lr": cfg["lr_backbone"]},
                             {"params": head, "lr": cfg["lr_head"]}], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    crit = nn.BCEWithLogitsLoss()

    hist, best, best_state, bad = [], -1.0, None, 0
    for ep in range(cfg["epochs"]):
        frozen = ep < cfg["freeze_epochs"]
        set_trainable(model, not frozen)
        _train_mode(model, frozen)
        if hasattr(train_ds, "epoch"):
            train_ds.epoch = ep
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = crit(model(x).squeeze(1).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()

        p, yv = predict_loader(model, vl, device)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        vloss = float(-(yv * np.log(pc) + (1 - yv) * np.log(1 - pc)).mean())
        vauc, vacc = roc_auc_score(yv, p), accuracy_score(yv, p >= 0.5)
        hist.append(dict(epoch=ep + 1, train_loss=tot / n, val_loss=vloss, val_auc=vauc,
                         val_acc=vacc, backbone_frozen=frozen, seconds=time.time() - t0))
        print(f"ep {ep+1:02d}/{cfg['epochs']} {'[gelé]' if frozen else '      '} "
              f"train {tot/n:.4f} | val loss {vloss:.4f} auc {vauc:.4f} acc {vacc:.4f} "
              f"| {time.time()-t0:.0f}s")
        if vauc > best:
            best, bad = vauc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"] and not frozen:
                print("arrêt anticipé")
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def best_threshold(y, s) -> float:
    ts = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(ts[int(np.argmax([accuracy_score(y, s >= t) for t in ts]))])


def _metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    return {"auc": roc_auc_score(y, s), "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


# ------------------------------------------------------------------ run complet
def run_experiment(cfg, data_root, cache_dir, export_root, fig_dir, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    cache_dir, fig_dir = Path(cache_dir), Path(fig_dir)
    idx = {s: cache_dir / f"index_{s}.csv" for s in ("train", "val", "test")}
    P = cfg.get("patch", 224)

    if cfg["mode"] == "patch":
        tr = PatchDS(idx["train"], data_root, P, True, cfg["seed"])
        va = PatchDS(idx["val"], data_root, P, False, cfg["seed"])
    else:
        tr, va = WholeDS("train", cache_dir, cfg["img_size"]), WholeDS("val", cache_dir, cfg["img_size"])

    model = build_model(cfg["freeze_epochs"] > 0).to(device)
    t0 = time.time()
    model, hist = train(model, tr, va, cfg, device)
    train_s = time.time() - t0

    def image_scores(split):
        if cfg["mode"] == "patch":
            return predict_images_grid(model, GridDS(idx[split], data_root, P, cfg.get("stride", P)),
                                       device, cfg["workers"])
        dl = DataLoader(WholeDS(split, cache_dir, cfg["img_size"]), batch_size=cfg["bs"] * 2,
                        num_workers=cfg["workers"])
        p, y = predict_loader(model, dl, device)
        return {"max": p}, y

    sv, yv = image_scores("val")
    st, yt = image_scores("test")
    prim = "max"
    thr = best_threshold(yv, sv[prim])
    mt = _metrics(yt, st[prim], thr)

    b = hist.loc[hist.val_auc.idxmax()]
    metrics = {f"test_{k}": v for k, v in mt.items()}
    metrics.update({f"test_auc_{k}": roc_auc_score(yt, v) for k, v in st.items()})
    metrics.update({f"val_image_auc_{k}": roc_auc_score(yv, v) for k, v in sv.items()})
    metrics.update(best_epoch=int(b.epoch), best_val_auc_input_level=float(b.val_auc),
                   threshold=thr, train_seconds=train_s)

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train"); ax[0].plot(hist.epoch, hist.val_loss, label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.val_auc); ax[1].axhline(0.5, ls="--", c="k"); ax[1].set_title("AUC val (patch/entrée)")
    fpr, tpr, _ = roc_curve(yt, st[prim])
    ax[2].plot(fpr, tpr); ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_title(f"ROC test image : {mt['auc']:.3f}")
    fig_path = fig_dir / f"curves_{cfg['name']}.png"
    fig.savefig(fig_path, dpi=110, bbox_inches="tight"); plt.show()

    tmp = Path("/kaggle/working/tmp"); tmp.mkdir(exist_ok=True, parents=True)
    wpath = tmp / f"{cfg['name']}.pt"
    torch.save(model.state_dict(), wpath)
    sc = pd.read_csv(idx["test"])[["sample_id", "pair_id", "label", "group_id"]].copy()
    for k, v in st.items():
        sc[f"score_{k}"] = v
    spath = tmp / f"test_scores_{cfg['name']}.csv"
    sc.to_csv(spath, index=False)

    params = {**cfg, "arch": "resnet50", "weights": "IMAGENET1K_V2", "device": device,
              "torch": torch.__version__, "dataset": "AIForge-Doc-v2.0",
              "n_train_items": len(tr), "n_val_items": len(va),
              "n_params": sum(p.numel() for p in model.parameters())}
    if cfg.get("export", True):
        export_run(export_root, cfg["experiment"], cfg["name"], params, metrics,
                   tags={"approach": cfg["mode"], "framework": "pytorch"},
                   files=[wpath, fig_path, spath], history_df=hist)

    print(f"\n=== {cfg['name']} ===")
    print(f"test AUC (image) : {mt['auc']:.4f} | acc {mt['accuracy']:.4f} | f1 {mt['f1']:.4f} "
          f"| rappel {mt['recall']:.4f} | précision {mt['precision']:.4f} | seuil {thr:.3f}")
    print("AUC test par agrégation :", {k: round(roc_auc_score(yt, v), 4) for k, v in st.items()})
    print("matrice (tn fp fn tp) :", mt["tn"], mt["fp"], mt["fn"], mt["tp"])
    return {"metrics": metrics, "history": hist, "model": model}
