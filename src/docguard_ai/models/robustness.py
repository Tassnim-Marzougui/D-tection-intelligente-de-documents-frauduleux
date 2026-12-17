"""Robustesse aux transformations de la chaîne réelle (JPEG, perte de résolution)."""
from __future__ import annotations

import cv2
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset

from docguard_ai.models import cnn_kaggle as ck


def jpeg(q):
    def f(rgb):
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return f


def rescale(s):
    def f(rgb):
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return f


class TransformGridDS(Dataset):
    """Comme GridDS, avec une transformation appliquée à l'image entière avant le découpage."""

    def __init__(self, index_csv, root, tf=None, P=224):
        self.d, self.root, self.tf, self.P = pd.read_csv(index_csv), root, tf, P

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        r, P = self.d.iloc[i], self.P
        img = ck.read_rgb(self.root / r.path)
        if self.tf:
            img = self.tf(img)
        img = ck.pad_to(img, P)
        H, W = img.shape[:2]
        ys, xs = list(range(0, H - P + 1, P)), list(range(0, W - P + 1, P))
        if ys[-1] != H - P:
            ys.append(H - P)
        if xs[-1] != W - P:
            xs.append(W - P)
        return torch.stack([ck.to_tensor(img[y:y + P, x:x + P]) for y in ys for x in xs]), int(r.label)


def evaluate_cases(model, index_csv, root, cases: dict, thr, n_pairs=200, seed=0, device="cuda", workers=4):
    from pathlib import Path
    root = Path(root)
    d = pd.read_csv(index_csv)
    keep = pd.Series(d.pair_id.unique()).sample(n_pairs, random_state=seed)
    sub = d[d.pair_id.isin(keep)]
    tmp = Path("/kaggle/working/tmp"); tmp.mkdir(exist_ok=True, parents=True)
    sub.to_csv(tmp / "robust_idx.csv", index=False)
    rows = []
    for name, tf in cases.items():
        s, y = ck.predict_images_grid(model, TransformGridDS(tmp / "robust_idx.csv", root, tf), device, workers)
        s = s["max"]
        rows.append({"cas": name, "auc": roc_auc_score(y, s),
                     "rappel": float((s[y == 1] >= thr).mean()),
                     "faux_positifs": float((s[y == 0] >= thr).mean())})
    return pd.DataFrame(rows)
