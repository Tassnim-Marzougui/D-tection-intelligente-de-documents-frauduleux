"""Features classiques (bruit, texture, couleur) pour les modèles ML."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from skimage.feature import hog, local_binary_pattern
from tqdm.auto import tqdm

SIZE, GRID, EPS = 384, 8, 1e-6


def _block_std(a: np.ndarray, grid: int = GRID) -> np.ndarray:
    h, w = a.shape
    bh, bw = h // grid, w // grid
    a = a[: bh * grid, : bw * grid].reshape(grid, bh, grid, bw)
    return a.std(axis=(1, 3)).ravel()


def _stats(prefix: str, b: np.ndarray) -> dict:
    med = np.median(b)
    return {
        f"{prefix}_blk_max": float(b.max()),
        f"{prefix}_blk_min": float(b.min()),
        f"{prefix}_blk_std": float(b.std()),
        f"{prefix}_blk_p90_over_med": float(np.percentile(b, 90) / (med + EPS)),
        f"{prefix}_blk_cv": float(b.std() / (b.mean() + EPS)),
    }


def extract_one(path: str) -> dict:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f: dict = {}

    # --- bruit, pleine résolution ---
    res = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    f["res_std"] = float(res.std())
    f["res_mad"] = float(np.abs(res).mean())
    f["res_kurt"] = float(kurtosis(res[::2, ::2], axis=None))
    f.update(_stats("res", _block_std(res)))

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    f["lap_var"] = float(lap.var())
    f.update(_stats("lap", _block_std(lap)))

    # --- version 384 : couleur, texture, gradients ---
    small = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    for c, name in enumerate("bgr"):
        h, _ = np.histogram(small[..., c], bins=16, range=(0, 256), density=True)
        f.update({f"hist_{name}_{i}": float(v) for i, v in enumerate(h)})

    lbp = local_binary_pattern(g, 8, 1, "uniform")
    h, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    f.update({f"lbp_{i}": float(v) for i, v in enumerate(h)})

    hv = hog(g, orientations=9, pixels_per_cell=(96, 96), cells_per_block=(1, 1))
    f.update({f"hog_{i}": float(v) for i, v in enumerate(hv)})

    f["edge_density"] = float((cv2.Canny(g, 100, 200) > 0).mean())
    return f


def extract_all(df: pd.DataFrame, root, workers: int = 4) -> pd.DataFrame:
    root = Path(root)
    paths = [str(root / p) for p in df.path]
    with ThreadPoolExecutor(workers) as ex:
        feats = list(tqdm(ex.map(extract_one, paths), total=len(paths), desc="features"))
    out = pd.DataFrame(feats)
    out.insert(0, "sample_id", df.sample_id.values)
    return out
