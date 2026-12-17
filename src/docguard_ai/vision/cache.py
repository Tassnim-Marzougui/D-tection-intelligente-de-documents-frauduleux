"""Cache uint8 (N,S,S,3) par split, + masques redimensionnés pour l'évaluation Grad-CAM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def _load(args):
    root, path, mask_path, size = args
    img = cv2.imread(str(root / path), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if mask_path is None:
        mask = np.zeros((size, size), np.uint8)
    else:
        m = cv2.imread(str(root / mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return img, mask


def build_cache(df: pd.DataFrame, root, out_dir, size: int = 384, workers: int = 8):
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        part = df[df.split == split].reset_index(drop=True)
        n = len(part)
        X = np.lib.format.open_memmap(out_dir / f"X_{split}_{size}.npy", "w+", np.uint8, (n, size, size, 3))
        M = np.lib.format.open_memmap(out_dir / f"M_{split}_{size}.npy", "w+", np.uint8, (n, size, size))
        jobs = [(root, r.path, r.mask_path if r.label == 1 else None, size) for r in part.itertuples()]
        with ThreadPoolExecutor(workers) as ex:
            for i, (img, mask) in enumerate(tqdm(ex.map(_load, jobs), total=n, desc=f"{split}")):
                X[i], M[i] = img, mask
        X.flush(); M.flush()
        np.save(out_dir / f"y_{split}.npy", part.label.values.astype(np.int64))
        part.to_csv(out_dir / f"index_{split}.csv", index=False)
    return out_dir
