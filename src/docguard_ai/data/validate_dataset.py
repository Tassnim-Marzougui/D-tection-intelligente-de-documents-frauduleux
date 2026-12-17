"""Validation du dataset : fichiers, intégrité, doublons, masques, fuites de groupes."""
from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def _check_image(args):
    root, path, exp_w, exp_h = args
    out = {"path": path, "exists": False, "readable": False, "size_ok": False,
           "sha256_file": None, "mode": None}
    p = root / path
    if not p.exists():
        return out
    out["exists"] = True
    try:
        data = p.read_bytes()
        out["sha256_file"] = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            out["mode"] = im.mode
            out["size_ok"] = im.size == (exp_w, exp_h)
        out["readable"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)[:100]
    return out


def _check_mask(args):
    root, path, exp_w, exp_h = args
    out = {"mask_path": path, "mask_shape_ok": False, "mask_values_ok": False,
           "mask_nonempty": False, "mask_ratio": np.nan}
    try:
        m = np.array(Image.open(root / path))
        out["mask_shape_ok"] = m.shape == (exp_h, exp_w)
        out["mask_values_ok"] = set(np.unique(m).tolist()) <= {0, 255}
        ratio = float((m > 0).mean())
        out["mask_ratio"] = ratio
        out["mask_nonempty"] = ratio > 0
    except Exception:  # noqa: BLE001
        pass
    return out


def validate(df: pd.DataFrame, root: str | Path, workers: int = 8,
             out_json: str | Path | None = None):
    root = Path(root)

    jobs = [(root, r.path, int(r.width), int(r.height)) for r in df.itertuples()]
    with ThreadPoolExecutor(workers) as ex:
        imgs = pd.DataFrame(list(tqdm(ex.map(_check_image, jobs), total=len(jobs), desc="images")))

    forged = df[df.label == 1]
    mjobs = [(root, r.mask_path, int(r.width), int(r.height)) for r in forged.itertuples()]
    with ThreadPoolExecutor(workers) as ex:
        masks = pd.DataFrame(list(tqdm(ex.map(_check_mask, mjobs), total=len(mjobs), desc="masks")))

    checked = df.merge(imgs, on="path", how="left")
    mchk = masks.merge(forged[["mask_path", "pair_id"]], on="mask_path")

    f = checked[checked.label == 1].set_index("pair_id")
    a = checked[checked.label == 0].set_index("pair_id")
    identical_pairs = int((f.sha256_file == a.sha256_file.reindex(f.index)).sum())

    grp_splits = df.groupby("group_id").official_split.nunique()
    grp_size = df[df.label == 1].groupby("group_id").size()

    report = {
        "n_images": int(len(df)),
        "missing_files": int((~checked.exists).sum()),
        "unreadable": int((~checked.readable).sum()),
        "size_mismatch": int((~checked.size_ok).sum()),
        "non_rgb": int((checked["mode"] != "RGB").sum()),
        "duplicate_forged_files": int(f.sha256_file.duplicated().sum()),
        "forged_identical_to_authentic": identical_pairs,
        "groups_total": int(df.group_id.nunique()),
        "groups_with_multiple_forgeries": int((grp_size > 1).sum()),
        "max_forgeries_per_group": int(grp_size.max()),
        "groups_across_official_splits (fuite)": int((grp_splits > 1).sum()),
        "masks_bad_shape": int((~mchk.mask_shape_ok).sum()),
        "masks_not_binary": int((~mchk.mask_values_ok).sum()),
        "masks_empty": int((~mchk.mask_nonempty).sum()),
        "mask_ratio_median": float(mchk.mask_ratio.median()),
        "class_balance": {k: int(v) for k, v in df.label_name.value_counts().items()},
    }
    critical = ["missing_files", "unreadable", "size_mismatch", "forged_identical_to_authentic",
                "masks_bad_shape", "masks_not_binary", "masks_empty"]
    report["passed"] = all(report[k] == 0 for k in critical)

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2))
    return report, checked
