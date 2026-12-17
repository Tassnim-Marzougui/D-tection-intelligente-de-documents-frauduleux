import sys, subprocess
from pathlib import Path

# arborescence qui miroite le projet local
PROJ = Path("/kaggle/working/project")
for d in ["src/docguard_ai/data", "src/docguard_ai/vision",
          "src/docguard_ai/models", "src/docguard_ai/tracking", "reports/figures"]:
    (PROJ / d).mkdir(parents=True, exist_ok=True)
for init in ["src/docguard_ai/__init__.py", "src/docguard_ai/data/__init__.py",
             "src/docguard_ai/vision/__init__.py", "src/docguard_ai/models/__init__.py",
             "src/docguard_ai/tracking/__init__.py"]:
    (PROJ / init).touch()
sys.path.insert(0, str(PROJ / "src"))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlflow", "opencv-python-headless"], check=True)

hits = list(Path("/kaggle/input").rglob("dataset_info.json"))
assert hits, "dataset_info.json introuvable : vérifie que le dataset est bien ajouté en entrée"
DATA_ROOT = hits[0].parent
print("DATA_ROOT =", DATA_ROOT)
%%writefile /kaggle/working/project/src/docguard_ai/data/inspect_dataset.py
"""Inspection d'un dataset d'images organisé en dossiers (+ fichiers de description)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def inspect(root: str | Path, max_chars: int = 3000) -> dict:
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file()]
    print(f"{len(files)} fichiers, {sum(p.stat().st_size for p in files)/1e9:.2f} Go\n")

    groups = defaultdict(list)
    for p in files:
        groups[str(p.parent.relative_to(root))].append(p)

    print("=== DOSSIERS ===")
    for key in sorted(groups):
        items = groups[key]
        exts = sorted({p.suffix.lower() for p in items})
        print(f"{key}  ->  {len(items)} fichiers {exts}")
        print(f"    exemples : {[p.name for p in items[:3]]}")

    print("\n=== TAILLE DES IMAGES (1 par dossier) ===")
    for key in sorted(groups):
        img = next((p for p in groups[key] if p.suffix.lower() in IMG_EXT), None)
        if img:
            with Image.open(img) as im:
                print(f"{key}: {im.size} mode={im.mode} {img.stat().st_size/1e3:.0f} Ko {img.name}")

    out = {}
    info = root / "dataset_info.json"
    if info.exists():
        print("\n=== dataset_info.json ===")
        print(info.read_text()[:max_chars])

    meta = root / "metadata.jsonl"
    if meta.exists():
        print("\n=== metadata.jsonl (3 premières lignes) ===")
        with open(meta, encoding="utf-8") as f:
            lines = f.readlines()
        for l in lines[:3]:
            print(l.strip()[:600])
        print(f"-> {len(lines)} lignes ; clés :", list(json.loads(lines[0]).keys()))

    sm = root / "source_mapping.csv"
    if sm.exists():
        df = pd.read_csv(sm)
        print("\n=== source_mapping.csv ===")
        print("shape :", df.shape)
        print(df.head(6).to_string())
        for c in df.columns:
            print(f"  {c}: {df[c].nunique()} valeurs uniques")
        out["source_mapping"] = df

    readme = root / "README.md"
    if readme.exists():
        print("\n=== README.md ===")
        print(readme.read_text(encoding="utf-8", errors="replace")[:6000])
    return out
from docguard_ai.data.inspect_dataset import inspect
res = inspect(DATA_ROOT)
%%writefile /kaggle/working/project/src/docguard_ai/data/aiforge_manifest.py
"""Construit le manifeste (1 ligne par image) depuis metadata.jsonl + source_mapping.csv."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LABELS = {0: "authentic", 1: "forged"}


def build_manifest(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    sm = pd.read_csv(root / "source_mapping.csv")
    with open(root / "metadata.jsonl", encoding="utf-8") as f:
        meta = pd.DataFrame([json.loads(line) for line in f])
    meta["spec_id"] = meta["spec_id"].astype(int)

    bbox = pd.DataFrame(meta["bbox_xyxy"].tolist(),
                        columns=["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
    meta = pd.concat([meta[["spec_id", "doc_type", "language", "field_name"]], bbox], axis=1)

    pairs = sm.merge(meta, on="spec_id", how="inner", validate="one_to_one")
    assert len(pairs) == len(sm), "metadata.jsonl et source_mapping.csv ne correspondent pas"

    rows = []
    for r in pairs.itertuples():
        common = dict(
            pair_id=int(r.spec_id),
            group_id=r.authentic_sha256,          # même original = même groupe
            official_split=r.split,               # training / testing
            source_dataset=r.source_dataset,
            doc_type=r.doc_type,
            language=r.language,
            field_name=r.field_name,
            width=int(r.width), height=int(r.height),
            bbox_x1=int(r.bbox_x1), bbox_y1=int(r.bbox_y1),
            bbox_x2=int(r.bbox_x2), bbox_y2=int(r.bbox_y2),
            mask_path=r.mask,
        )
        rows.append(dict(sample_id=f"{r.spec_id:05d}_forged", path=r.forged,
                         counterpart_path=r.authentic, label=1, label_name="forged", **common))
        rows.append(dict(sample_id=f"{r.spec_id:05d}_authentic", path=r.authentic,
                         counterpart_path=r.forged, label=0, label_name="authentic", **common))

    df = pd.DataFrame(rows)
    area = (df.bbox_x2 - df.bbox_x1 + 1) * (df.bbox_y2 - df.bbox_y1 + 1)
    df["tamper_area_ratio"] = area / (df.width * df.height)
    return df
%%writefile /kaggle/working/project/src/docguard_ai/data/validate_dataset.py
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
from docguard_ai.data.validate_dataset import validate

report, checked = validate(df, DATA_ROOT, workers=8,
                           out_json=PROJ / "reports/validation_report.json")
for k, v in report.items():
    print(f"{k:45s} {v}")
import pandas as pd
from pathlib import Path

PROJ = Path("/kaggle/working/docguard_ai")   # adjust to your project path
DATA_ROOT = Path("/kaggle/input/your-dataset")  # adjust to your data path

df = pd.read_csv(PROJ / "data/manifest.csv")   # or whatever file defines your dataset
print(df.shape)
df.head()
from docguard_ai.data.aiforge_manifest import build_manifest

df = build_manifest(DATA_ROOT)
out = PROJ / "data/metadata"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "aiforge_manifest.csv", index=False)

print(df.shape)
print(df.label_name.value_counts())
print(pd.crosstab(df.official_split, df.label_name))
print("groupes uniques :", df.group_id.nunique(), "| paires :", df.pair_id.nunique())
df.head(4)
import sys
from pathlib import Path
import pandas as pd

PROJ = Path("/kaggle/working/project")
sys.path.insert(0, str(PROJ / "src"))

hits = list(Path("/kaggle/input").rglob("dataset_info.json"))
assert hits, "dataset_info.json introuvable : le dataset n'est pas ajouté en entrée"
DATA_ROOT = hits[0].parent
print("DATA_ROOT =", DATA_ROOT)

csv = PROJ / "data/metadata/aiforge_manifest.csv"
if csv.exists():
    df = pd.read_csv(csv)
    print("manifeste rechargé depuis le CSV")
else:
    from docguard_ai.data.aiforge_manifest import build_manifest
    csv.parent.mkdir(parents=True, exist_ok=True)
    df = build_manifest(DATA_ROOT)
    df.to_csv(csv, index=False)
    print("manifeste reconstruit")

print(df.shape)
print(df.label_name.value_counts())
print(pd.crosstab(df.official_split, df.label_name))
print("groupes uniques :", df.group_id.nunique(), "| paires :", df.pair_id.nunique())
%%writefile /kaggle/working/project/src/docguard_ai/data/validate_dataset.py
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
from docguard_ai.data.validate_dataset import validate

report, checked = validate(df, DATA_ROOT, workers=8,
                           out_json=PROJ / "reports/validation_report.json")
for k, v in report.items():
    print(f"{k:45s} {v}")
import numpy as np, matplotlib.pyplot as plt
from PIL import Image

FIG = PROJ / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
pairs = df[df.label == 1]

# --- 1. répartitions ---
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
pairs.source_dataset.value_counts().plot.bar(ax=ax[0], title="source_dataset")
pairs.language.value_counts().plot.bar(ax=ax[1], title="langue")
ax[2].hist(np.log10(pairs.tamper_area_ratio), bins=40)
ax[2].set_title("log10(surface falsifiée / surface image)")
ax[3].scatter(pairs.width, pairs.height, s=3, alpha=.4)
ax[3].set_title("tailles (largeur x hauteur)")
plt.tight_layout(); plt.savefig(FIG / "eda_overview.png", dpi=120); plt.show()

print(pairs.tamper_area_ratio.describe())
print(pd.crosstab(df.official_split, df.doc_type))

# --- 2. exemples : image falsifiée, original, zoom sur la zone ---
samples = pairs.sample(3, random_state=0)
fig, ax = plt.subplots(3, 4, figsize=(18, 16))
for i, (_, r) in enumerate(samples.iterrows()):
    f = np.array(Image.open(DATA_ROOT / r.path).convert("RGB"))
    a = np.array(Image.open(DATA_ROOT / r.counterpart_path).convert("RGB"))
    m = 40
    y1, y2 = max(0, r.bbox_y1 - m), min(r.height, r.bbox_y2 + m)
    x1, x2 = max(0, r.bbox_x1 - m), min(r.width, r.bbox_x2 + m)
    diff = np.abs(f.astype(int) - a.astype(int)).sum(2)
    ax[i, 0].imshow(f); ax[i, 0].set_title(f"falsifié ({r.doc_type}, {r.language})")
    ax[i, 0].add_patch(plt.Rectangle((r.bbox_x1, r.bbox_y1), r.bbox_x2 - r.bbox_x1,
                                     r.bbox_y2 - r.bbox_y1, fill=False, ec="red", lw=2))
    ax[i, 1].imshow(a[y1:y2, x1:x2]); ax[i, 1].set_title("original (zoom)")
    ax[i, 2].imshow(f[y1:y2, x1:x2]); ax[i, 2].set_title(f"falsifié (zoom) : {r.field_name}")
    ax[i, 3].imshow(diff[y1:y2, x1:x2], cmap="hot"); ax[i, 3].set_title("différence")
    for a_ in ax[i]: a_.axis("off")
plt.tight_layout(); plt.savefig(FIG / "eda_samples.png", dpi=110); plt.show()

# --- 3. raccourci : marqueur vert ? ---
def green_frac(img):
    r, g, b = (img[..., k].astype(int) for k in range(3))
    return float(((g > 150) & (r < 100) & (b < 100)).mean())

res = []
for _, r in pairs.sample(60, random_state=1).iterrows():
    res.append((green_frac(np.array(Image.open(DATA_ROOT / r.path).convert("RGB"))),
                green_frac(np.array(Image.open(DATA_ROOT / r.counterpart_path).convert("RGB")))))
res = np.array(res)
print(f"pixels verts, falsifié : {res[:,0].mean():.6f} | authentique : {res[:,1].mean():.6f}")
print("falsifiés avec plus de vert que l'original :", int((res[:, 0] > res[:, 1]).sum()), "/ 60")
%%writefile /kaggle/working/project/src/docguard_ai/data/aiforge_split.py
"""Split train/val/test sans fuite : le groupe (même original) ne traverse jamais un split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def make_split(df: pd.DataFrame, val_frac: float = 0.15, seed: int = 42):
    df = df.copy()
    df["split"] = df.official_split.map({"training": "train", "testing": "test"})

    # groupes présents dans les deux splits officiels -> on les met en train (pas de fuite vers le test)
    n_split = df.groupby("group_id").official_split.nunique()
    leaky = n_split[n_split > 1].index
    df.loc[df.group_id.isin(leaky), "split"] = "train"

    # validation tirée dans le train, par groupe
    tr = df[df.split == "train"]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    _, val_idx = next(gss.split(tr, groups=tr.group_id))
    df.loc[tr.index[val_idx], "split"] = "val"

    # garde-fous
    assert df.groupby("group_id").split.nunique().max() == 1, "un groupe traverse plusieurs splits"
    assert df.groupby("pair_id").split.nunique().max() == 1, "une paire est coupée en deux"
    info = {"groups_moved_to_train": int(len(leaky))}
    return df, info
from docguard_ai.data.aiforge_split import make_split

df_split, info = make_split(df, val_frac=0.15, seed=42)
print(info)
print(pd.crosstab(df_split.split, df_split.label_name, margins=True))
print(df_split.groupby("split").group_id.nunique().rename("groupes"))
print(pd.crosstab(df_split.split, df_split.doc_type, normalize="index").round(3))
df_split.to_csv(PROJ / "data/metadata/aiforge_manifest_split.csv", index=False)
%%writefile /kaggle/working/project/src/docguard_ai/vision/cache.py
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
from docguard_ai.vision.cache import build_cache

IMG_SIZE = 384
CACHE = build_cache(df_split, DATA_ROOT, "/kaggle/working/cache", size=IMG_SIZE, workers=8)
!du -sh /kaggle/working/cache
%%writefile /kaggle/working/project/src/docguard_ai/vision/features.py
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
import numpy as np, pandas as pd
from docguard_ai.vision.features import extract_all

FEAT_DIR = PROJ / "data/features"; FEAT_DIR.mkdir(parents=True, exist_ok=True)
feats = extract_all(df_split, DATA_ROOT, workers=4)
feats.to_csv(FEAT_DIR / "features.csv", index=False)
print(feats.shape)
print(feats.iloc[:, 1:].replace([np.inf, -np.inf], np.nan).isna().sum().sum(), "valeurs invalides")
%%writefile /kaggle/working/project/src/docguard_ai/tracking/kaggle_export.py
"""Export d'un run Kaggle (params, métriques, fichiers, modèle) pour import dans MLflow en local."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib


def export_run(out_root, experiment, run_name, params, metrics, tags=None,
               files=None, history_df=None, model=None):
    d = Path(out_root) / experiment / run_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(
        {"experiment": experiment, "run_name": run_name,
         "params": {k: str(v) for k, v in params.items()},
         "metrics": {k: float(v) for k, v in metrics.items()},
         "tags": tags or {}}, indent=2))
    for f in files or []:
        shutil.copy(f, d / Path(f).name)
    if history_df is not None:
        history_df.to_csv(d / "history.csv", index=False)
    if model is not None:
        joblib.dump(model, d / "model.joblib")
    return d
%%writefile /kaggle/working/project/src/docguard_ai/models/ml.py
"""Modèles ML classiques + évaluation (CV groupée puis test)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def get_models(seed: int = 42) -> dict:
    return {
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("clf", LogisticRegression(C=1.0, max_iter=3000))]),
        "svm_rbf": Pipeline([("sc", StandardScaler()),
                             ("clf", SVC(C=1.0, kernel="rbf", probability=True, random_state=seed))]),
        "random_forest": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 eval_metric="logloss", random_state=seed, n_jobs=4),
    }


def clean(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    return np.clip(X, -1e6, 1e6)


def metrics(y, proba, thr: float = 0.5) -> dict:
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba)}


def cross_validate_grouped(model_fn, X, y, groups, n_splits=5, seed=42) -> list[dict]:
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for k, (tr, va) in enumerate(skf.split(X, y, groups)):
        m = model_fn()
        m.fit(X[tr], y[tr])
        out.append({"fold": k, **metrics(y[va], m.predict_proba(X[va])[:, 1])})
    return out


def cm(y, proba):
    return confusion_matrix(y, (proba >= 0.5).astype(int))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from docguard_ai.models import ml
from docguard_ai.tracking.kaggle_export import export_run

SEED = 42
EXPORT = Path("/kaggle/working/export")
dfx = df_split.merge(feats, on="sample_id")
cols = [c for c in feats.columns if c != "sample_id"]

dev = dfx[dfx.split.isin(["train", "val"])].reset_index(drop=True)
tst = dfx[dfx.split == "test"].reset_index(drop=True)
Xd, yd, gd = ml.clean(dev[cols].values), dev.label.values, dev.group_id.values
Xt, yt = ml.clean(tst[cols].values), tst.label.values
print("dev :", Xd.shape, "| test :", Xt.shape)

rows, rocs = [], {}
for name in ml.get_models(SEED):
    fn = lambda n=name: ml.get_models(SEED)[n]
    cv = pd.DataFrame(ml.cross_validate_grouped(fn, Xd, yd, gd, n_splits=5, seed=SEED))

    model = fn(); model.fit(Xd, yd)
    proba = model.predict_proba(Xt)[:, 1]
    tm = ml.metrics(yt, proba)

    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(ml.cm(yt, proba), cmap="Blues")
    for (i, j), v in np.ndenumerate(ml.cm(yt, proba)):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["authentic", "forged"]); ax.set_yticklabels(["authentic", "forged"])
    ax.set_xlabel("prédit"); ax.set_ylabel("réel"); ax.set_title(name)
    cm_path = FIG / f"cm_{name}.png"; fig.savefig(cm_path, dpi=110, bbox_inches="tight"); plt.close(fig)

    metr = {f"cv_{k}_mean": cv[k].mean() for k in ["accuracy", "f1", "roc_auc"]}
    metr.update({f"cv_{k}_std": cv[k].std() for k in ["accuracy", "f1", "roc_auc"]})
    metr.update({f"test_{k}": v for k, v in tm.items()})
    params = {"model": name, "n_features": len(cols), "cv": "StratifiedGroupKFold(5)",
              "seed": SEED, "feature_set": "noise+lap+hist+lbp+hog+edges",
              **{k: v for k, v in model.get_params(deep=False).items()
                 if isinstance(v, (int, float, str, bool)) and k != "memory"}}
    export_run(EXPORT, "scam-ml", name, params, metr,
               tags={"approach": "ml", "dataset": "AIForge-Doc-v2.0"},
               files=[cm_path], history_df=cv, model=model)
    rocs[name] = roc_curve(yt, proba)
    rows.append({"model": name, **{k: round(v, 4) for k, v in metr.items()}})

res = pd.DataFrame(rows).set_index("model")
display(res[["cv_accuracy_mean", "cv_accuracy_std", "cv_f1_mean", "cv_roc_auc_mean",
             "test_accuracy", "test_f1", "test_roc_auc"]])

fig, ax = plt.subplots(figsize=(5, 5))
for n, (fpr, tpr, _) in rocs.items():
    ax.plot(fpr, tpr, label=f"{n} (AUC {res.loc[n, 'test_roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.legend(); ax.set_title("ROC sur le test")
fig.savefig(FIG / "roc_ml.png", dpi=120, bbox_inches="tight"); plt.show()
res.to_csv(EXPORT / "scam-ml_summary.csv")
import cv2
import numpy as np

from docguard_ai.vision.features import extract_one


def test_extract_one_returns_finite_features(tmp_path):
    rng = np.random.default_rng(0)
    img = (rng.random((500, 400, 3)) * 255).astype(np.uint8)
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), img)
    f = extract_one(str(p))
    assert len(f) > 100
    assert all(np.isfinite(v) for v in f.values())
import cv2, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from concurrent.futures import ThreadPoolExecutor

def region_feats(crop_bgr):
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    res = g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return {"res_std": res.std(), "res_mad": np.abs(res).mean(),
            "lap_var": lap.var(), "gray_std": g.std(),
            "sat_mean": cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)[..., 1].mean()}

def one(r):
    f = cv2.imread(str(DATA_ROOT / r.path)); a = cv2.imread(str(DATA_ROOT / r.counterpart_path))
    x1, y1, x2, y2 = r.bbox_x1, r.bbox_y1, r.bbox_x2 + 1, r.bbox_y2 + 1
    w, h = x2 - x1, y2 - y1
    # contrôle : région de même taille ailleurs dans l'image (doit être identique entre les deux classes)
    rng = np.random.default_rng(int(r.pair_id))
    cx = int(rng.integers(0, max(1, r.width - w))); cy = int(rng.integers(0, max(1, r.height - h)))
    out = {}
    for tag, box in (("zone", (x1, y1, x2, y2)), ("ctrl", (cx, cy, cx + w, cy + h))):
        bx1, by1, bx2, by2 = box
        ff = region_feats(f[by1:by2, bx1:bx2]); aa = region_feats(a[by1:by2, bx1:bx2])
        for k in ff:
            out[f"{tag}_{k}_f"], out[f"{tag}_{k}_a"] = ff[k], aa[k]
    d = np.abs(f.astype(int) - a.astype(int)).sum(2)
    out["diff_outside_mask"] = int(d[cv2.imread(str(DATA_ROOT / r.mask_path), 0) == 0].max())
    return out

pairs = df_split[(df_split.label == 1) & (df_split.split == "train")].sample(600, random_state=0)
with ThreadPoolExecutor(4) as ex:
    R = pd.DataFrame(list(ex.map(one, pairs.itertuples())))

print("écart max hors masque (0 = identique) :", R.diff_outside_mask.max(), "| médiane :", R.diff_outside_mask.median())
rows = []
for tag in ("zone", "ctrl"):
    for k in ["res_std", "res_mad", "lap_var", "gray_std", "sat_mean"]:
        f_, a_ = R[f"{tag}_{k}_f"].values, R[f"{tag}_{k}_a"].values
        rows.append({"région": tag, "feature": k,
                     "AUC (forgé vs authentique)": round(roc_auc_score(np.r_[np.ones(len(f_)), np.zeros(len(a_))], np.r_[f_, a_]), 3),
                     "% paires forgé > authentique": round((f_ > a_).mean() * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False))
%%writefile /kaggle/working/project/src/docguard_ai/models/cnn_kaggle.py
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
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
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
import sys, torch
from pathlib import Path
PROJ = Path("/kaggle/working/project"); sys.path.insert(0, str(PROJ / "src"))
FIG, EXPORT, CACHE = PROJ / "reports/figures", Path("/kaggle/working/export"), "/kaggle/working/cache"
print("GPU :", torch.cuda.is_available() and torch.cuda.get_device_name(0))

from docguard_ai.models import cnn_kaggle as ck

base = dict(experiment="scam-a", seed=42, bs=32, workers=4, wd=1e-4, patience=4)
A2 = dict(base, name="a2_patch224_r50", mode="patch", patch=224, stride=224,
          epochs=10, freeze_epochs=2, lr_head=1e-3, lr_backbone=1e-4)

_ = ck.run_experiment(dict(A2, name="smoke", epochs=1, freeze_epochs=1, export=False),
                      DATA_ROOT, CACHE, EXPORT, FIG)
res_a2 = ck.run_experiment(A2, DATA_ROOT, CACHE, EXPORT, FIG)
res_a2["history"]
A1 = dict(base, name="a1_whole384_r50", mode="whole", img_size=384,
          epochs=10, freeze_epochs=2, lr_head=1e-3, lr_backbone=1e-4)
res_a1 = ck.run_experiment(A1, DATA_ROOT, CACHE, EXPORT, FIG)
res_a1["history"]
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from docguard_ai.models.cnn_kaggle import patch_origin


def test_patch_origin_overlaps_bbox_and_stays_in_image():
    rng = np.random.default_rng(0)
    W, H, P = 864, 1296, 224
    x1, y1, x2, y2 = 500, 960, 640, 1000
    for _ in range(200):
        ox, oy = patch_origin(rng, (x1, y1, x2, y2), W, H, P)
        assert 0 <= ox <= W - P and 0 <= oy <= H - P
        assert ox <= x2 and ox + P > x1 and oy <= y2 and oy + P > y1
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

m = res_a2["metrics"]
print({k: round(v, 4) for k, v in m.items() if k.startswith(("val_image_auc", "test_auc"))})

sub = pd.read_csv(f"{CACHE}/index_train.csv").sample(1000, random_state=0)
Path("/kaggle/working/tmp").mkdir(exist_ok=True)
sub.to_csv("/kaggle/working/tmp/index_train_sub.csv", index=False)
s, y = ck.predict_images_grid(res_a2["model"],
                              ck.GridDS("/kaggle/working/tmp/index_train_sub.csv", DATA_ROOT, 224, 224),
                              "cuda", 4)
print("AUC image TRAIN (1000 images) :", round(roc_auc_score(y, s["max"]), 4))
%%writefile /kaggle/working/project/src/docguard_ai/vision/patch_variants.py
"""Variantes de PatchDS : plusieurs négatifs par positif + augmentations sans perte (flip, rot90)."""
from __future__ import annotations

import numpy as np
import torch

from docguard_ai.models import cnn_kaggle as ck

if not hasattr(ck, "PatchDS_ORIG"):          # garde la classe d'origine, même après un patch
    ck.PatchDS_ORIG = ck.PatchDS


def make_patch_ds(n_neg: int = 3, aug: bool = True):
    Base = ck.PatchDS_ORIG

    class PatchDSv2(Base):
        def __init__(self, index_csv, root, P=224, train=True, seed=42):
            super().__init__(index_csv, root, P, train, seed)
            self.n_items = 1 + n_neg
            self.do_aug = aug and train          # jamais d'augmentation en validation

        def __len__(self):
            return self.n_items * len(self.d)

        def __getitem__(self, i):
            r = self.d.iloc[i // self.n_items]
            k = i % self.n_items   # 0 : positif | 1 : négatif au même endroit | >=2 : négatifs aléatoires
            rng = np.random.default_rng([self.seed, self.epoch if self.train else 0, i])
            W, H, P = int(r.width), int(r.height), self.P
            if k <= 1:
                ox, oy = ck.patch_origin(rng, (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2), W, H, P)
            else:
                ox = int(rng.integers(0, max(1, W - P + 1)))
                oy = int(rng.integers(0, max(1, H - P + 1)))
            img = ck.pad_to(ck.read_rgb(self.root / (r.path if k == 0 else r.counterpart_path)), P)
            patch = img[oy:oy + P, ox:ox + P]
            if self.do_aug:
                patch = np.rot90(patch, int(rng.integers(0, 4)))
                if rng.random() < 0.5:
                    patch = patch[:, ::-1]
            return ck.to_tensor(patch), torch.tensor(1.0 if k == 0 else 0.0)

    return PatchDSv2
from docguard_ai.vision import patch_variants as pv

runs = [
    ("a2_aug_r50",         dict(n_neg=1, aug=True,  epochs=10, wd=1e-4)),   # isole l'augmentation
    ("a2_neg3_r50",        dict(n_neg=3, aug=False, epochs=8,  wd=1e-4)),   # isole les négatifs
    ("a2_neg3_aug_wd_r50", dict(n_neg=3, aug=True,  epochs=8,  wd=1e-2)),   # combinaison
]
results = {}
for name, v in runs:
    ck.PatchDS = pv.make_patch_ds(n_neg=v["n_neg"], aug=v["aug"])
    cfg = dict(A2, name=name, epochs=v["epochs"], wd=v["wd"], n_neg=v["n_neg"], aug=v["aug"])
    results[name] = ck.run_experiment(cfg, DATA_ROOT, CACHE, EXPORT, FIG)

keys = ("test_auc", "test_accuracy", "test_f1", "val_image_auc_max")
rows = [{"run": "a2_patch224_r50 (réf. n_neg=1, sans aug)", **{k: round(res_a2["metrics"][k], 4) for k in keys}}]
rows += [{"run": n, **{k: round(r["metrics"][k], 4) for k in keys}} for n, r in results.items()]
pd.DataFrame(rows)
%%writefile /kaggle/working/project/src/docguard_ai/tracking/report.py
"""Génère docs/experiments.md à partir des runs exportés (run.json)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SECTIONS = {
    "scam-ml": ["cv_accuracy_mean", "cv_roc_auc_mean", "test_accuracy", "test_f1", "test_roc_auc"],
    "scam-a": ["p_mode", "p_n_neg", "p_aug", "p_wd", "val_image_auc_max",
               "test_auc", "test_accuracy", "test_f1", "best_epoch", "train_seconds"],
    "scam-b": ["p_mode", "val_image_auc_max", "test_auc", "test_accuracy", "test_f1"],
}


def collect(export_root) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(export_root).glob("*/*/run.json")):
        r = json.loads(f.read_text())
        rows.append({"experiment": r["experiment"], "run": r["run_name"],
                     **{f"p_{k}": v for k, v in r["params"].items()}, **r["metrics"]})
    df = pd.DataFrame(rows)
    if "p_mode" in df.columns:                    # valeurs par défaut des premiers runs
        patch = df["p_mode"] == "patch"
        for col, default in (("p_n_neg", "1"), ("p_aug", "False")):
            if col not in df.columns:
                df[col] = None
            df.loc[patch & df[col].isna(), col] = default
    return df


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.4f}"
    return str(v)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in r) + " |")
    return "\n".join(lines)


def build(export_root, out_md) -> Path:
    df = collect(export_root)
    lines = ["# Journal d'expériences", "",
             f"Généré automatiquement depuis `export/` ({len(df)} runs). Ne pas éditer à la main.", ""]
    if not df.empty:
        for exp, cols in SECTIONS.items():
            sub = df[df["experiment"] == exp]
            if sub.empty:
                continue
            cols = ["run"] + [c for c in cols if c in sub.columns]
            lines += [f"## {exp}", "", _md(sub[cols]), ""]
    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
from docguard_ai.tracking.report import build
build("/kaggle/working/export", PROJ / "docs/experiments.md")
print((PROJ / "docs/experiments.md").read_text())
from pathlib import Path
D = PROJ / "docs/decisions"; D.mkdir(parents=True, exist_ok=True)

(D / "0001-donnees-et-protocole.md").write_text("""# ADR 0001 : données, classes et protocole d'évaluation

Statut : accepté

## Contexte
AIForge-Doc v2.0 contient 3 066 paires (document falsifié, original, masque de la zone
modifiée), générées avec GPT-Image-2. Documents : tickets (86 %) et formulaires (14 %), 9 langues.

## Décision
- Classes : 1 = falsifié (`images/`), 0 = authentique (`authentic/`). 6 132 images, 50/50.
- `group_id` = `authentic_sha256` : 3 035 groupes pour 3 066 paires (25 originaux falsifiés
  plusieurs fois, 3 au maximum). Un groupe ne traverse jamais deux splits.
- Split : split officiel conservé ; 6 groupes présents dans les deux splits officiels sont
  placés en train ; la validation est 15 % du train, tirée par groupe (seed 42).
  Résultat : train 4 182, val 736, test 1 214 images.
- Sélection de modèle et seuil de décision sur la validation uniquement. Le test sert à
  rapporter les résultats.
- Aucun débruitage ni JPEG dans le cache : ils effacent les traces de retouche. Cache en `.npy`.
- Les masques servent à placer les patchs d'entraînement et à évaluer l'explicabilité. Ils ne
  sont jamais utilisés à l'inférence.

## Contrôles effectués (`reports/validation_report.json`)
0 fichier manquant ou illisible, 0 masque vide, 0 paire identique, écart de pixels hors masque
égal à 0. Aucun pixel vert détecté sur 60 paires (le README mentionne un marqueur vert : à
confirmer par Grad-CAM).
""", encoding="utf-8")

(D / "0002-detection-par-patchs.md").write_text("""# ADR 0002 : détection par patchs en pleine résolution

Statut : accepté

## Contexte
La zone falsifiée occupe en médiane 0,76 % de l'image (minimum 0,003 %, maximum 15 %).
Trois essais sur l'image entière ou ses statistiques globales sont au niveau du hasard :
- ML classique (LogReg, SVM, Random Forest, XGBoost ; CV groupée 5 plis) : AUC test 0,49 à 0,53.
- Diagnostic local sur la zone exacte : AUC de bruit et de netteté entre 0,49 et 0,53.
- ResNet50 sur l'image entière redimensionnée à 384 : loss constante à 0,693, AUC test 0,505.

## Décision
ResNet50 (ImageNet) fine-tuné sur des patchs 224x224 en pleine résolution :
- positifs : patch du document falsifié contenant un point de la zone modifiée ;
- négatifs : patch du document authentique, au même endroit ou à un endroit aléatoire ;
- inférence : grille de patchs sur toute l'image, score d'image = maximum des scores patch ;
- augmentations sans perte uniquement (flip, rotation de 90 degrés) ; seuil choisi sur la validation.

## Conséquences
- Le coût d'inférence dépend de la taille de l'image (environ 20 patchs à plus de 200).
- L'échelle des patchs varie d'un document à l'autre (tailles natives de 720 à 4 096 px).
- Les faux positifs viennent surtout de l'agrégation par maximum.
""", encoding="utf-8")

(D / "0003-selection-du-modele.md").write_text("""# ADR 0003 : sélection du modèle (provisoire)

Statut : provisoire, en attente de Grad-CAM et d'une seconde seed

## Résultats (AUC par image ; voir `docs/experiments.md`)
| Run | Val | Test |
|---|---|---|
| a2_patch224_r50 (référence) | 0,938 | 0,944 |
| a2_aug_r50 | 0,962 | 0,966 |
| a2_neg3_r50 | 0,965 | 0,972 |
| a2_neg3_aug_wd_r50 | 0,964 | 0,965 |

Erreur standard de l'AUC en test : environ 0,006 (607 images par classe). Les écarts entre
les trois variantes sont dans le bruit de mesure. Le dernier run change deux paramètres à la
fois (augmentation et weight decay) : pas d'attribution possible.

## Décision
Champion provisoire : `a2_neg3_r50` (meilleur en validation et en test, sans augmentation).

## À vérifier avant promotion en Staging
- Grad-CAM contre les masques (le modèle regarde-t-il la zone falsifiée ?).
- AUC par taille de falsification, par type de document et par source.
- Seconde seed pour les deux meilleurs runs.
""", encoding="utf-8")
print(sorted(p.name for p in D.iterdir()))
!cd /kaggle/working && zip -rq deliverable.zip export project/docs project/src project/data/metadata project/data/features project/reports && ls -lh deliverable.zip
import json

from docguard_ai.tracking.report import build


def test_build_report(tmp_path):
    d = tmp_path / "export" / "scam-a" / "run1"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({
        "experiment": "scam-a", "run_name": "run1", "params": {"mode": "patch"},
        "metrics": {"test_auc": 0.9, "test_accuracy": 0.8}, "tags": {}}))
    out = tmp_path / "docs" / "experiments.md"
    build(tmp_path / "export", out)
    assert "run1" in out.read_text()
import os
from pathlib import Path
from IPython.display import FileLink, display

os.chdir("/kaggle/working")

# Création du zip
!cd /kaggle/working && zip -rq deliverable.zip export project/docs project/src project/data/metadata project/data/features project/reports

# Taille du fichier + lien cliquable
size_mb = Path("deliverable.zip").stat().st_size / 1e6
print(f"deliverable.zip : {size_mb:.1f} MB")
display(FileLink("deliverable.zip"))
%%writefile /kaggle/working/project/src/docguard_ai/vision/explain_kaggle.py
"""Explicabilité du détecteur par patchs : Grad-CAM contre masques, AUC apparié, localisation."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from docguard_ai.models import cnn_kaggle as ck


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.a, self.g = model, None, None
        self._h = layer.register_forward_hook(self._fwd)

    def _fwd(self, mod, inp, out):
        self.a = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "g", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            z = self.model(x).squeeze(1)
            self.model.zero_grad(set_to_none=True)
            z.sum().backward()
        w = self.g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()
        mx = cam.flatten(1).max(1).values.clamp_min(1e-8)
        return (cam / mx[:, None, None]).cpu().numpy(), torch.sigmoid(z.detach()).cpu().numpy()


def mask_metrics(cam: np.ndarray, mask: np.ndarray) -> dict:
    m = mask > 0
    area = float(m.mean())
    inside = float(cam[m].sum()) / (float(cam.sum()) + 1e-8)
    pred = cam >= 0.5
    union = float((pred | m).sum())
    return {"point_hit": bool(m.flat[int(cam.argmax())]), "mask_area": area, "energy_in": inside,
            "enrichment": inside / max(area, 1e-8),
            "iou50": float((pred & m).sum()) / max(union, 1.0), "cam_area": float(pred.mean())}


def _mask_patch(path, ox, oy, P):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = m.shape
    if h < P or w < P:
        m = np.pad(m, ((0, max(0, P - h)), (0, max(0, P - w))))
    return m[oy:oy + P, ox:ox + P]


def evaluate_cam(model, index_csv, root, layer_name="layer4", P=224, n=300, seed=0, device="cuda"):
    """Pour n paires du test : patch falsifié et patch authentique AU MÊME ENDROIT."""
    root = Path(root)
    d = pd.read_csv(index_csv)
    d = d[d.label == 1].sample(min(n, int((d.label == 1).sum())), random_state=seed).reset_index(drop=True)
    cam_fn = GradCAM(model, getattr(model, layer_name))
    rows, keep = [], []
    for i, r in enumerate(d.itertuples()):
        rng = np.random.default_rng([seed, int(r.pair_id)])
        W, H = int(r.width), int(r.height)
        ox, oy = ck.patch_origin(rng, (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2), W, H, P)
        f = ck.pad_to(ck.read_rgb(root / r.path), P)[oy:oy + P, ox:ox + P]
        a = ck.pad_to(ck.read_rgb(root / r.counterpart_path), P)[oy:oy + P, ox:ox + P]
        mk = _mask_patch(root / r.mask_path, ox, oy, P)
        x = torch.stack([ck.to_tensor(f), ck.to_tensor(a)]).to(device)
        cams, probs = cam_fn(x)
        mf, ma = mask_metrics(cams[0], mk), mask_metrics(cams[1], mk)
        rows.append({"pair_id": int(r.pair_id), "s_forged": float(probs[0]), "s_auth": float(probs[1]),
                     "tamper_area_ratio": float(r.tamper_area_ratio),
                     **{f"f_{k}": v for k, v in mf.items()}, **{f"a_{k}": v for k, v in ma.items()}})
        if i < 6:
            keep.append((f, a, mk, cams[0], cams[1]))
    cam_fn.remove()
    return pd.DataFrame(rows), keep


def summarize_cam(res: pd.DataFrame, thr: float) -> dict:
    ok = res[res.f_mask_area > 0]
    y = np.r_[np.ones(len(ok)), np.zeros(len(ok))]
    det = ok[ok.s_forged >= thr]
    return {
        "n_pairs": int(len(ok)),
        "paired_patch_auc": float(roc_auc_score(y, np.r_[ok.s_forged, ok.s_auth])),
        "pct_pairs_forged_scored_higher": float((ok.s_forged > ok.s_auth).mean()),
        "pointing_hit_forged": float(ok.f_point_hit.mean()),
        "pointing_hit_authentic_control": float(ok.a_point_hit.mean()),
        "pointing_hit_chance": float(ok.f_mask_area.mean()),
        "pointing_hit_forged_detected_only": float(det.f_point_hit.mean()) if len(det) else float("nan"),
        "energy_in_mask_forged": float(ok.f_energy_in.mean()),
        "energy_in_mask_authentic_control": float(ok.a_energy_in.mean()),
        "enrichment_median_forged": float(ok.f_enrichment.median()),
        "enrichment_median_authentic_control": float(ok.a_enrichment.median()),
        "iou50_forged": float(ok.f_iou50.mean()),
    }


def plot_examples(keep, out_path, title=""):
    fig, ax = plt.subplots(len(keep), 4, figsize=(12, 3 * len(keep)))
    for i, (f, a, mk, cf, ca) in enumerate(keep):
        for j, (img, cam, name) in enumerate([(f, None, "falsifié"), (f, cf, "Grad-CAM falsifié"),
                                              (a, None, "authentique (même endroit)"), (a, ca, "Grad-CAM authentique")]):
            ax[i, j].imshow(img)
            if cam is not None:
                ax[i, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax[i, j].contour(mk > 0, levels=[0.5], colors="lime", linewidths=1.2)
            ax[i, j].set_title(name, fontsize=9)
            ax[i, j].axis("off")
    fig.suptitle(title + " (contour vert = masque réel)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.show()


def _grid_origins(H, W, P):
    ys, xs = list(range(0, H - P + 1, P)), list(range(0, W - P + 1, P))
    if ys[-1] != H - P:
        ys.append(H - P)
    if xs[-1] != W - P:
        xs.append(W - P)
    return [(x, y) for y in ys for x in xs]


@torch.no_grad()
def localize(model, index_csv, root, P=224, n=None, seed=0, device="cuda", bs=64):
    """Le patch au score maximum contient-il la falsification ? (sans masque à l'inférence)"""
    root = Path(root)
    model.eval()
    d = pd.read_csv(index_csv)
    d = d[d.label == 1]
    if n:
        d = d.sample(min(n, len(d)), random_state=seed)
    rows = []
    for r in d.itertuples():
        img = ck.pad_to(ck.read_rgb(root / r.path), P)
        H, W = img.shape[:2]
        origins = _grid_origins(H, W, P)
        patches = torch.stack([ck.to_tensor(img[y:y + P, x:x + P]) for x, y in origins])
        probs = []
        for i in range(0, len(patches), bs):
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                z = model(patches[i:i + bs].to(device)).squeeze(1)
            probs.append(torch.sigmoid(z.float()).cpu())
        p = torch.cat(probs).numpy()
        cx, cy = (r.bbox_x1 + r.bbox_x2) / 2, (r.bbox_y1 + r.bbox_y2) / 2

        def has_center(o):
            return o[0] <= cx < o[0] + P and o[1] <= cy < o[1] + P

        def overlaps(o):
            ix = min(o[0] + P, r.bbox_x2 + 1) - max(o[0], r.bbox_x1)
            iy = min(o[1] + P, r.bbox_y2 + 1) - max(o[1], r.bbox_y1)
            return ix > 0 and iy > 0

        j = int(p.argmax())
        rows.append({"pair_id": int(r.pair_id), "n_patches": len(origins), "max_score": float(p.max()),
                     "hit_center": has_center(origins[j]), "hit_overlap": overlaps(origins[j]),
                     "chance_center": float(np.mean([has_center(o) for o in origins])),
                     "chance_overlap": float(np.mean([overlaps(o) for o in origins]))})
    return pd.DataFrame(rows)


def summarize_loc(loc: pd.DataFrame, thr: float) -> dict:
    det = loc[loc.max_score >= thr]
    return {"n_images": int(len(loc)), "mean_patches_per_image": float(loc.n_patches.mean()),
            "hit_center": float(loc.hit_center.mean()), "chance_center": float(loc.chance_center.mean()),
            "hit_overlap": float(loc.hit_overlap.mean()), "chance_overlap": float(loc.chance_overlap.mean()),
            "hit_center_detected_only": float(det.hit_center.mean()) if len(det) else float("nan"),
            "hit_overlap_detected_only": float(det.hit_overlap.mean()) if len(det) else float("nan")}
%%writefile /kaggle/working/project/src/docguard_ai/models/subgroups.py
"""AUC par sous-groupe avec intervalle bootstrap par paire."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _auc(sf, sa):
    return roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(sa))], np.r_[sf, sa])


def subgroup_table(scores_csv, index_csv, thr, score_col="score_max",
                   min_pairs=30, n_boot=300, seed=0) -> pd.DataFrame:
    sc, ix = pd.read_csv(scores_csv), pd.read_csv(index_csv)
    meta = ix[ix.label == 1][["pair_id", "doc_type", "source_dataset", "language",
                              "tamper_area_ratio", "width", "height"]].set_index("pair_id")
    f = sc[sc.label == 1].set_index("pair_id")[score_col].rename("sf")
    a = sc[sc.label == 0].set_index("pair_id")[score_col].rename("sa")
    d = meta.join(f).join(a).dropna().reset_index()
    d["tamper_size"] = pd.qcut(d.tamper_area_ratio, 4, labels=["Q1 (plus petite)", "Q2", "Q3", "Q4 (plus grande)"])
    d["resolution"] = pd.qcut(d.width * d.height / 1e6, 3, labels=["basse", "moyenne", "haute"])
    d["lang_group"] = np.where(d.language.isin(["en", "id"]), d.language, "autres")
    rng = np.random.default_rng(seed)

    def row(name, s):
        sf, sa = s.sf.values, s.sa.values
        boots = [_auc(sf[i], sa[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(n_boot))]
        return {"groupe": name, "n_paires": len(s), "auc": _auc(sf, sa),
                "ic95_bas": np.percentile(boots, 2.5), "ic95_haut": np.percentile(boots, 97.5),
                "rappel": float((sf >= thr).mean()), "faux_positifs": float((sa >= thr).mean()),
                "surface_mediane_%": float(s.tamper_area_ratio.median() * 100)}

    rows = [row("tout", d)]
    for col in ["doc_type", "source_dataset", "lang_group", "tamper_size", "resolution"]:
        for v, s in d.groupby(col, observed=True):
            if len(s) >= min_pairs:
                rows.append(row(f"{col}={v}", s))
    return pd.DataFrame(rows)


def plot_subgroups(tab: pd.DataFrame, out_path):
    t = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(t) + 1))
    ax.errorbar(t.auc, range(len(t)), xerr=[t.auc - t.ic95_bas, t.ic95_haut - t.auc], fmt="o", capsize=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(t.groupe, t.n_paires)], fontsize=8)
    ax.axvline(0.5, ls="--", c="k", lw=0.8)
    ax.axvline(float(tab.auc.iloc[0]), ls=":", c="C1")
    ax.set_xlabel("AUC par image (IC 95 % bootstrap par paire)")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
import sys, json, torch, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet50

PROJ = Path("/kaggle/working/project"); sys.path.insert(0, str(PROJ / "src"))
DATA_ROOT = next(Path("/kaggle/input").rglob("dataset_info.json")).parent
CACHE, EXPORT, FIG = Path("/kaggle/working/cache"), Path("/kaggle/working/export"), PROJ / "reports/figures"
RUN = EXPORT / "scam-a" / "a2_neg3_r50"
dev = "cuda" if torch.cuda.is_available() else "cpu"

from docguard_ai.vision import explain_kaggle as xk
from docguard_ai.models import subgroups as sg

model = resnet50(weights=None)
model.fc = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(2048, 1))
model.load_state_dict(torch.load(RUN / "a2_neg3_r50.pt", map_location="cpu"))
model.to(dev).eval()
thr = json.loads((RUN / "run.json").read_text())["metrics"]["threshold"]
IDX_TEST = CACHE / "index_test.csv"

# --- contrôle : on retrouve bien l'AUC du run ---
sc = pd.read_csv(RUN / "test_scores_a2_neg3_r50.csv")
print("AUC test (scores sauvegardés) :", round(roc_auc_score(sc.label, sc.score_max), 4), "| seuil :", round(thr, 3))

xai = {"threshold": thr}

# --- 1. Grad-CAM contre masques, deux résolutions de carte ---
for layer in ("layer4", "layer3"):
    res, keep = xk.evaluate_cam(model, IDX_TEST, DATA_ROOT, layer_name=layer, n=300, device=dev)
    s = xk.summarize_cam(res, thr)
    xai[f"cam_{layer}"] = s
    res.to_csv(RUN / f"cam_pairs_{layer}.csv", index=False)
    xk.plot_examples(keep, FIG / f"gradcam_{layer}.png", f"a2_neg3_r50, {layer}")
    print(f"\n=== Grad-CAM {layer} ===")
    for k, v in s.items():
        print(f"{k:42s} {v:.4f}" if isinstance(v, float) else f"{k:42s} {v}")

# --- 2. localisation sur l'image entière ---
loc = xk.localize(model, IDX_TEST, DATA_ROOT, n=None, device=dev)
xai["localisation"] = xk.summarize_loc(loc, thr)
loc.to_csv(RUN / "localisation.csv", index=False)
print("\n=== Localisation (patch au score max) ===")
for k, v in xai["localisation"].items():
    print(f"{k:42s} {v:.4f}" if isinstance(v, float) else f"{k:42s} {v}")

# --- 3. sous-groupes ---
tab = sg.subgroup_table(RUN / "test_scores_a2_neg3_r50.csv", IDX_TEST, thr)
tab.round(4).to_csv(RUN / "subgroups.csv", index=False)
sg.plot_subgroups(tab, FIG / "subgroups_auc.png")
display(tab.round(3))

(RUN / "xai.json").write_text(json.dumps(xai, indent=2))
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torchvision.models import resnet18

from docguard_ai.vision.explain_kaggle import GradCAM, mask_metrics


def test_gradcam_shape_and_range():
    m = resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    cam, p = GradCAM(m, m.layer4)(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert p.shape == (2,)


def test_mask_metrics_perfect_overlap():
    mask = np.zeros((32, 32), np.uint8)
    mask[8:16, 8:16] = 255
    r = mask_metrics((mask > 0).astype(np.float32), mask)
    assert r["point_hit"]
    assert r["energy_in"] == pytest.approx(1.0)
    assert r["iou50"] == pytest.approx(1.0)
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torchvision.models import resnet18

from docguard_ai.vision.explain_kaggle import GradCAM, mask_metrics


def test_gradcam_shape_and_range():
    m = resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    cam, p = GradCAM(m, m.layer4)(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert p.shape == (2,)


def test_mask_metrics_perfect_overlap():
    mask = np.zeros((32, 32), np.uint8)
    mask[8:16, 8:16] = 255
    r = mask_metrics((mask > 0).astype(np.float32), mask)
    assert r["point_hit"]
    assert r["energy_in"] == pytest.approx(1.0)
    assert r["iou50"] == pytest.approx(1.0)
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torchvision.models import resnet18

from docguard_ai.vision.explain_kaggle import GradCAM, mask_metrics


def test_gradcam_shape_and_range():
    m = resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    cam, p = GradCAM(m, m.layer4)(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert p.shape == (2,)


def test_mask_metrics_perfect_overlap():
    mask = np.zeros((32, 32), np.uint8)
    mask[8:16, 8:16] = 255
    r = mask_metrics((mask > 0).astype(np.float32), mask)
    assert r["point_hit"]
    assert r["energy_in"] == pytest.approx(1.0)
    assert r["iou50"] == pytest.approx(1.0)
(PROJ / "docs/decisions/0003-selection-du-modele.md").write_text("""# ADR 0003 : sélection du modèle

Statut : validé sous réserve (une seed, un seul générateur, PNG non compressés)

## Résultats (AUC par image ; voir `docs/experiments.md`)
| Run | Val | Test |
|---|---|---|
| a2_patch224_r50 (référence) | 0,938 | 0,944 |
| a2_aug_r50 | 0,962 | 0,966 |
| a2_neg3_r50 | 0,965 | 0,972 |
| a2_neg3_aug_wd_r50 | 0,964 | 0,965 |

Erreur standard de l'AUC en test : environ 0,006. Les trois variantes sont indiscernables ;
le dernier run change deux paramètres à la fois.

## Décision
Champion : `a2_neg3_r50` (meilleur en validation et en test, le plus simple des trois).

## Vérifications faites (test, 607 paires, `export/scam-a/a2_neg3_r50/xai.json`)
- AUC train 0,942 / val 0,938 / test 0,944 pour la référence : pas de surapprentissage.
- AUC apparié par patch (même endroit, original contre falsifié) : 0,997 ; le falsifié a un meilleur
  score que l'original dans 100 % des 300 paires.
- Grad-CAM (layer3) : point maximal dans le masque 76 % (contrôle authentique 5,3 % ; hasard 9,7 %) ;
  énergie dans le masque 56 % (contrôle 8,9 %).
- Image entière : le patch de score maximum contient le centre de la falsification dans 82,9 % des
  cas (hasard 15,9 %) et chevauche la zone dans 95,1 % (hasard 22,0 %).
- AUC par taille de falsification : 0,928 (quart le plus petit) à 0,989 (quart le plus grand).

## Limites connues
- Un seul générateur (GPT-Image-2) ; aucune évaluation inter-générateur.
- Le modèle repère aussi des défauts de rendu du texte (ex. « ecemter » pour « ecember »).
- Formulaires (83 paires, source XFUND, falsifications de 0,04 % de surface en médiane) : AUC 0,870,
  18 % de faux positifs. Type de document, langue et taille sont confondus : pas d'attribution.
- Haute résolution : 12,2 % de faux positifs (agrégation par maximum sur plus de patchs).
- Robustesse à la compression JPEG et au redimensionnement : voir `robustness.csv`.
- Coût : environ 50 patchs par image en moyenne.

## Avant promotion en Staging
Résultats de robustesse, seconde seed, puis comparaison avec le ViT/DiT.
""", encoding="utf-8")
(PROJ / "docs/decisions/0003-selection-du-modele.md").write_text("""# ADR 0003 : sélection du modèle

Statut : validé sous réserve (une seed, un seul générateur, PNG non compressés)

## Résultats (AUC par image ; voir `docs/experiments.md`)
| Run | Val | Test |
|---|---|---|
| a2_patch224_r50 (référence) | 0,938 | 0,944 |
| a2_aug_r50 | 0,962 | 0,966 |
| a2_neg3_r50 | 0,965 | 0,972 |
| a2_neg3_aug_wd_r50 | 0,964 | 0,965 |

Erreur standard de l'AUC en test : environ 0,006. Les trois variantes sont indiscernables ;
le dernier run change deux paramètres à la fois.

## Décision
Champion : `a2_neg3_r50` (meilleur en validation et en test, le plus simple des trois).

## Vérifications faites (test, 607 paires, `export/scam-a/a2_neg3_r50/xai.json`)
- AUC train 0,942 / val 0,938 / test 0,944 pour la référence : pas de surapprentissage.
- AUC apparié par patch (même endroit, original contre falsifié) : 0,997 ; le falsifié a un meilleur
  score que l'original dans 100 % des 300 paires.
- Grad-CAM (layer3) : point maximal dans le masque 76 % (contrôle authentique 5,3 % ; hasard 9,7 %) ;
  énergie dans le masque 56 % (contrôle 8,9 %).
- Image entière : le patch de score maximum contient le centre de la falsification dans 82,9 % des
  cas (hasard 15,9 %) et chevauche la zone dans 95,1 % (hasard 22,0 %).
- AUC par taille de falsification : 0,928 (quart le plus petit) à 0,989 (quart le plus grand).

## Limites connues
- Un seul générateur (GPT-Image-2) ; aucune évaluation inter-générateur.
- Le modèle repère aussi des défauts de rendu du texte (ex. « ecemter » pour « ecember »).
- Formulaires (83 paires, source XFUND, falsifications de 0,04 % de surface en médiane) : AUC 0,870,
  18 % de faux positifs. Type de document, langue et taille sont confondus : pas d'attribution.
- Haute résolution : 12,2 % de faux positifs (agrégation par maximum sur plus de patchs).
- Robustesse à la compression JPEG et au redimensionnement : voir `robustness.csv`.
- Coût : environ 50 patchs par image en moyenne.

## Avant promotion en Staging
Résultats de robustesse, seconde seed, puis comparaison avec le ViT/DiT.
""", encoding="utf-8")
from pathlib import Path
D = PROJ / "docs/decisions"; D.mkdir(parents=True, exist_ok=True)

(D / "0001-donnees-et-protocole.md").write_text("""# ADR 0001 : données, classes et protocole d'évaluation

Statut : accepté

## Contexte
AIForge-Doc v2.0 contient 3 066 paires (document falsifié, original, masque de la zone
modifiée), générées avec GPT-Image-2. Documents : tickets (86 %) et formulaires (14 %), 9 langues.

## Décision
- Classes : 1 = falsifié (`images/`), 0 = authentique (`authentic/`). 6 132 images, 50/50.
- `group_id` = `authentic_sha256` : 3 035 groupes pour 3 066 paires (25 originaux falsifiés
  plusieurs fois, 3 au maximum). Un groupe ne traverse jamais deux splits.
- Split : split officiel conservé ; 6 groupes présents dans les deux splits officiels sont
  placés en train ; la validation est 15 % du train, tirée par groupe (seed 42).
  Résultat : train 4 182, val 736, test 1 214 images.
- Sélection de modèle et seuil de décision sur la validation uniquement. Le test sert à
  rapporter les résultats.
- Aucun débruitage ni JPEG dans le cache : ils effacent les traces de retouche. Cache en `.npy`.
- Les masques servent à placer les patchs d'entraînement et à évaluer l'explicabilité. Ils ne
  sont jamais utilisés à l'inférence.

## Contrôles effectués (`reports/validation_report.json`)
0 fichier manquant ou illisible, 0 masque vide, 0 paire identique, écart de pixels hors masque
égal à 0. Aucun pixel vert détecté sur 60 paires (le README mentionne un marqueur vert : à
confirmer par Grad-CAM).
""", encoding="utf-8")

(D / "0003-selection-du-modele.md").write_text("""# ADR 0003 : sélection du modèle

Statut : validé sous réserve (une seed, un seul générateur, PNG non compressés)

## Résultats (AUC par image ; voir `docs/experiments.md`)
| Run | Val | Test |
|---|---|---|
| a2_patch224_r50 (référence) | 0,938 | 0,944 |
| a2_aug_r50 | 0,962 | 0,966 |
| a2_neg3_r50 | 0,965 | 0,972 |
| a2_neg3_aug_wd_r50 | 0,964 | 0,965 |

Erreur standard de l'AUC en test : environ 0,006. Les trois variantes sont indiscernables ;
le dernier run change deux paramètres à la fois.

## Décision
Champion : `a2_neg3_r50` (meilleur en validation et en test, le plus simple des trois).

## Vérifications faites (test, 607 paires, `export/scam-a/a2_neg3_r50/xai.json`)
- AUC train 0,942 / val 0,938 / test 0,944 pour la référence : pas de surapprentissage.
- AUC apparié par patch (même endroit, original contre falsifié) : 0,997 ; le falsifié a un meilleur
  score que l'original dans 100 % des 300 paires.
- Grad-CAM (layer3) : point maximal dans le masque 76 % (contrôle authentique 5,3 % ; hasard 9,7 %) ;
  énergie dans le masque 56 % (contrôle 8,9 %).
- Image entière : le patch de score maximum contient le centre de la falsification dans 82,9 % des
  cas (hasard 15,9 %) et chevauche la zone dans 95,1 % (hasard 22,0 %).
- AUC par taille de falsification : 0,928 (quart le plus petit) à 0,989 (quart le plus grand).

## Limites connues
- Un seul générateur (GPT-Image-2) ; aucune évaluation inter-générateur.
- Le modèle repère aussi des défauts de rendu du texte (ex. « ecemter » pour « ecember »).
- Formulaires (83 paires, source XFUND, falsifications de 0,04 % de surface en médiane) : AUC 0,870,
  18 % de faux positifs. Type de document, langue et taille sont confondus : pas d'attribution.
- Haute résolution : 12,2 % de faux positifs (agrégation par maximum sur plus de patchs).
- Robustesse à la compression JPEG et au redimensionnement : voir `robustness.csv`.
- Coût : environ 50 patchs par image en moyenne.

## Avant promotion en Staging
Résultats de robustesse, seconde seed, puis comparaison avec le ViT/DiT.
""", encoding="utf-8")

print(sorted(p.name for p in D.iterdir()))
%%writefile /kaggle/working/project/src/docguard_ai/models/robustness.py
"""Robustesse aux transformations de la chaîne réelle (JPEG, perte de résolution)."""
from __future__ import annotations

import cv2
import numpy as np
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
from docguard_ai.models import robustness as rb

cases = {"original": None, "jpeg_q95": rb.jpeg(95), "jpeg_q85": rb.jpeg(85), "jpeg_q70": rb.jpeg(70),
         "rescale_0.75": rb.rescale(0.75), "rescale_0.5": rb.rescale(0.5)}
rob = rb.evaluate_cases(model, IDX_TEST, DATA_ROOT, cases, thr, n_pairs=200, device=dev)
rob.round(4).to_csv(RUN / "robustness.csv", index=False)
display(rob.round(4))   # le seuil reste celui de la validation : on ne le re-règle pas

# hypothèse : plus de patchs = plus de faux positifs (agrégation par maximum)
loc = pd.read_csv(RUN / "localisation.csv")
sc = pd.read_csv(RUN / "test_scores_a2_neg3_r50.csv")
a = sc[sc.label == 0].merge(loc[["pair_id", "n_patches"]], on="pair_id")
a["nb_patchs"] = pd.qcut(a.n_patches, 4, duplicates="drop")
display(a.groupby("nb_patchs", observed=True).score_max.agg(n="size", faux_positifs=lambda s: (s >= thr).mean()))
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
from docguard_ai.models.robustness import jpeg, rescale


def test_transforms_keep_shape_and_change_pixels():
    rng = np.random.default_rng(0)
    img = (rng.random((120, 90, 3)) * 255).astype(np.uint8)
    for f in (jpeg(70), rescale(0.5)):
        out = f(img)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert not np.array_equal(out, img)
import json, time, timm, torch, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from docguard_ai.models import cnn_kaggle as ck
from docguard_ai.vision import patch_variants as pv

NAME, EPOCHS, FREEZE, PATIENCE = "vit_s16_neg3", 8, 1, 3
IDX_TRAIN, IDX_VAL = CACHE / "index_train.csv", CACHE / "index_val.csv"
OUT = EXPORT / "scam-b" / NAME; OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42); np.random.seed(42)

model = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=1, drop_rate=0.1).to(dev)
head = list(model.head.parameters()); head_ids = {id(p) for p in head}
body = [p for p in model.parameters() if id(p) not in head_ids]
opt = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": body, "lr": 5e-5}], weight_decay=1e-4)
steps = EPOCHS * 1  # le scheduler est mis à jour par epoch
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
lossf = torch.nn.BCEWithLogitsLoss()

PatchDS = pv.make_patch_ds(n_neg=3, aug=False)
train_ds = PatchDS(IDX_TRAIN, DATA_ROOT, 224, True, 42)

def val_auc():
    s, y = ck.predict_images_grid(model, ck.GridDS(IDX_VAL, DATA_ROOT, 224, 224), dev, 4)
    return roc_auc_score(y, s["max"]), s["max"], y

best, best_ep, bad, t0 = -1, 0, 0, time.time()
for ep in range(EPOCHS):
    train_ds.epoch = ep
    for p in body: p.requires_grad_(ep >= FREEZE)          # gel du backbone au 1er epoch
    dl = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, drop_last=True)
    model.train(); tot = 0
    for x, t in dl:
        x, t = x.to(dev), t.to(dev)
        with torch.autocast(device_type=dev, enabled=dev == "cuda"):
            loss = lossf(model(x).squeeze(1).float(), t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item()
    sched.step()
    auc, _, _ = val_auc()
    print(f"epoch {ep}  loss {tot/len(dl):.4f}  val_image_auc {auc:.4f}")
    if auc > best:
        best, best_ep, bad = auc, ep, 0
        torch.save(model.state_dict(), OUT / f"{NAME}.pt")
    else:
        bad += 1
        if bad >= PATIENCE: break

model.load_state_dict(torch.load(OUT / f"{NAME}.pt")); model.eval()

# seuil choisi sur la validation (F1 max), puis test
_, sv, yv = val_auc()
grid = np.unique(sv)
thr_v = float(grid[np.argmax([f1_score(yv, sv >= g) for g in grid])])
st, yt = ck.predict_images_grid(model, ck.GridDS(IDX_TEST, DATA_ROOT, 224, 224), dev, 4)
st = st["max"]
m = {"val_image_auc_max": float(best), "test_auc": float(roc_auc_score(yt, st)),
     "test_accuracy": float(accuracy_score(yt, st >= thr_v)), "test_f1": float(f1_score(yt, st >= thr_v)),
     "threshold": thr_v, "best_epoch": best_ep, "train_seconds": time.time() - t0}
pd.DataFrame({"label": yt, "score_max": st}).to_csv(OUT / f"test_scores_{NAME}.csv", index=False)
(OUT / "run.json").write_text(json.dumps({
    "experiment": "scam-b", "run_name": NAME,
    "params": {"mode": "patch", "model": "vit_small_patch16_224", "n_neg": 3, "aug": False, "wd": 1e-4, "seed": 42},
    "metrics": m, "tags": {}}, indent=2))
print({k: round(v, 4) for k, v in m.items()})

# régénère le journal
from docguard_ai.tracking.report import build
build(EXPORT, PROJ / "docs/experiments.md")
%%writefile /kaggle/working/project/src/docguard_ai/models/vit_kaggle.py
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
    import timm   # import tardif : les tests locaux n'ont pas besoin de timm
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
import sys, json, torch, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

PROJ = Path("/kaggle/working/project"); sys.path.insert(0, str(PROJ / "src"))
DATA_ROOT = next(Path("/kaggle/input").rglob("dataset_info.json")).parent
CACHE, EXPORT, FIG = Path("/kaggle/working/cache"), Path("/kaggle/working/export"), PROJ / "reports/figures"
IDX_TEST = CACHE / "index_test.csv"
dev = "cuda" if torch.cuda.is_available() else "cpu"

from docguard_ai.models import vit_kaggle as vk, subgroups as sg, robustness as rb
from docguard_ai.vision import explain_kaggle as xk
from docguard_ai.tracking.report import build

# --- 1. entraînement (même protocole que a2_neg3_r50) ---
res = vk.train_vit(dict(name="vit_s16_neg3"), DATA_ROOT, CACHE, EXPORT, device=dev)
# seconde seed (≈ même durée) : vk.train_vit(dict(name="vit_s16_neg3_seed7", seed=7), ...)
model, RUN, thr = res["model"], res["out"], res["metrics"]["threshold"]
print({k: round(v, 4) for k, v in res["metrics"].items()})

xai = {"threshold": thr}

# --- 2. localisation sur l'image entière (sans masque à l'inférence) ---
loc = xk.localize(model, IDX_TEST, DATA_ROOT, n=None, device=dev)
xai["localisation"] = xk.summarize_loc(loc, thr)
loc.to_csv(RUN / "localisation.csv", index=False)
print("\n=== Localisation ===")
for k, v in xai["localisation"].items():
    print(f"{k:42s} {v:.4f}" if isinstance(v, float) else f"{k:42s} {v}")

# --- 3. sous-groupes (IC bootstrap par paire) ---
tab = sg.subgroup_table(RUN / "test_scores_vit_s16_neg3.csv", IDX_TEST, thr)
tab.round(4).to_csv(RUN / "subgroups.csv", index=False)
sg.plot_subgroups(tab, FIG / "subgroups_auc_vit.png")
display(tab.round(3))

# --- 4. robustesse JPEG / rééchelonnage (seuil de validation, non re-réglé) ---
cases = {"original": None, "jpeg_q95": rb.jpeg(95), "jpeg_q85": rb.jpeg(85), "jpeg_q70": rb.jpeg(70),
         "rescale_0.75": rb.rescale(0.75), "rescale_0.5": rb.rescale(0.5)}
rob = rb.evaluate_cases(model, IDX_TEST, DATA_ROOT, cases, thr, n_pairs=200, device=dev)
rob.round(4).to_csv(RUN / "robustness.csv", index=False)
display(rob.round(4))

# --- 5. comparaison avec le champion ResNet50 + journal ---
R50 = EXPORT / "scam-a" / "a2_neg3_r50"
m50 = json.loads((R50 / "run.json").read_text())["metrics"]
rob50 = pd.read_csv(R50 / "robustness.csv") if (R50 / "robustness.csv").exists() else None
cmp = pd.DataFrame([{"modèle": "ResNet50 (a2_neg3_r50)", **{k: round(m50[k], 4) for k in ("val_image_auc_max", "test_auc", "test_accuracy", "test_f1")}},
                    {"modèle": "ViT-S/16 (vit_s16_neg3)", **{k: round(res["metrics"][k], 4) for k in ("val_image_auc_max", "test_auc", "test_accuracy", "test_f1")}}])
display(cmp)
if rob50 is not None:
    display(rob50.merge(rob, on="cas", suffixes=("_r50", "_vit")).round(3))

(RUN / "xai.json").write_text(json.dumps(xai, indent=2))
build(EXPORT, PROJ / "docs/experiments.md")
print((PROJ / "docs/experiments.md").read_text()[-1500:])
import sys, json, torch, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

PROJ = Path("/kaggle/working/project"); sys.path.insert(0, str(PROJ / "src"))
DATA_ROOT = next(Path("/kaggle/input").rglob("dataset_info.json")).parent
CACHE, EXPORT, FIG = Path("/kaggle/working/cache"), Path("/kaggle/working/export"), PROJ / "reports/figures"
IDX_TEST = CACHE / "index_test.csv"
dev = "cuda" if torch.cuda.is_available() else "cpu"

from docguard_ai.models import vit_kaggle as vk, subgroups as sg, robustness as rb
from docguard_ai.vision import explain_kaggle as xk
from docguard_ai.tracking.report import build

# --- 1. entraînement (même protocole que a2_neg3_r50) ---
res = vk.train_vit(dict(name="vit_s16_neg3"), DATA_ROOT, CACHE, EXPORT, device=dev)
# seconde seed (≈ même durée) : vk.train_vit(dict(name="vit_s16_neg3_seed7", seed=7), ...)
model, RUN, thr = res["model"], res["out"], res["metrics"]["threshold"]
print({k: round(v, 4) for k, v in res["metrics"].items()})

xai = {"threshold": thr}

# --- 2. localisation sur l'image entière (sans masque à l'inférence) ---
loc = xk.localize(model, IDX_TEST, DATA_ROOT, n=None, device=dev)
xai["localisation"] = xk.summarize_loc(loc, thr)
loc.to_csv(RUN / "localisation.csv", index=False)
print("\n=== Localisation ===")
for k, v in xai["localisation"].items():
    print(f"{k:42s} {v:.4f}" if isinstance(v, float) else f"{k:42s} {v}")

# --- 3. sous-groupes (IC bootstrap par paire) ---
tab = sg.subgroup_table(RUN / "test_scores_vit_s16_neg3.csv", IDX_TEST, thr)
tab.round(4).to_csv(RUN / "subgroups.csv", index=False)
sg.plot_subgroups(tab, FIG / "subgroups_auc_vit.png")
display(tab.round(3))

# --- 4. robustesse JPEG / rééchelonnage (seuil de validation, non re-réglé) ---
cases = {"original": None, "jpeg_q95": rb.jpeg(95), "jpeg_q85": rb.jpeg(85), "jpeg_q70": rb.jpeg(70),
         "rescale_0.75": rb.rescale(0.75), "rescale_0.5": rb.rescale(0.5)}
rob = rb.evaluate_cases(model, IDX_TEST, DATA_ROOT, cases, thr, n_pairs=200, device=dev)
rob.round(4).to_csv(RUN / "robustness.csv", index=False)
display(rob.round(4))

# --- 5. comparaison avec le champion ResNet50 + journal ---
R50 = EXPORT / "scam-a" / "a2_neg3_r50"
m50 = json.loads((R50 / "run.json").read_text())["metrics"]
rob50 = pd.read_csv(R50 / "robustness.csv") if (R50 / "robustness.csv").exists() else None
cmp = pd.DataFrame([{"modèle": "ResNet50 (a2_neg3_r50)", **{k: round(m50[k], 4) for k in ("val_image_auc_max", "test_auc", "test_accuracy", "test_f1")}},
                    {"modèle": "ViT-S/16 (vit_s16_neg3)", **{k: round(res["metrics"][k], 4) for k in ("val_image_auc_max", "test_auc", "test_accuracy", "test_f1")}}])
display(cmp)
if rob50 is not None:
    display(rob50.merge(rob, on="cas", suffixes=("_r50", "_vit")).round(3))

(RUN / "xai.json").write_text(json.dumps(xai, indent=2))
build(EXPORT, PROJ / "docs/experiments.md")
print((PROJ / "docs/experiments.md").read_text()[-1500:])
!cd /kaggle/working/project && python -m pytest -q tests/test_vit_kaggle.py 2>&1 | tail -3
!cd /kaggle/working && rm -f deliverable.zip && zip -rq deliverable.zip export project/docs project/src project/tests project/data/metadata project/data/features project/reports && ls -lh deliverable.zip
!cd /kaggle/working/project && python -m pytest -q tests/test_vit_kaggle.py 2>&1 | tail -3
!cd /kaggle/working && rm -f deliverable.zip && zip -rq deliverable.zip export project/docs project/src project/tests project/data/metadata project/data/features project/reports && ls -lh deliverable.zip
!cd /kaggle/working && rm -f deliverable.zip && zip -rq deliverable.zip export project -x "*/__pycache__/*" "*.pyc" "project/.git/*" && ls -lh deliverable.zip

import zipfile
names = zipfile.ZipFile("/kaggle/working/deliverable.zip").namelist()
must = ["src/docguard_ai/models/cnn_kaggle.py", "src/docguard_ai/models/vit_kaggle.py",
        "src/docguard_ai/vision/patch_variants.py", "src/docguard_ai/vision/explain_kaggle.py",
        "src/docguard_ai/models/subgroups.py", "src/docguard_ai/models/robustness.py",
        "src/docguard_ai/tracking/report.py", "docs/experiments.md",
        "docs/decisions/0004-comparaison-vit.md", "export/scam-b/vit_s16_neg3/run.json",
        "export/scam-a/a2_neg3_r50/run.json"]
for f in must:
    print("OK     " if any(n.endswith(f) for n in names) else "MANQUE ", f)
# 1. Code de toutes les cellules exécutées (orchestration comprise), sauvegardé dans le projet
%history -f /kaggle/working/project/notebook_history.py

# 2. Environnement exact, pour pouvoir tout relancer
!pip freeze > /kaggle/working/project/requirements_kaggle.txt

# 3. Zip de TOUT le contenu de /kaggle/working (le zip s'exclut lui-même)
!cd /kaggle/working && rm -f deliverable.zip && zip -rq deliverable.zip . -x "deliverable.zip" "*/__pycache__/*" && ls -lh deliverable.zip

# 4. Vérification : nombre de fichiers et fichiers clés
import zipfile
z = zipfile.ZipFile("/kaggle/working/deliverable.zip")
names = z.namelist()
print(len(names), "entrées dans le zip")
must = ["src/docguard_ai/models/cnn_kaggle.py", "src/docguard_ai/models/vit_kaggle.py",
        "src/docguard_ai/vision/patch_variants.py", "src/docguard_ai/vision/explain_kaggle.py",
        "src/docguard_ai/models/subgroups.py", "src/docguard_ai/models/robustness.py",
        "src/docguard_ai/tracking/report.py", "docs/experiments.md", "notebook_history.py",
        "export/scam-a/a2_neg3_r50/run.json", "export/scam-b/vit_s16_neg3/run.json"]
for f in must:
    print("OK     " if any(n.endswith(f) for n in names) else "MANQUE ", f)
