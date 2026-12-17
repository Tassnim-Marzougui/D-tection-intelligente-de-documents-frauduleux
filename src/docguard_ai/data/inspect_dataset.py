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
        for line in lines[:3]:
            print(line.strip()[:600])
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
