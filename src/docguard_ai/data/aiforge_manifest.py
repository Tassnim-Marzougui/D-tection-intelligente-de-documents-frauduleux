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
