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
