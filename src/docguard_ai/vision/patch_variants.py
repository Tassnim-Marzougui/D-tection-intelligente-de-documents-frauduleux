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
