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
