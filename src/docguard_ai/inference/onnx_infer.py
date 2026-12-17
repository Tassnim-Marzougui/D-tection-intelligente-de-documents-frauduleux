"""Inférence ONNX : grille de patchs 224, score d'image = max des scores patch."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # confirmé par tests/test_preproc_parity.py
STD = np.array([0.229, 0.224, 0.225], np.float32)


def pad_to(img: np.ndarray, P: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h >= P and w >= P:
        return img
    return cv2.copyMakeBorder(img, 0, max(0, P - h), 0, max(0, P - w),
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def grid_origins(H: int, W: int, P: int) -> list[tuple[int, int]]:
    ys, xs = list(range(0, H - P + 1, P)), list(range(0, W - P + 1, P))
    if ys[-1] != H - P:
        ys.append(H - P)
    if xs[-1] != W - P:
        xs.append(W - P)
    return [(x, y) for y in ys for x in xs]


def patch_to_array(patch: np.ndarray) -> np.ndarray:
    return ((patch.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def to_batch(img: np.ndarray, P: int = 224):
    img = pad_to(img, P)
    H, W = img.shape[:2]
    origins = grid_origins(H, W, P)
    batch = np.stack([patch_to_array(img[y:y + P, x:x + P]) for x, y in origins])
    return batch, origins


class OnnxDetector:
    def __init__(self, model_dir, threads: int = 0):
        import onnxruntime as ort

        d = Path(model_dir)
        self.cfg = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(d / "model.onnx"), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.P = int(self.cfg.get("input_size", 224))
        self.thr = float(self.cfg["threshold"])
        self.name = self.cfg["model"]

    def predict(self, rgb: np.ndarray, bs: int = 32) -> dict:
        x, origins = to_batch(rgb, self.P)
        logits = np.concatenate([
            self.sess.run(None, {self.input_name: x[i:i + bs]})[0].ravel()
            for i in range(0, len(x), bs)
        ])
        p = 1.0 / (1.0 + np.exp(-logits))
        j = int(p.argmax())
        ox, oy = origins[j]
        return {
            "score": float(p[j]),
            "forged": bool(p[j] >= self.thr),
            "threshold": self.thr,
            "n_patches": int(len(p)),
            "suspect_box": {"x": ox, "y": oy, "w": self.P, "h": self.P},
            "model": self.name,
        }
