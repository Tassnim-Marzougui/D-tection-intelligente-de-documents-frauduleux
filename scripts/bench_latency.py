"""Compare threads ONNX et taille de lot sur la plus grande image locale (hors Docker)."""
import os
import time
from pathlib import Path

import cv2

from docguard_ai.inference.onnx_infer import OnnxDetector

MODEL = "export/onnx/scam-a/a2_neg3_r50"
imgs = [p for p in Path("data/aiforge_test").rglob("*.png")]
big = max(imgs, key=lambda p: p.stat().st_size)
rgb = cv2.cvtColor(cv2.imread(str(big)), cv2.COLOR_BGR2RGB)
print(big.name, rgb.shape, "| cœurs :", os.cpu_count())
for threads in (0, 2, 4, 8):
    det = OnnxDetector(MODEL, threads=threads)
    det.predict(rgb[:448, :448])                      # échauffement
    for bs in (8, 32, 64):
        t = time.perf_counter()
        r = det.predict(rgb, bs=bs)
        print(f"threads={threads or 'auto'} bs={bs:3d} patchs={r['n_patches']} {time.perf_counter() - t:5.1f} s")
