"""Envoie des images à /predict. --degrade : recompression JPEG qualité 30 (simule une dérive)."""
import argparse
import random
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/aiforge_test")
ap.add_argument("--api", default="http://127.0.0.1:8000")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--quality", type=int, default=30)
ap.add_argument("--degrade", action="store_true")
a = ap.parse_args()

files = [p for p in Path(a.dir).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and "masks" not in p.parts]
if not files:
    raise SystemExit("aucune image dans " + a.dir)
random.seed(0)
rows = []
with httpx.Client(timeout=120) as c:
    for i, p in enumerate(random.sample(files, min(a.n, len(files))), 1):
        data = p.read_bytes()
        if a.degrade:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1].tobytes()
        r = c.post(f"{a.api}/predict", files={"file": (p.name, data)})
        j = r.json()
        is_auth = "authentic" in p.parts
        rows.append((is_auth, j.get("score"), j.get("forged")))
        print(i, "authentique" if is_auth else "falsifie   ", p.name, r.status_code, j.get("score"), j.get("forged"))
        time.sleep(0.2)

ok = [r for r in rows if r[1] is not None]
f = [r for r in ok if not r[0]]
au = [r for r in ok if r[0]]
print("\n=== Bilan", "(JPEG qualité %d)" % a.quality if a.degrade else "(images d'origine)", "===")
if f:
    print(f"falsifiées : {len(f)} images, détectées {sum(1 for r in f if r[2])} (rappel {sum(1 for r in f if r[2]) / len(f):.2f}), "
          f"score moyen {np.mean([r[1] for r in f]):.3f}")
if au:
    print(f"authentiques : {len(au)} images, signalées à tort {sum(1 for r in au if r[2])} "
          f"(faux positifs {sum(1 for r in au if r[2]) / len(au):.2f}), score moyen {np.mean([r[1] for r in au]):.3f}")
