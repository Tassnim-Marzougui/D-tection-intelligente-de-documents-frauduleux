"""API DocGuard : /predict, /history, /health, /metrics (Swagger sur /docs)."""
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from docguard_ai.inference.onnx_infer import OnnxDetector

MODEL_DIR = os.getenv("MODEL_DIR", "export/onnx/scam-a/a2_neg3_r50")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "docguard")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

# --------------------------------------------------------------- métriques Prometheus
PREDICTIONS = Counter("docguard_predictions_total", "Prédictions", ["verdict"])
ERRORS = Counter("docguard_errors_total", "Erreurs", ["kind"])
LATENCY = Histogram("docguard_predict_seconds", "Durée de /predict",
                    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30))
SCORES = Histogram("docguard_score", "Score d'image", buckets=[i / 10 for i in range(11)])
PATCHES = Histogram("docguard_n_patches", "Patchs par image", buckets=(1, 5, 10, 25, 50, 100, 200))

# --------------------------------------------------------------- logs
log = logging.getLogger("uvicorn.error")

pred_log = logging.getLogger("docguard.predictions")      # une ligne JSON par événement
if not pred_log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    pred_log.addHandler(_h)
    pred_log.setLevel(logging.INFO)
    pred_log.propagate = False


def _event(level: str, **fields):
    fields = {"ts": datetime.now(timezone.utc).isoformat(), **fields}
    getattr(pred_log, level)(json.dumps(fields, default=str))


def _connect_mongo():
    """Retourne la collection 'predictions', ou None si MongoDB est injoignable."""
    try:
        from pymongo import MongoClient
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        return client[MONGO_DB]["predictions"]
    except Exception as e:
        log.warning("MongoDB indisponible (%s) : %s", MONGO_URI, e)
        return None


def create_app(detector=None, collection=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.detector is None:
            app.state.detector = OnnxDetector(MODEL_DIR)
        if app.state.collection is None:
            app.state.collection = _connect_mongo()
        yield

    app = FastAPI(title="DocGuard AI", version="0.1.0", lifespan=lifespan,
                  description="Détection de falsification locale dans des documents (ONNX, patchs 224).")
    app.state.detector, app.state.collection = detector, collection
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    def get_collection():
        """Retente la connexion si MongoDB n'était pas prêt au démarrage."""
        if app.state.collection is None:
            app.state.collection = _connect_mongo()
        return app.state.collection

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health():
        d = app.state.detector
        return {"status": "ok" if d else "loading", "model": getattr(d, "name", None),
                "threshold": getattr(d, "thr", None), "mongo": get_collection() is not None}

    @app.post("/predict")
    def predict(file: UploadFile = File(...)):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            ERRORS.labels("too_large").inc()
            _event("warning", event="error", kind="too_large", file=file.filename)
            raise HTTPException(413, f"Fichier trop gros (max {MAX_BYTES // 2**20} Mo)")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            ERRORS.labels("unreadable").inc()
            _event("warning", event="error", kind="unreadable", file=file.filename)
            raise HTTPException(400, "Image illisible")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # même décodage qu'à l'entraînement

        t0 = time.perf_counter()
        try:
            res = app.state.detector.predict(rgb)
        except Exception as e:
            ERRORS.labels("inference").inc()
            _event("error", event="error", kind="inference", file=file.filename, detail=str(e))
            raise HTTPException(500, "Erreur d'inférence")
        dt = time.perf_counter() - t0
        res.update(filename=file.filename, width=int(rgb.shape[1]), height=int(rgb.shape[0]),
                   latency_ms=round(dt * 1000, 1))

        LATENCY.observe(dt)
        SCORES.observe(res["score"])
        PATCHES.observe(res["n_patches"])
        PREDICTIONS.labels("forged" if res["forged"] else "authentic").inc()
        _event("info", event="prediction", file=file.filename, score=round(res["score"], 4),
               forged=res["forged"], n_patches=res["n_patches"], latency_ms=res["latency_ms"],
               width=res["width"], height=res["height"])

        col = get_collection()
        if col is not None:                                  # l'historique ne doit jamais bloquer la prédiction
            try:
                doc = {**res, "sha256": hashlib.sha256(data).hexdigest(),
                       "created_at": datetime.now(timezone.utc)}
                res["id"] = str(col.insert_one(doc).inserted_id)
            except Exception as e:
                ERRORS.labels("mongo_write").inc()
                _event("error", event="error", kind="mongo_write", detail=str(e))
                app.state.collection = None                  # forcera une reconnexion à la prochaine requête
        return res

    @app.get("/history")
    def history(limit: int = 20):
        col = get_collection()
        if col is None:
            raise HTTPException(503, "MongoDB indisponible")
        out = []
        for d in col.find().sort("created_at", -1).limit(max(1, min(limit, 200))):
            d["id"] = str(d.pop("_id"))
            d["created_at"] = d["created_at"].isoformat()
            out.append(d)
        return out

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
