"""Modèles ML classiques + évaluation (CV groupée puis test)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
