"""Leakage-aware fraud detection utilities for FraudShield."""
from __future__ import annotations
import hashlib, os, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, roc_auc_score, precision_recall_curve, roc_curve, brier_score_loss)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv?download=true"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
RANDOM_STATE = 42
TARGET_COLUMN = "Class"

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()

def _get_dataset_path() -> Path:
    cache = Path(os.environ.get("FRAUDSHIELD_CACHE", Path.home() / ".cache" / "fraudshield"))
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / "creditcard.csv"
    if destination.exists() and _sha256(destination) == DATA_SHA256: return destination
    destination.unlink(missing_ok=True)
    fd, name = tempfile.mkstemp(prefix="creditcard-", suffix=".part", dir=cache); os.close(fd)
    temporary = Path(name); digest = hashlib.sha256()
    try:
        with requests.get(DATA_URL, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk: output.write(chunk); digest.update(chunk)
        if digest.hexdigest() != DATA_SHA256: raise ValueError("Dataset checksum verification failed; refusing to load altered data.")
        temporary.replace(destination)
    finally: temporary.unlink(missing_ok=True)
    return destination

def load_transactions() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(_get_dataset_path())
    frame = frame.loc[:, ~frame.columns.astype(str).str.match(r"^Unnamed:")]
    if TARGET_COLUMN not in frame: raise ValueError("Dataset missing expected 'Class' target column.")
    y = pd.to_numeric(frame.pop(TARGET_COLUMN), errors="raise").astype("int8")
    X = frame.apply(pd.to_numeric, errors="raise")
    if X.isna().any().any() or y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Dataset must have complete numeric features and binary labels 0/1.")
    return X, y

def build_models() -> dict[str, Pipeline]:
    """Four baseline families with imbalance-aware training configurations."""
    return {
        "Logistic regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(class_weight="balanced", max_iter=1200, random_state=RANDOM_STATE))]),
        "Random forest": Pipeline([("model", RandomForestClassifier(n_estimators=160, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE))]),
        "Extra Trees": Pipeline([("model", ExtraTreesClassifier(n_estimators=160, max_depth=16, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))]),
        "HistGradientBoosting": Pipeline([("model", HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=20, l2_regularization=1.0, random_state=RANDOM_STATE))]),
    }

def split_data(X: pd.DataFrame, y: pd.Series):
    """Return disjoint stratified train/validation/test sets in a 60/20/20 ratio."""
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=.40, random_state=RANDOM_STATE, stratify=y)
    X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=.50, random_state=RANDOM_STATE, stratify=y_temp)
    return X_train, X_valid, X_test, y_train, y_valid, y_test

def _cost(y_true, y_pred, fp_cost: float, fn_cost: float) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp * fp_cost + fn * fn_cost)

def select_threshold(y_valid, probabilities, strategy: str = "f1", target_recall: float = .90,
                     false_positive_cost: float = 1., false_negative_cost: float = 100.) -> float:
    """Select threshold on validation data only: default, F1, recall target, or supplied costs."""
    y, p = np.asarray(y_valid, dtype=int), np.asarray(probabilities, dtype=float)
    if strategy == "default": return .5
    if strategy not in {"f1", "recall", "cost"}: raise ValueError("strategy must be default, f1, recall, or cost")
    thresholds = np.unique(np.r_[0., p, 1.])
    if strategy == "recall":
        choices = [t for t in thresholds if recall_score(y, p >= t, zero_division=0) >= target_recall]
        return float(max(choices)) if choices else 0.
    if strategy == "cost":
        if false_positive_cost < 0 or false_negative_cost < 0: raise ValueError("Costs must be non-negative")
        return float(min(thresholds, key=lambda t: _cost(y, p >= t, false_positive_cost, false_negative_cost)))
    precision, recall, ts = precision_recall_curve(y, p)
    if not len(ts): return .5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(ts[int(np.argmax(f1))])

def evaluate_probabilities(y_true, probabilities, threshold: float, fp_cost: float = 1., fn_cost: float = 100.) -> dict[str, Any]:
    y, p = np.asarray(y_true, dtype=int), np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pc, rc, pt = precision_recall_curve(y, p); fpr, tpr, rt = roc_curve(y, p)
    return {"average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)), "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "brier_score": float(brier_score_loss(y, p)), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_alerts": int(fp), "missed_frauds": int(fn), "estimated_cost": _cost(y, pred, fp_cost, fn_cost), "threshold": float(threshold),
        "pr_curve": {"precision": pc.tolist(), "recall": rc.tolist(), "thresholds": pt.tolist()},
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": rt.tolist()},
        "probabilities": p, "predictions": pred}

def evaluate_model(model: Pipeline, X, y, threshold: float = .5) -> dict[str, Any]:
    return evaluate_probabilities(y, model.predict_proba(X)[:, 1], threshold)

@dataclass
class TrainedRun:
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    models: dict[str, Pipeline]
    validation_probabilities: dict[str, np.ndarray]
    test_probabilities: dict[str, np.ndarray]
    ranking: pd.DataFrame

def train_and_compare(X: pd.DataFrame, y: pd.Series) -> TrainedRun:
    """Fit on train, rank/select on validation, and report untouched test-set metrics."""
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(X, y)
    models, valid_probs, test_probs, rows = build_models(), {}, {}, []
    for name, model in models.items():
        model.fit(X_train, y_train)
        vp, tp = model.predict_proba(X_valid)[:, 1], model.predict_proba(X_test)[:, 1]
        valid_probs[name], test_probs[name] = vp, tp
        threshold = select_threshold(y_valid, vp, "f1")
        metrics = evaluate_probabilities(y_test, tp, threshold)
        rows.append({"Model": name, "Validation PR-AUC": average_precision_score(y_valid, vp), "Test PR-AUC": metrics["average_precision"],
            "Test ROC-AUC": metrics["roc_auc"], "F1-selected threshold (validation)": threshold,
            "Test precision": metrics["precision"], "Test recall": metrics["recall"], "Test F1": metrics["f1"], "Test F2": metrics["f2"]})
    ranking = pd.DataFrame(rows).sort_values("Validation PR-AUC", ascending=False).reset_index(drop=True)
    return TrainedRun(X_valid, y_valid, X_test, y_test, models, valid_probs, test_probs, ranking)

def validate_upload(upload: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Validate unlabeled inference CSV schema and align feature columns to training order."""
    if upload.empty: raise ValueError("The uploaded CSV has no rows.")
    if TARGET_COLUMN in upload.columns: upload = upload.drop(columns=[TARGET_COLUMN])
    missing, extra = sorted(set(feature_columns)-set(upload.columns)), sorted(set(upload.columns)-set(feature_columns))
    if missing or extra: raise ValueError(f"Feature columns must match training data. Missing: {missing[:8] or 'none'}; extra: {extra[:8] or 'none'}.")
    aligned = upload[feature_columns].apply(pd.to_numeric, errors="coerce")
    if aligned.isna().any().any() or not np.isfinite(aligned.to_numpy()).all(): raise ValueError("All feature values must be finite numbers; check blanks and non-numeric cells.")
    return aligned
