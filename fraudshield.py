"""Core data and modeling functions for FraudShield.

Data: the public European credit-card fraud CSV mirrored on Hugging Face.
The downloaded file is checked against its repository LFS SHA-256 before use.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv?download=true"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
DATA_SIZE = 150_828_752
DOWNLOAD_CHUNK_SIZE = 4 * 1024 * 1024
RANDOM_STATE = 42


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_dataset_path() -> Path:
    """Resume a chunked download into the user cache and verify the file hash."""
    cache_dir = Path(os.environ.get("FRAUDSHIELD_CACHE", Path.home() / ".cache" / "fraudshield"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / "creditcard.csv"
    if destination.exists() and _sha256(destination) == DATA_SHA256:
        return destination
    destination.unlink(missing_ok=True)
    partial = cache_dir / "creditcard.csv.part"
    if partial.exists() and partial.stat().st_size > DATA_SIZE:
        partial.unlink()

    while not partial.exists() or partial.stat().st_size < DATA_SIZE:
        start = partial.stat().st_size if partial.exists() else 0
        end = min(start + DOWNLOAD_CHUNK_SIZE, DATA_SIZE) - 1
        expected_length = end - start + 1
        last_error = None
        for attempt in range(1, 7):
            try:
                headers = {
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                }
                with requests.get(DATA_URL, headers=headers, stream=True, timeout=(20, 60)) as response:
                    if response.status_code != 206:
                        raise ValueError(f"Dataset host did not honor range request (HTTP {response.status_code}).")
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start}-{end}/"):
                        raise ValueError(f"Unexpected dataset Content-Range: {content_range!r}.")
                    content = bytearray()
                    for block in response.iter_content(chunk_size=256 * 1024):
                        if block:
                            content.extend(block)
                if len(content) != expected_length:
                    raise requests.ConnectionError(
                        f"Incomplete data chunk: expected {expected_length} bytes, received {len(content)}."
                    )
                with partial.open("ab") as output:
                    output.write(content)
                last_error = None
                break
            except (requests.RequestException, OSError, ValueError) as exc:
                last_error = exc
                if attempt < 6:
                    time.sleep(min(2 ** (attempt - 1), 8))
        if last_error is not None:
            raise ConnectionError(
                f"Dataset download paused after repeated connection failures at {start:,} of {DATA_SIZE:,} bytes. "
                "Refresh the app to resume from this point."
            ) from last_error

    actual = _sha256(partial)
    if actual != DATA_SHA256:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Dataset SHA-256 mismatch: expected {DATA_SHA256}, received {actual}.")
    partial.replace(destination)
    return destination


def load_transactions() -> tuple[pd.DataFrame, pd.Series]:
    """Load the validated public CSV and return numeric features and binary target."""
    frame = pd.read_csv(_get_dataset_path())
    frame = frame.loc[:, ~frame.columns.astype(str).str.match(r"^Unnamed:")]
    if "Class" not in frame.columns:
        raise ValueError("Dataset is missing the expected 'Class' target column.")
    y = pd.to_numeric(frame.pop("Class"), errors="raise").astype("int8")
    X = frame.apply(pd.to_numeric, errors="raise")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Dataset contains missing values; inspect the source before training.")
    if set(y.unique()) != {0, 1}:
        raise ValueError(f"Expected binary labels 0/1, received {sorted(y.unique())}.")
    return X, y


def build_models() -> dict[str, Pipeline]:
    """Two baseline choices, with imbalance handling applied only during training."""
    return {
        "Logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def split_data(X: pd.DataFrame, y: pd.Series):
    """One stratified holdout split, made before fitting any model."""
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> dict[str, Any]:
    """Return threshold-aware metrics; average precision summarizes the PR curve."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype("int8")
    return {
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "probabilities": probabilities,
        "predictions": predictions,
    }


@dataclass
class TrainedRun:
    X_test: pd.DataFrame
    y_test: pd.Series
    models: dict[str, Pipeline]
    ranking: pd.DataFrame


def train_and_compare(X: pd.DataFrame, y: pd.Series) -> TrainedRun:
    """Fit both models on training rows and rank using holdout average precision."""
    X_train, X_test, y_train, y_test = split_data(X, y)
    models = build_models()
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        rows.append({
            "Model": name,
            "Average precision (PR-AUC)": metrics["average_precision"],
            "ROC-AUC": metrics["roc_auc"],
            "Precision @ 0.50": metrics["precision"],
            "Recall @ 0.50": metrics["recall"],
            "F1 @ 0.50": metrics["f1"],
        })
    ranking = pd.DataFrame(rows).sort_values("Average precision (PR-AUC)", ascending=False).reset_index(drop=True)
    return TrainedRun(X_test=X_test, y_test=y_test, models=models, ranking=ranking)
