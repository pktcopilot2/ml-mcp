"""ml_engine.py — "pabrik model" ML plug-and-play, generalisasi dari
model_factory.py + sensor_ml.py di prototipe mcp-chatbot-multi.

User cukup menyebut: dataset mana, task apa, kolom mana. Modul ini merakit
fitur, melatih, menyimpan model ke MODELS_PATH (joblib), mencatat metadata
ke registry SQLite (db.py), dan menyediakan model siap pakai untuk prediksi.

Task yang didukung (lihat TASK_CATALOG):
  forecast        - prediksi nilai kolom numerik N langkah ke depan (time-series lag)
  regression      - prediksi kolom numerik dari kolom fitur lain
  classification  - prediksi kelas/kategori dari kolom fitur lain
  anomaly         - deteksi baris tidak normal (unsupervised, tanpa target)

Menambah algoritma baru = cukup tambah entri di ALGO_CATALOG, tidak perlu
mengubah logika train_model/predict_with_model.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

import datasets
import db

MODELS_DIR = Path(db.MODELS_PATH)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

N_LAGS = 10

ALGO_CATALOG = {
    "regression": {
        "linear_regression": lambda: LinearRegression(),
        "random_forest": lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    },
    "classification": {
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
        ),
    },
}

TASK_CATALOG = {
    "forecast": {
        "type": "regression",
        "desc": "Prediksi nilai kolom numerik (target_column) N langkah ke depan, berbasis pola historisnya sendiri (lag features).",
    },
    "regression": {
        "type": "regression",
        "desc": "Prediksi nilai kolom numerik (target_column) dari kolom fitur lain (feature_columns).",
    },
    "classification": {
        "type": "classification",
        "desc": "Prediksi kelas/kategori (target_column) dari kolom fitur lain (feature_columns). Kalau target_column numerik, isi threshold untuk membaginya jadi 2 kelas.",
    },
    "anomaly": {
        "type": "unsupervised",
        "desc": "Deteksi baris yang tidak normal pada feature_columns (default semua kolom numerik), tanpa target.",
    },
}


def catalog() -> dict[str, Any]:
    """Kembalikan daftar task & algoritma yang tersedia untuk train_model."""
    return {
        "tasks": {k: v["desc"] for k, v in TASK_CATALOG.items()},
        "algorithms": {
            "regression": list(ALGO_CATALOG["regression"].keys()),
            "classification": list(ALGO_CATALOG["classification"].keys()),
        },
        "note": "anomaly tidak butuh argumen algorithm (otomatis pakai IsolationForest).",
    }


def _make_lag_features(series: np.ndarray, n_lags: int = N_LAGS):
    X, y = [], []
    for i in range(n_lags, len(series)):
        X.append(series[i - n_lags:i])
        y.append(series[i])
    return np.array(X), np.array(y)


def _resolve_feature_columns(df: pd.DataFrame, feature_columns: list[str] | None, exclude: set[str]) -> list[str]:
    if feature_columns:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom fitur tidak ditemukan di dataset: {missing}.")
        return feature_columns
    return [c for c in datasets.numeric_columns(df) if c not in exclude]


def _model_key(dataset_name: str, task: str, target_column: str | None, algorithm: str, horizon: int) -> str:
    suffix = target_column or "all"
    return f"{task}_{dataset_name}_{suffix}_{algorithm}_h{horizon}"


def train_model(
    dataset: str,
    task: str,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    algorithm: str = "random_forest",
    horizon: int = 10,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Latih model sesuai spesifikasi, simpan ke disk + registry, kembalikan metrik.

    Argumen bergantung pada task (lihat list_ml_catalog()):
      forecast:       wajib target_column (kolom numerik), horizon dipakai saat prediksi.
      regression:     wajib target_column (numerik) + feature_columns (opsional, default semua kolom numerik lain).
      classification: wajib target_column, feature_columns opsional. Kalau target_column numerik,
                      wajib isi threshold (kelas 1 jika nilai >= threshold).
      anomaly:        feature_columns opsional (default semua kolom numerik).
    """
    if task not in TASK_CATALOG:
        return {"error": f"Task '{task}' tidak dikenal. Tersedia: {list(TASK_CATALOG)}"}

    df = datasets.load_dataset(dataset)
    task_type = TASK_CATALOG[task]["type"]
    key = _model_key(dataset, task, target_column, algorithm, horizon)
    path = MODELS_DIR / f"{key}.pkl"

    if task == "anomaly":
        feat_cols = _resolve_feature_columns(df, feature_columns, exclude=set())
        if not feat_cols:
            return {"error": "Tidak ada kolom numerik yang bisa dipakai untuk anomaly detection."}
        X = df[feat_cols].dropna().values
        model = IsolationForest(contamination=0.02, random_state=42)
        model.fit(X)
        n_anom = int((model.predict(X) == -1).sum())
        metrics = {"num_anomalies_in_training_data": n_anom, "total_rows": len(X)}
        bundle = {
            "model": model, "task": task, "type": task_type,
            "dataset": dataset, "feature_columns": feat_cols,
        }
        return _finalize(key, path, bundle, dataset, task, algorithm, "isolation_forest",
                         None, feat_cols, horizon, threshold, metrics)

    if target_column is None:
        return {"error": f"Task '{task}' butuh argumen target_column."}
    if target_column not in df.columns:
        return {"error": f"Kolom target_column '{target_column}' tidak ada di dataset '{dataset}'."}
    if algorithm not in ALGO_CATALOG[task_type]:
        return {
            "error": f"Algoritma '{algorithm}' tidak cocok untuk task '{task}' ({task_type}). "
                     f"Tersedia: {list(ALGO_CATALOG[task_type])}"
        }

    if task == "forecast":
        series = pd.to_numeric(df[target_column], errors="coerce").dropna().values
        if len(series) <= N_LAGS + 5:
            return {"error": f"Data terlalu sedikit untuk forecast (butuh > {N_LAGS + 5} baris valid)."}
        X, y = _make_lag_features(series)
        feat_cols = None
    else:
        feat_cols = _resolve_feature_columns(df, feature_columns, exclude={target_column})
        if not feat_cols:
            return {"error": "Tidak ada kolom fitur yang bisa dipakai (feature_columns kosong)."}
        subset = df[feat_cols + [target_column]].dropna()
        X = subset[feat_cols].values
        y = subset[target_column].values
        if task == "classification" and pd.api.types.is_numeric_dtype(subset[target_column]):
            if threshold is None:
                return {
                    "error": "target_column numerik untuk task classification butuh argumen "
                             "threshold (kelas 1 jika nilai >= threshold)."
                }
            y = (y >= threshold).astype(int)

    if task_type == "classification" and len(set(y)) < 2:
        return {"error": f"target_column '{target_column}' hanya punya satu kelas; tidak ada yang bisa dilatih."}

    split = max(1, int(len(X) * 0.8))
    model = ALGO_CATALOG[task_type][algorithm]()
    model.fit(X[:split], y[:split])
    y_pred = model.predict(X[split:]) if split < len(X) else model.predict(X[:split])
    y_true = y[split:] if split < len(X) else y[:split]

    if task_type == "regression":
        metrics = {
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "r2": round(float(r2_score(y_true, y_pred)), 3),
        }
    else:
        metrics = {
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        }

    bundle = {
        "model": model, "task": task, "type": task_type, "dataset": dataset,
        "target_column": target_column, "feature_columns": feat_cols,
        "horizon": horizon, "threshold": threshold, "n_lags": N_LAGS if task == "forecast" else None,
    }
    return _finalize(key, path, bundle, dataset, task, algorithm, algorithm,
                     target_column, feat_cols, horizon, threshold, metrics)


def _finalize(key, path, bundle, dataset, task, algorithm, algorithm_label,
             target_column, feat_cols, horizon, threshold, metrics) -> dict[str, Any]:
    joblib.dump(bundle, path)
    trained_at = datetime.now(timezone.utc).isoformat()
    db.execute(
        "INSERT INTO models (model_key, dataset, task, algorithm, target_column, "
        "feature_columns, horizon, threshold, metrics, model_path, trained_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(model_key) DO UPDATE SET dataset=excluded.dataset, task=excluded.task, "
        "algorithm=excluded.algorithm, target_column=excluded.target_column, "
        "feature_columns=excluded.feature_columns, horizon=excluded.horizon, "
        "threshold=excluded.threshold, metrics=excluded.metrics, "
        "model_path=excluded.model_path, trained_at=excluded.trained_at",
        (
            key, dataset, task, algorithm_label, target_column,
            json.dumps(feat_cols) if feat_cols is not None else None,
            horizon, threshold, json.dumps(metrics), str(path), trained_at,
        ),
    )
    return {
        "status": "trained", "model_key": key, "dataset": dataset, "task": task,
        "algorithm": algorithm_label, "target_column": target_column,
        "feature_columns": feat_cols, "metrics": metrics, "saved_to": str(path),
    }


def _load_bundle(model_key: str) -> dict[str, Any]:
    row = db.fetch_one("SELECT * FROM models WHERE model_key = ?", [model_key])
    if row is None:
        raise ValueError(f"Model '{model_key}' belum dilatih. Jalankan train_model dulu.")
    path = Path(row["model_path"])
    if not path.exists():
        raise ValueError(f"File model untuk '{model_key}' hilang dari disk ({path}).")
    return joblib.load(path)


def predict_with_model(model_key: str, input_data: dict[str, float] | None = None) -> dict[str, Any]:
    """Pakai model yang sudah dilatih untuk memprediksi.

    input_data (opsional): dict {nama_kolom: nilai} untuk task regression/classification.
    Kalau tidak diisi, prediksi memakai baris/window TERBARU dari dataset asal model
    (plug-and-play: tinggal ambil data terkini)."""
    bundle = _load_bundle(model_key)
    task = bundle["task"]
    # Dataset dimuat lazily: forecast/anomaly selalu butuh data terkini, tapi
    # regression/classification dengan input_data lengkap tidak perlu dataset
    # sumbernya masih ada (penting untuk dataset hasil ingest_dataset yang
    # sifatnya sementara/per-percakapan dan mungkin sudah dihapus).
    needs_df = task in ("anomaly", "forecast") or input_data is None
    df = datasets.load_dataset(bundle["dataset"]) if needs_df else None

    if task == "anomaly":
        cols = bundle["feature_columns"]
        if input_data is not None:
            row = np.array([[input_data.get(c, np.nan) for c in cols]])
        else:
            row = df[cols].dropna().tail(1).values
        label = int(bundle["model"].predict(row)[0])
        score = float(bundle["model"].score_samples(row)[0])
        return {
            "model_key": model_key, "task": "anomaly", "is_anomaly": label == -1,
            "anomaly_score": round(score, 4),
            "interpretation": ("Baris ini TERDETEKSI anomali." if label == -1 else "Baris ini normal."),
        }

    if task == "forecast":
        target = bundle["target_column"]
        series = pd.to_numeric(df[target], errors="coerce").dropna().values
        n_lags = bundle["n_lags"]
        window = series[-n_lags:].tolist()
        horizon = bundle["horizon"]
        preds = []
        for _ in range(horizon):
            p = float(bundle["model"].predict([window[-n_lags:]])[0])
            preds.append(round(p, 4))
            window.append(p)
        return {
            "model_key": model_key, "task": "forecast", "target_column": target,
            "steps_ahead": horizon, "predictions": preds,
            "last_actual": round(float(series[-1]), 4),
            "interpretation": f"Prediksi {target} untuk {horizon} langkah ke depan.",
        }

    # regression / classification
    cols = bundle["feature_columns"]
    if input_data is not None:
        missing = [c for c in cols if c not in input_data]
        if missing:
            raise ValueError(f"input_data kurang kolom: {missing}. Dibutuhkan: {cols}.")
        row = np.array([[input_data[c] for c in cols]])
    else:
        row = df[cols].dropna().tail(1).values
        if len(row) == 0:
            raise ValueError("Tidak ada baris valid (tanpa nilai kosong) di dataset untuk dipakai sebagai input default.")

    if bundle["type"] == "regression":
        pred = float(bundle["model"].predict(row)[0])
        return {
            "model_key": model_key, "task": task, "target_column": bundle["target_column"],
            "prediction": round(pred, 4),
            "interpretation": f"Prediksi {bundle['target_column']}: {pred:.4f}",
        }

    pred = int(bundle["model"].predict(row)[0])
    proba = bundle["model"].predict_proba(row)[0]
    prob_class_1 = float(proba[1]) if len(proba) > 1 else float(proba[0])
    return {
        "model_key": model_key, "task": task, "target_column": bundle["target_column"],
        "predicted_class": pred, "probability": round(prob_class_1, 4),
        "interpretation": f"Prediksi kelas {bundle['target_column']}: {pred} (probabilitas kelas 1: {prob_class_1:.0%}).",
    }


def list_trained_models() -> dict[str, Any]:
    """Daftar semua model yang sudah dilatih & tersimpan (siap dipakai predict_with_model)."""
    rows = db.fetch_all("SELECT * FROM models ORDER BY trained_at DESC")
    for row in rows:
        row["metrics"] = json.loads(row["metrics"])
        row["feature_columns"] = json.loads(row["feature_columns"]) if row["feature_columns"] else None
    return {"trained_models": rows, "count": len(rows)}


def delete_model(model_key: str) -> dict[str, Any]:
    """Hapus model tersimpan (file .pkl + entri registry)."""
    row = db.fetch_one("SELECT model_path FROM models WHERE model_key = ?", [model_key])
    if row is None:
        raise ValueError(f"Model '{model_key}' tidak ditemukan.")
    path = Path(row["model_path"])
    if path.exists():
        os.remove(path)
    db.execute("DELETE FROM models WHERE model_key = ?", [model_key])
    return {"status": "deleted", "model_key": model_key}
