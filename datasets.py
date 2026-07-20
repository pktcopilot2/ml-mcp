"""SATU PINTU untuk membaca dataset — generalisasi dari data_source.py di
proyek prototipe mcp-chatbot-multi.

Dataset di sini adalah file CSV apa pun yang diletakkan di DATASETS_PATH
(default ./datasets), tidak dibatasi ke skema "sensor_*" seperti prototipe
awal. ml_engine.py dan code_executor.py HARUS mengambil data lewat modul
ini, tidak boleh membaca file langsung, supaya nanti kalau sumber data
pindah (mis. ke database), cukup ubah _read_raw() di sini.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASETS_DIR = Path(os.environ.get("DATASETS_PATH", str(Path(__file__).parent / "datasets")))

_TIMESTAMP_CANDIDATES = ("timestamp", "date", "datetime", "time")


def _dataset_path(name: str) -> Path:
    path = DATASETS_DIR / f"{name}.csv"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in DATASETS_DIR.glob("*.csv"))) or "(kosong)"
        raise ValueError(
            f"Dataset '{name}' tidak ditemukan di {DATASETS_DIR}. "
            f"Dataset tersedia: {available}. Panggil list_datasets() untuk detail."
        )
    return path


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan dasar yang berlaku untuk semua dataset CSV, apa pun isinya."""
    ts_col = next((c for c in df.columns if c.lower() in _TIMESTAMP_CANDIDATES), None)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.dropna(subset=[ts_col])
        df = df.drop_duplicates(subset=[ts_col], keep="first")
        df = df.sort_values(ts_col).reset_index(drop=True)
    return df


def load_dataset(name: str) -> pd.DataFrame:
    """Baca dataset (CSV) dari DATASETS_PATH lewat namanya (tanpa ekstensi .csv)."""
    df = pd.read_csv(_dataset_path(name))
    return _clean(df)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def list_datasets() -> list[dict[str, Any]]:
    """Daftar semua dataset (.csv) yang tersedia di DATASETS_PATH, beserta
    jumlah baris/kolom dan mana kolom numerik (kandidat feature/target ML)."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    result = []
    for path in sorted(DATASETS_DIR.glob("*.csv")):
        df = load_dataset(path.stem)
        result.append({
            "dataset": path.stem,
            "rows": len(df),
            "columns": list(df.columns),
            "numeric_columns": numeric_columns(df),
        })
    return result


def dataset_summary(name: str) -> dict[str, Any]:
    """Ringkasan statistik satu dataset: tipe kolom, nilai hilang, dan
    describe() untuk kolom numerik — berguna sebelum memanggil train_model
    untuk menentukan target_column/feature_columns yang masuk akal."""
    df = load_dataset(name)
    cols = numeric_columns(df)
    describe = df[cols].describe().to_dict() if cols else {}
    return {
        "dataset": name,
        "rows": len(df),
        "columns": list(df.columns),
        "numeric_columns": cols,
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
        "describe": {
            col: {stat: (None if pd.isna(v) else round(float(v), 4)) for stat, v in stats.items()}
            for col, stats in describe.items()
        },
        "sample_rows": df.head(5).replace({np.nan: None}).to_dict(orient="records"),
    }
