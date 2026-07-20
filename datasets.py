"""SATU PINTU untuk membaca & menyimpan dataset — generalisasi dari
data_source.py di proyek prototipe mcp-chatbot-multi.

Dataset di sini adalah file CSV apa pun yang diletakkan di DATASETS_PATH
(default ./datasets), tidak dibatasi ke skema "sensor_*" seperti prototipe
awal. ml_engine.py dan code_executor.py HARUS mengambil data lewat modul
ini, tidak boleh membaca file langsung, supaya nanti kalau sumber data
pindah (mis. ke database), cukup ubah _read_raw() di sini.

Selain dataset yang ditaruh manual, dataset juga bisa masuk lewat
ingest_dataset(): ini pintu bagi chatbot-ai untuk menarik data dari MCP
server LAIN (grk-mcp/idms_mcp/irim-mcp/docs-mcp) di tengah percakapan, lalu
melemparkan hasilnya ke sini sebagai satu dataset bernama, sebelum
train_model dipanggil atas dataset itu — lihat README.md bagian "Sumber
data dari MCP lain".
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASETS_DIR = Path(os.environ.get("DATASETS_PATH", str(Path(__file__).parent / "datasets")))

_TIMESTAMP_CANDIDATES = ("timestamp", "date", "datetime", "time")

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_INGEST_ROWS = 50_000


def _validate_name(name: str) -> None:
    """Nama dataset dipakai langsung sebagai nama file (lihat _dataset_path),
    dan untuk ingest_dataset nilainya bisa datang dari argumen yang disusun
    LLM — jadi dibatasi ketat ke alfanumerik/-/_ untuk mencegah path
    traversal (mis. '../../secrets')."""
    if not _NAME_RE.match(name):
        raise ValueError(
            f"Nama dataset '{name}' tidak valid. Hanya huruf, angka, '-', dan '_' "
            "(maksimum 64 karakter), tanpa spasi atau simbol path."
        )


def _dataset_path(name: str) -> Path:
    _validate_name(name)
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


def ingest_dataset(name: str, records: list[dict[str, Any]], overwrite: bool = True) -> dict[str, Any]:
    """Simpan data yang dikirim langsung sebagai argumen (mis. hasil tarikan
    AI dari MCP server lain) menjadi satu dataset bernama `name`, siap
    dipakai train_model/get_dataset_summary seperti dataset CSV biasa.

    records: list of dict baris data, mis. [{"timestamp": "...", "value": 12.3}, ...]
    — bentuk yang sama seperti "rows"/hasil list dict yang dikembalikan
    tool-tool MCP lain (get_emission_detail, get_predictive_parameter_trend,
    list_issues, dst).
    """
    _validate_name(name)
    if not records:
        raise ValueError("records tidak boleh kosong.")
    if len(records) > MAX_INGEST_ROWS:
        raise ValueError(f"records terlalu banyak ({len(records)} baris); maksimum {MAX_INGEST_ROWS}.")

    df = pd.DataFrame.from_records(records)
    if df.empty or len(df.columns) == 0:
        raise ValueError("records tidak menghasilkan kolom apa pun yang bisa dipakai.")

    path = DATASETS_DIR / f"{name}.csv"
    if path.exists() and not overwrite:
        raise ValueError(
            f"Dataset '{name}' sudah ada. Set overwrite=true untuk menimpa, atau pakai nama lain."
        )

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    cleaned = _clean(pd.read_csv(path))
    return {
        "dataset": name,
        "rows": len(cleaned),
        "columns": list(cleaned.columns),
        "numeric_columns": numeric_columns(cleaned),
        "saved_to": str(path),
    }


def delete_dataset(name: str) -> dict[str, Any]:
    """Hapus dataset (mis. hasil ingest_dataset yang sudah tidak dipakai)."""
    path = _dataset_path(name)
    os.remove(path)
    return {"status": "deleted", "dataset": name}
