"""Tools ML plug-and-play: latih & pakai model machine learning atas dataset
CSV lokal. Diporting dari prototipe mcp-chatbot-multi (model_factory.py +
sensor_ml.py + code_executor.py), digeneralisasi supaya bekerja atas dataset
apa pun (bukan hanya data sensor) dan mengikuti pola grk-mcp/idms_mcp/
irim-mcp/docs-mcp: plain functions tanpa dependensi MCP/FastAPI, dipakai
bersama oleh server.py (stdio MCP, dipakai Claude Code) dan http_api.py
(HTTP bridge, dipakai chatbot-ai) supaya kedua transport tidak pernah
berbeda perilaku.
"""

from typing import Any

import code_executor
import datasets
import ml_engine


def list_datasets() -> list[dict[str, Any]]:
    """List semua dataset (.csv) yang tersedia untuk dilatih, beserta jumlah
    baris/kolom dan kolom mana yang numerik (kandidat target_column/
    feature_columns). Panggil ini duluan sebelum train_model."""
    return datasets.list_datasets()


def get_dataset_summary(dataset: str) -> dict[str, Any]:
    """Ringkasan satu dataset: tipe kolom, jumlah nilai hilang, statistik
    describe() untuk kolom numerik, dan 5 baris contoh. Berguna untuk
    menentukan target_column/feature_columns yang masuk akal sebelum
    train_model."""
    return datasets.dataset_summary(dataset)


def ingest_dataset(
    name: str, records: list[dict[str, Any]], overwrite: bool = True
) -> dict[str, Any]:
    """Simpan data yang DITARIK DARI MCP SERVER LAIN sebagai satu dataset
    bernama, siap dipakai train_model — ini pintu masuk supaya sumber data
    ML tidak harus berupa file CSV lokal.

    Alur pemakaian tipikal dalam satu percakapan chatbot-ai:
      1. Panggil tool MCP lain (mis. idms__get_predictive_parameter_trend,
         irim__list_issues, pkt-grk__get_emission_detail) untuk menarik data.
      2. Ambil baris data (biasanya field 'rows'/'trend'/list hasil tool itu)
         lalu panggil ingest_dataset(name, records=<baris-baris itu>).
      3. Lanjutkan seperti dataset biasa: get_dataset_summary(name) untuk
         cek kolom, lalu train_model(dataset=name, ...) dan
         predict_with_model(model_key).

    records: list of dict baris data (bentuk sama seperti hasil list_dict
    tool MCP lain), mis. [{"timestamp": "2026-01-01", "value": 12.3}, ...].
    name: nama bebas untuk dataset ini (huruf/angka/-/_ saja, maks 64
    karakter) — dipakai lagi sebagai argumen `dataset` pada tool lain.
    overwrite: kalau False dan nama sudah dipakai, akan gagal (aman dari
    menimpa dataset lain secara tidak sengaja)."""
    return datasets.ingest_dataset(name, records, overwrite)


def delete_dataset(name: str) -> dict[str, Any]:
    """Hapus dataset (mis. hasil ingest_dataset yang sudah tidak dipakai
    lagi). CATATAN: model yang sudah dilatih atas dataset ini jadi tidak
    bisa dipakai predict_with_model dengan data terkini (task forecast/
    anomaly, atau regression/classification tanpa input_data) — prediksi
    dengan input_data lengkap tetap jalan karena tidak perlu membaca ulang
    dataset sumbernya."""
    return datasets.delete_dataset(name)


def list_ml_catalog() -> dict[str, Any]:
    """Tampilkan katalog task ML (forecast/regression/classification/anomaly)
    dan algoritma yang tersedia untuk train_model. Panggil ini kalau ragu
    task/algoritma apa yang bisa dipakai."""
    return ml_engine.catalog()


def train_model(
    dataset: str,
    task: str,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    algorithm: str = "random_forest",
    horizon: int = 10,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Latih model ML plug-and-play atas sebuah dataset, simpan untuk
    dipakai ulang lewat predict_with_model.

    Argumen:
      dataset: nama dataset (lihat list_datasets())
      task: 'forecast' (prediksi nilai kolom N langkah ke depan berbasis pola
            historisnya sendiri), 'regression' (prediksi nilai numerik dari
            kolom fitur lain), 'classification' (prediksi kelas/kategori dari
            kolom fitur lain), atau 'anomaly' (deteksi baris tidak normal,
            tanpa target)
      target_column: kolom yang mau diprediksi (wajib untuk forecast/
                     regression/classification, diabaikan untuk anomaly)
      feature_columns: kolom-kolom input untuk regression/classification/
                       anomaly (opsional, default semua kolom numerik lain).
                       Diabaikan untuk forecast (memakai pola historis
                       target_column sendiri).
      algorithm: 'linear_regression' atau 'random_forest' untuk regression;
                 'logistic_regression' atau 'random_forest' untuk
                 classification (diabaikan untuk anomaly)
      horizon: berapa langkah ke depan untuk task forecast
      threshold: wajib diisi untuk classification kalau target_column
                 berupa angka (bukan kategori) — baris dengan nilai >=
                 threshold jadi kelas 1, sisanya kelas 0

    Panggil list_ml_catalog() dulu kalau ragu, dan get_dataset_summary()
    untuk melihat kolom apa saja yang tersedia di dataset. Mengembalikan
    metrik evaluasi dan model_key untuk dipakai predict_with_model."""
    return ml_engine.train_model(
        dataset, task, target_column, feature_columns, algorithm, horizon, threshold
    )


def predict_with_model(model_key: str, input_data: dict[str, float] | None = None) -> dict[str, Any]:
    """Pakai model yang SUDAH dilatih (lihat train_model/list_trained_models)
    untuk memprediksi.

    input_data (opsional): dict {nama_kolom: nilai} untuk task regression/
    classification/anomaly. Kalau tidak diisi, prediksi otomatis memakai
    baris/window TERBARU dari dataset asal model (plug-and-play: tinggal
    ambil data terkini, tidak perlu menyebut nilai secara manual)."""
    return ml_engine.predict_with_model(model_key, input_data)


def list_trained_models() -> dict[str, Any]:
    """Daftar semua model ML yang sudah dilatih dan tersimpan (siap dipakai
    predict_with_model), beserta metrik evaluasinya masing-masing."""
    return ml_engine.list_trained_models()


def delete_model(model_key: str) -> dict[str, Any]:
    """Hapus model yang sudah dilatih (file model + entri registrinya)."""
    return ml_engine.delete_model(model_key)


def execute_python(code: str, dataset: str) -> dict[str, Any]:
    """Jalankan kode Python untuk analisis/ML dinamis atas sebuah dataset,
    untuk kebutuhan yang TIDAK tercakup train_model (mis. regresi custom,
    uji hipotesis, transformasi data, model ML rancangan sendiri).

    Dataset tersedia sebagai DataFrame pandas `df` (lihat list_datasets()
    untuk nama & kolomnya). pandas=`pd`, numpy=`np`. WAJIB pakai print()
    untuk menampilkan hasil. Library yang boleh: pandas, numpy, sklearn,
    scipy, math, statistics, matplotlib, json, datetime, joblib.

    CATATAN: tool ini hanya tersedia lewat koneksi stdio (Claude Code),
    TIDAK diekspos lewat bridge HTTP yang dipakai chatbot-ai, karena
    menjalankan kode Python bebas adalah permukaan risiko yang jauh lebih
    besar daripada tool terkurasi lainnya di server ini."""
    return code_executor.run_ai_code(code, dataset)
