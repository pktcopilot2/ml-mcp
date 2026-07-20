"""Generate dataset contoh untuk mencoba ml-mcp tanpa perlu data nyata dulu.

Diporting dari generate_data.py di prototipe mcp-chatbot-multi. Pola yang
disengaja:
  - 4 sensor: A, B, C, D
  - sensor_B "mengikuti" sensor_A: kalau A mati (nilai ~0), B ikut mati
    beberapa detik kemudian (downtime berantai) — cocok dicoba dengan task
    'classification' + threshold untuk memprediksi outage.
  - sensor_C berkorelasi negatif dengan A — cocok untuk task 'regression'.
  - sensor_D independen (noise), sebagai kontrol.

Jalankan: ./.venv/Scripts/python.exe generate_sample_dataset.py
Output: datasets/sensors.csv
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

np.random.seed(42)

N = 2000  # jumlah baris (detik)
start = datetime(2024, 1, 1, 8, 0, 0)

t = np.arange(N)
A = 50 + 20 * np.sin(t / 100) + np.random.normal(0, 2, N)

outage_windows = [(300, 340), (800, 830), (1400, 1470)]
for s, e in outage_windows:
    A[s:e] = np.random.normal(1, 0.5, e - s)

LAG = 5
B = 40 + 0.8 * np.roll(A, LAG) + np.random.normal(0, 2, N)
B[:LAG] = 40 + np.random.normal(0, 2, LAG)
for s, e in outage_windows:
    B[s + LAG:e + LAG] = np.random.normal(1, 0.5, (e - s))

C = 80 - 0.6 * A + np.random.normal(0, 3, N)
D = 30 + 10 * np.sin(t / 37) + np.random.normal(0, 4, N)

out_path = Path(__file__).parent / "datasets" / "sensors.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)

with open(out_path, "w") as f:
    f.write("timestamp,sensor_A,sensor_B,sensor_C,sensor_D\n")
    for i in range(N):
        ts = (start + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{ts},{A[i]:.2f},{B[i]:.2f},{C[i]:.2f},{D[i]:.2f}\n")

print(f"Generated {out_path} dengan {N} baris")
print(f"Outage windows pada sensor_A (detik): {outage_windows}")
print(f"sensor_B mengikuti sensor_A dengan lag {LAG} detik")
