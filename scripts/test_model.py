
from pathlib import Path
import joblib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "artifacts" / "ensemble_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
DATA_PATH = ROOT / "data" / "lung_cancer.csv"

print("=" * 55)
print("TESTING LUNG CANCER ENSEMBLE MODEL")
print("=" * 55)

# 1. Periksa file
for path in [MODEL_PATH, METRICS_PATH, DATA_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    print(f"[OK] {path.name}")

# 2. Load model
artifact = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

models = artifact["models"]
features = artifact["feature_columns"]
classes = artifact["classes"]

print("\n[MODEL INFORMATION]")
print("Jumlah model:", len(models))
print("Jumlah fitur:", len(features))
print("Kelas:", classes)

# 3. Periksa empat base classifier
expected_models = [
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "Logistic Regression"
]

for name in expected_models:
    if name not in models:
        raise ValueError(f"Model {name} tidak ditemukan.")

    print(f"[OK] {name}")

# 4. Ambil satu baris dataset untuk pengujian teknis
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

sample = df[features].iloc[[0]].copy()

# 5. Prediksi masing-masing model
probabilities = {}

print("\n[INDIVIDUAL MODEL PREDICTIONS]")

for name, model in models.items():

    raw = model.predict_proba(sample)[0]
    model_classes = [
        str(c) for c in
        model.named_steps["classifier"].classes_
    ]

    aligned = {
        cls: float(raw[model_classes.index(cls)])
        for cls in classes
    }

    probabilities[name] = aligned

    prediction = max(aligned, key=aligned.get)

    print(f"\n{name}")
    print("Prediksi:", prediction)
    print("Probabilitas:", aligned)

# 6. Prediksi ensemble
mean_probabilities = {
    cls: float(np.mean([
        probabilities[name][cls]
        for name in models
    ]))
    for cls in classes
}

ensemble_prediction = max(
    mean_probabilities,
    key=mean_probabilities.get
)

print("\n[ENSEMBLE RESULT]")
print("Prediksi:", ensemble_prediction)
print("Probabilitas:", mean_probabilities)

# 7. Periksa konsistensi probabilitas
if not np.isclose(sum(mean_probabilities.values()), 1.0):
    raise ValueError("Total probabilitas ensemble tidak sama dengan 1.")

print("\n[METRICS]")
print(
    "Mean OOB Accuracy:",
    f"{metrics['mean_oob_accuracy'] * 100:.2f}%"
)

print(
    "Holdout Accuracy:",
    f"{metrics['holdout_accuracy'] * 100:.2f}%"
)

print("\n" + "=" * 55)
print("SEMUA PENGUJIAN MODEL BERHASIL!")
print("=" * 55)
