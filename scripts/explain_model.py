
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import roc_auc_score


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "lung_cancer.csv"
MODEL_PATH = ROOT_DIR / "artifacts" / "ensemble_model.joblib"
OUTPUT_PATH = ROOT_DIR / "artifacts" / "permutation_importance.csv"

RANDOM_STATE = 42
N_REPEATS = 20


# =========================================================
# 2. LOAD DATA AND MODEL
# =========================================================

print("=" * 65)
print("EXPLAINABLE AI - PERMUTATION FEATURE IMPORTANCE")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

# Samakan normalisasi nama kolom dengan proses training
df.columns = df.columns.str.strip().str.upper()

artifact = joblib.load(MODEL_PATH)

models = artifact["models"]
feature_columns = artifact["feature_columns"]
test_indices = artifact["test_indices"]
classes = list(artifact["classes"])
target_column = artifact["target"]

X_test = df.loc[test_indices, feature_columns].copy()
y_test = df.loc[test_indices, target_column].copy()

print("\n[DATA]")
print("Jumlah sampel test:", len(X_test))
print("Jumlah fitur:", len(feature_columns))
print("Model:", list(models.keys()))
print("Kelas:", classes)


# =========================================================
# 3. ENSEMBLE PROBABILITY FUNCTION
# =========================================================

if "YES" not in classes:
    raise ValueError("Kelas YES tidak ditemukan dalam artifact.")

def get_ensemble_probability(X):

    probabilities = []

    for model_name, model in models.items():

        model_classes = list(model.classes_)

        if "YES" not in model_classes:
            raise ValueError(
                f"Kelas YES tidak ditemukan pada model {model_name}"
            )

        yes_index = model_classes.index("YES")

        model_probability = model.predict_proba(X)[:, yes_index]

        probabilities.append(model_probability)

    return np.mean(probabilities, axis=0)


# =========================================================
# 4. BASELINE ROC-AUC
# =========================================================

baseline_probability = get_ensemble_probability(X_test)

baseline_auc = roc_auc_score(
    (y_test == "YES").astype(int),
    baseline_probability
)

print("\n[BASELINE]")
print(f"Baseline ROC-AUC: {baseline_auc:.6f}")


# =========================================================
# 5. PERMUTATION FEATURE IMPORTANCE
# =========================================================

rng = np.random.default_rng(RANDOM_STATE)

results = []

for feature in feature_columns:

    auc_scores = []

    for repeat in range(N_REPEATS):

        X_permuted = X_test.copy()

        shuffled_values = rng.permutation(
            X_permuted[feature].to_numpy()
        )

        X_permuted.loc[:, feature] = shuffled_values

        permuted_probability = get_ensemble_probability(
            X_permuted
        )

        permuted_auc = roc_auc_score(
            (y_test == "YES").astype(int),
            permuted_probability
        )

        auc_scores.append(permuted_auc)

    mean_permuted_auc = np.mean(auc_scores)
    std_permuted_auc = np.std(auc_scores)

    importance = baseline_auc - mean_permuted_auc

    results.append({
        "feature": feature,
        "baseline_auc": baseline_auc,
        "mean_permuted_auc": mean_permuted_auc,
        "importance": importance,
        "std": std_permuted_auc
    })

    print(
        f"[OK] {feature}: "
        f"Importance = {importance:.6f}"
    )


# =========================================================
# 6. SORT AND SAVE RESULTS
# =========================================================

importance_df = pd.DataFrame(results)

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n[FEATURE IMPORTANCE RANKING]")
print(importance_df.to_string(index=False))

print("\n[OUTPUT]")
print("Hasil disimpan di:", OUTPUT_PATH)

print("\n" + "=" * 65)
print("EXPLAINABLE AI ANALYSIS COMPLETED")
print("=" * 65)
