
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# =====================================================
# 1. KONFIGURASI
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "lung_cancer.csv"
ARTIFACT_DIR = ROOT / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "ensemble_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

TARGET = "LUNG_CANCER"

RANDOM_STATE = 42
TEST_SIZE = 0.20

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. MEMBACA DATASET
# =====================================================

print("\n[1/7] Membaca dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# Menghapus spasi pada nama kolom
df.columns = df.columns.str.strip()

if TARGET not in df.columns:
    raise ValueError(f"Kolom target {TARGET} tidak ditemukan.")

df = df.dropna(subset=[TARGET]).copy()

FEATURES = [col for col in df.columns if col != TARGET]

X = df[FEATURES]
y = df[TARGET].astype(str)

CAT_COLS = ["GENDER"]
NUM_COLS = [col for col in FEATURES if col not in CAT_COLS]

if not set(y.unique()).issubset({"YES", "NO"}):
    raise ValueError("Label target harus berupa YES dan NO.")

print(f"Jumlah data  : {len(df)}")
print(f"Jumlah fitur : {len(FEATURES)}")
print("\nDistribusi kelas:")
print(y.value_counts())


# =====================================================
# 3. MEMBAGI DATA TRAIN DAN TEST
# =====================================================

print("\n[2/7] Membagi dataset...")

all_indices = np.arange(len(df))

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train = X.iloc[train_indices]
y_train = y.iloc[train_indices]

X_test = X.iloc[test_indices]
y_test = y.iloc[test_indices]

print(f"Data train: {len(train_indices)}")
print(f"Data test : {len(test_indices)}")


# =====================================================
# 4. MEMBUAT PREPROCESSING PIPELINE
# =====================================================

def create_preprocessor():

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("categorical", categorical_pipeline, CAT_COLS),
        ("numeric", numeric_pipeline, NUM_COLS)
    ])

    return preprocessor


# =====================================================
# 5. DEFINISI BASE CLASSIFIER
# =====================================================

def create_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            bootstrap=False,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250,
            class_weight="balanced",
            bootstrap=False,
            random_state=43,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            random_state=44
        ),

        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=45
        )
    }


# =====================================================
# 6. TRAINING DENGAN BOOTSTRAP DAN OOB
# =====================================================

print("\n[3/7] Melatih base classifier dengan bootstrap...")

rng = np.random.default_rng(RANDOM_STATE)

models = {}
oob_accuracy = {}
oob_sample_count = {}

bootstrap_indices = {}
oob_indices = {}

for model_name, classifier in create_models().items():

    print(f"\nTraining: {model_name}")

    # Mengambil sampel bootstrap dari data train
    sampled_indices = rng.choice(
        train_indices,
        size=len(train_indices),
        replace=True
    )

    # Mencari baris asli yang tidak masuk bootstrap
    unique_sampled = np.unique(sampled_indices)

    model_oob_indices = np.setdiff1d(
        train_indices,
        unique_sampled
    )

    if len(model_oob_indices) == 0:
        raise RuntimeError(
            f"Tidak ada data OOB untuk {model_name}."
        )

    # Data bootstrap untuk training
    X_bootstrap = df.iloc[sampled_indices][FEATURES]
    y_bootstrap = y.iloc[sampled_indices]

    # Data OOB untuk evaluasi
    X_oob = df.iloc[model_oob_indices][FEATURES]
    y_oob = y.iloc[model_oob_indices]

    # Setiap model mempunyai preprocessing sendiri
    pipeline = Pipeline([
        ("preprocess", create_preprocessor()),
        ("classifier", classifier)
    ])

    # Melatih model hanya menggunakan data bootstrap
    pipeline.fit(X_bootstrap, y_bootstrap)

    # Evaluasi menggunakan data OOB
    oob_predictions = pipeline.predict(X_oob)

    accuracy = accuracy_score(
        y_oob,
        oob_predictions
    )

    models[model_name] = pipeline

    oob_accuracy[model_name] = float(accuracy)

    oob_sample_count[model_name] = int(
        len(model_oob_indices)
    )

    bootstrap_indices[model_name] = (
        sampled_indices.tolist()
    )

    oob_indices[model_name] = (
        model_oob_indices.tolist()
    )

    print(f"Jumlah OOB : {len(model_oob_indices)}")
    print(f"Akurasi OOB: {accuracy * 100:.2f}%")


# =====================================================
# 7. MENGHITUNG RATA-RATA OOB
# =====================================================

print("\n[4/7] Menghitung rata-rata akurasi OOB...")

mean_oob_accuracy = float(
    np.mean(list(oob_accuracy.values()))
)

print(
    f"Rata-rata akurasi OOB: "
    f"{mean_oob_accuracy * 100:.2f}%"
)


# =====================================================
# 8. EVALUASI ENSEMBLE PADA DATA TEST
# =====================================================

print("\n[5/7] Evaluasi ensemble...")

classes = [str(c) for c in models[
    "Random Forest"
].named_steps["classifier"].classes_]

probability_list = []

for model_name, model in models.items():

    raw_probabilities = model.predict_proba(X_test)

    model_classes = [
        str(c) for c in
        model.named_steps["classifier"].classes_
    ]

    aligned_probabilities = np.zeros(
        (len(X_test), len(classes))
    )

    for i, cls in enumerate(classes):
        aligned_probabilities[:, i] = (
            raw_probabilities[:, model_classes.index(cls)]
        )

    probability_list.append(aligned_probabilities)

# Rata-rata probabilitas seluruh base classifier
ensemble_probabilities = np.mean(
    probability_list,
    axis=0
)

predicted_indices = np.argmax(
    ensemble_probabilities,
    axis=1
)

ensemble_predictions = np.array(classes)[
    predicted_indices
]

holdout_accuracy = accuracy_score(
    y_test,
    ensemble_predictions
)

report = classification_report(
    y_test,
    ensemble_predictions,
    labels=classes,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    ensemble_predictions,
    labels=classes
)

# ROC-AUC menggunakan probabilitas kelas YES
yes_index = classes.index("YES")

roc_auc = roc_auc_score(
    (y_test == "YES").astype(int),
    ensemble_probabilities[:, yes_index]
)

print(f"Akurasi holdout: {holdout_accuracy * 100:.2f}%")
print(f"ROC-AUC        : {roc_auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        ensemble_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(cm)


# =====================================================
# 9. MENYIMPAN MODEL ENSEMBLE
# =====================================================

print("\n[6/7] Menyimpan model...")

artifact = {
    "models": models,
    "feature_columns": FEATURES,
    "classes": classes,
    "target": TARGET,
    "cat_cols": CAT_COLS,
    "num_cols": NUM_COLS,
    "oob_accuracy": oob_accuracy,
    "bootstrap_indices": bootstrap_indices,
    "oob_indices": oob_indices,
    "train_indices": train_indices.tolist(),
    "test_indices": test_indices.tolist(),
    "random_state": RANDOM_STATE
}

joblib.dump(artifact, MODEL_PATH)


# =====================================================
# 10. MENYIMPAN METRICS.JSON
# =====================================================

metrics = {
    "dataset_rows": int(len(df)),
    "feature_count": int(len(FEATURES)),
    "target": TARGET,
    "classes": classes,

    "oob_accuracy": oob_accuracy,
    "oob_sample_count": oob_sample_count,
    "mean_oob_accuracy": mean_oob_accuracy,

    "holdout_accuracy": float(holdout_accuracy),
    "holdout_size": int(len(test_indices)),

    "roc_auc": float(roc_auc),

    "class_distribution": {
        str(k): int(v)
        for k, v in y.value_counts().items()
    },

    "train_class_distribution": {
        str(k): int(v)
        for k, v in y_train.value_counts().items()
    },

    "test_class_distribution": {
        str(k): int(v)
        for k, v in y_test.value_counts().items()
    },

    "classification_report": report,
    "confusion_matrix": cm.tolist(),

    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,

    "note": (
        "Setiap base classifier dilatih pada sampel bootstrap "
        "dari data train. Akurasi OOB dihitung menggunakan "
        "baris data train asli yang tidak terpilih dalam "
        "bootstrap classifier tersebut."
    )
}

METRICS_PATH.write_text(
    json.dumps(metrics, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print("\n[7/7] SELESAI!")

print(f"\nModel tersimpan : {MODEL_PATH}")
print(f"Metrik tersimpan: {METRICS_PATH}")

print("\nRINGKASAN:")
for name, score in oob_accuracy.items():
    print(f"{name}: {score * 100:.2f}%")

print(
    f"\nMean OOB Accuracy: "
    f"{mean_oob_accuracy * 100:.2f}%"
)

print(
    f"Holdout Accuracy: "
    f"{holdout_accuracy * 100:.2f}%"
)
