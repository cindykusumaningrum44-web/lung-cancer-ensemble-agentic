from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# =====================================================
# 1. KONFIGURASI
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "artifacts" / "ensemble_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
DATA_PATH = ROOT / "data" / "lung_cancer.csv"

TARGET = "LUNG_CANCER"
TOLERANCE = 1e-8


# =====================================================
# 2. FUNGSI PEMBANDING
# =====================================================

def check_close(name, actual, expected):
    if not np.isclose(
        actual,
        expected,
        atol=TOLERANCE,
        rtol=TOLERANCE
    ):
        raise AssertionError(
            f"{name} berbeda. "
            f"Hasil hitung ulang: {actual}; "
            f"metrics.json: {expected}"
        )

    print(f"[OK] {name}: {actual:.6f}")


def check_report(actual, expected):

    for label, values in actual.items():

        if label not in expected:
            raise AssertionError(
                f"Bagian {label} tidak ditemukan di metrics.json."
            )

        # Accuracy berbentuk angka, bukan dictionary
        if isinstance(values, (int, float)):

            check_close(
                f"Classification Report - {label}",
                values,
                expected[label]
            )

            continue

        # Bagian lainnya berbentuk dictionary
        for metric_name, value in values.items():

            expected_value = expected[label][metric_name]

            check_close(
                f"Classification Report - {label} - {metric_name}",
                value,
                expected_value
            )


# =====================================================
# 3. MEMUAT FILE
# =====================================================

def main():

    print("=" * 65)
    print("VALIDATING MODEL EVALUATION")
    print("=" * 65)

    for path in [MODEL_PATH, METRICS_PATH, DATA_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {path}"
            )

        print(f"[OK] {path.name}")

    artifact = joblib.load(MODEL_PATH)

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    features = artifact["feature_columns"]
    classes = list(artifact["classes"])
    models = artifact["models"]

    if TARGET not in df.columns:
        raise ValueError("Target tidak ditemukan.")

    df = df.dropna(subset=[TARGET]).copy()

    X = df[features]
    y = df[TARGET].astype(str)

    print("\n[DATASET]")
    print("Jumlah data:", len(df))
    print("Jumlah fitur:", len(features))
    print("Distribusi kelas:")
    print(y.value_counts().to_string())


    # =================================================
    # 4. VALIDASI INDEX TRAIN, TEST, BOOTSTRAP, OOB
    # =================================================

    print("\n[INDEX VALIDATION]")

    train_indices = np.asarray(
        artifact["train_indices"],
        dtype=int
    )

    test_indices = np.asarray(
        artifact["test_indices"],
        dtype=int
    )

    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Train indices mengandung duplikasi.")

    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Test indices mengandung duplikasi.")

    if set(train_indices) & set(test_indices):
        raise ValueError("Data train dan test saling tumpang tindih.")

    if set(train_indices) | set(test_indices) != set(range(len(df))):
        raise ValueError(
            "Train dan test tidak mencakup seluruh dataset."
        )

    if len(test_indices) != metrics["holdout_size"]:
        raise ValueError("Ukuran holdout tidak sesuai.")

    print("[OK] Train-test split tidak mengalami overlap.")
    print("[OK] Seluruh baris dataset tercakup.")

    # Pastikan pembagian data masih sesuai dengan target
    from sklearn.model_selection import train_test_split

    expected_train, expected_test = train_test_split(
        np.arange(len(df)),
        test_size=metrics["test_size"],
        random_state=metrics["random_state"],
        stratify=y
    )

    if not np.array_equal(train_indices, expected_train):
        raise ValueError("Train split tidak sesuai konfigurasi.")

    if not np.array_equal(test_indices, expected_test):
        raise ValueError("Test split tidak sesuai konfigurasi.")

    print("[OK] Stratified split dapat direproduksi.")

    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]


    # =================================================
    # 5. VALIDASI OOB SETIAP CLASSIFIER
    # =================================================

    print("\n[OOB EVALUATION]")

    recomputed_oob = {}

    for name, model in models.items():

        bootstrap = np.asarray(
            artifact["bootstrap_indices"][name],
            dtype=int
        )

        saved_oob = np.asarray(
            artifact["oob_indices"][name],
            dtype=int
        )

        if not np.all(np.isin(bootstrap, train_indices)):
            raise ValueError(
                f"{name}: bootstrap menggunakan data di luar train."
            )

        if len(bootstrap) != len(train_indices):
            raise ValueError(
                f"{name}: ukuran bootstrap tidak sesuai."
            )

        expected_oob = np.setdiff1d(
            train_indices,
            np.unique(bootstrap)
        )

        if not np.array_equal(
            np.sort(saved_oob),
            expected_oob
        ):
            raise ValueError(
                f"{name}: OOB indices tidak sesuai bootstrap."
            )

        if len(saved_oob) == 0:
            raise ValueError(
                f"{name}: tidak memiliki sampel OOB."
            )

        if set(saved_oob) & set(test_indices):
            raise ValueError(
                f"{name}: data test masuk ke OOB."
            )

        X_oob = X.iloc[saved_oob]
        y_oob = y.iloc[saved_oob]

        predictions = model.predict(X_oob)

        score = accuracy_score(
            y_oob,
            predictions
        )

        recomputed_oob[name] = float(score)

        check_close(
            f"{name} OOB Accuracy",
            score,
            metrics["oob_accuracy"][name]
        )

        if len(saved_oob) != metrics["oob_sample_count"][name]:
            raise AssertionError(
                f"{name}: jumlah sampel OOB tidak sesuai."
            )

        print(
            f"     Jumlah sampel OOB: {len(saved_oob)}"
        )

    mean_oob = float(
        np.mean(list(recomputed_oob.values()))
    )

    check_close(
        "Mean OOB Accuracy",
        mean_oob,
        metrics["mean_oob_accuracy"]
    )


    # =================================================
    # 6. HITUNG ULANG HOLDOUT ENSEMBLE
    # =================================================

    print("\n[HOLDOUT EVALUATION]")

    probability_list = []

    for name, model in models.items():

        raw_probabilities = model.predict_proba(X_test)

        model_classes = [
            str(value)
            for value in model.named_steps[
                "classifier"
            ].classes_
        ]

        if set(model_classes) != set(classes):
            raise ValueError(
                f"Urutan kelas {name} tidak sesuai."
            )

        aligned = np.column_stack([
            raw_probabilities[:, model_classes.index(label)]
            for label in classes
        ])

        probability_list.append(aligned)

    ensemble_probabilities = np.mean(
        probability_list,
        axis=0
    )

    predictions = np.asarray(classes)[
        np.argmax(ensemble_probabilities, axis=1)
    ]

    holdout_accuracy = accuracy_score(
        y_test,
        predictions
    )

    check_close(
        "Holdout Accuracy",
        holdout_accuracy,
        metrics["holdout_accuracy"]
    )

    yes_index = classes.index("YES")

    roc_auc = roc_auc_score(
        (y_test == "YES").astype(int),
        ensemble_probabilities[:, yes_index]
    )

    check_close(
        "ROC-AUC",
        roc_auc,
        metrics["roc_auc"]
    )


    # =================================================
    # 7. CLASSIFICATION REPORT
    # =================================================

    print("\n[CLASSIFICATION REPORT]")

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    check_report(
        report,
        metrics["classification_report"]
    )


    # =================================================
    # 8. CONFUSION MATRIX
    # =================================================

    print("\n[CONFUSION MATRIX]")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    saved_cm = np.asarray(
        metrics["confusion_matrix"]
    )

    if not np.array_equal(cm, saved_cm):
        raise AssertionError(
            "Confusion matrix hasil hitung ulang berbeda."
        )

    print("[OK] Confusion Matrix sesuai.")
    print("\nUrutan kelas:", classes)
    print(cm)


    # =================================================
    # 9. RINGKASAN
    # =================================================

    print("\n" + "=" * 65)
    print("EVALUATION VALIDATION PASSED")
    print("=" * 65)

    print("\nRINGKASAN HASIL:")

    print(
        f"Mean OOB Accuracy : {mean_oob * 100:.2f}%"
    )

    print(
        f"Holdout Accuracy  : {holdout_accuracy * 100:.2f}%"
    )

    print(
        f"ROC-AUC           : {roc_auc:.4f}"
    )

    print(
        f"Jumlah data test  : {len(test_indices)}"
    )

    print("\nSemua metrik sesuai dengan metrics.json.")


if __name__ == "__main__":
    main()