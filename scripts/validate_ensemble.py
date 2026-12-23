from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "artifacts" / "ensemble_model.joblib"
DATA_PATH = ROOT / "data" / "lung_cancer.csv"

EXPECTED_MODELS = [
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "Logistic Regression",
]


def main():
    print("=" * 65)
    print("VALIDATING LUNG CANCER ENSEMBLE MODEL")
    print("=" * 65)

    # 1. Periksa file
    for path in [MODEL_PATH, DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {path}"
            )
        print(f"[OK] {path.name}")

    # 2. Load model dan dataset
    artifact = joblib.load(MODEL_PATH)

    models = artifact["models"]
    features = artifact["feature_columns"]
    classes = list(artifact["classes"])

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    print("\n[MODEL STRUCTURE]")
    print("Jumlah classifier:", len(models))
    print("Jumlah fitur:", len(features))
    print("Urutan kelas artifact:", classes)

    # 3. Validasi struktur
    if len(models) != 4:
        raise ValueError(
            "Ensemble harus memiliki tepat 4 classifier."
        )

    if set(models.keys()) != set(EXPECTED_MODELS):
        raise ValueError(
            f"Nama classifier tidak sesuai: {list(models.keys())}"
        )

    if len(classes) != 2:
        raise ValueError(
            "Model ini diharapkan memiliki dua kelas."
        )

    if len(set(classes)) != len(classes):
        raise ValueError("Terdapat kelas duplikat.")

    missing_features = set(features) - set(df.columns)

    if missing_features:
        raise ValueError(
            f"Fitur tidak ditemukan dalam dataset: {missing_features}"
        )

    X = df[features].copy()

    if X.isnull().any().any():
        raise ValueError(
            "Dataset memiliki nilai kosong pada fitur."
        )

    print("[OK] Struktur model dan fitur valid.")

    # 4. Ambil sampel pengujian
    sample_count = min(20, len(X))
    samples = X.iloc[:sample_count]

    print("\n[TEST DATA]")
    print("Jumlah sampel:", sample_count)

    all_probabilities = []

    # 5. Periksa setiap classifier
    print("\n[INDIVIDUAL CLASSIFIER VALIDATION]")

    for name, model in models.items():

        if not hasattr(model, "predict_proba"):
            raise TypeError(
                f"{name} tidak memiliki predict_proba()."
            )

        if not hasattr(model, "predict"):
            raise TypeError(
                f"{name} tidak memiliki predict()."
            )

        model_classes = list(model.classes_)

        if set(model_classes) != set(classes):
            raise ValueError(
                f"Urutan atau kelas {name} tidak sesuai. "
                f"Artifact: {classes}, Model: {model_classes}"
            )

        probabilities = model.predict_proba(samples)

        if probabilities.shape != (
            sample_count,
            len(model_classes)
        ):
            raise ValueError(
                f"Bentuk probabilitas {name} tidak sesuai."
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                f"{name} menghasilkan probabilitas tidak valid."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError(
                f"{name} menghasilkan probabilitas di luar 0–1."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6
        ):
            raise ValueError(
                f"Total probabilitas {name} tidak sama dengan 1."
            )

        # Samakan urutan probabilitas dengan artifact
        aligned_probabilities = np.column_stack([
            probabilities[:, model_classes.index(label)]
            for label in classes
        ])

        predictions = model.predict(samples)

        probability_predictions = np.array([
            classes[index]
            for index in np.argmax(
                aligned_probabilities,
                axis=1
            )
        ])

        if not np.array_equal(
            predictions,
            probability_predictions
        ):
            raise ValueError(
                f"Prediksi {name} tidak konsisten dengan probabilitas."
            )

        all_probabilities.append(aligned_probabilities)

        print(f"[OK] {name}")
        print("     Kelas model:", model_classes)
        print("     Prediksi sampel pertama:", predictions[0])

    # 6. Hitung rata-rata ensemble
    print("\n[ENSEMBLE VALIDATION]")

    average_probabilities = np.mean(
        all_probabilities,
        axis=0
    )

    ensemble_predictions = np.array([
        classes[index]
        for index in np.argmax(
            average_probabilities,
            axis=1
        )
    ])

    if not np.allclose(
        average_probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    ):
        raise ValueError(
            "Probabilitas rata-rata ensemble tidak valid."
        )

    print("[OK] Rata-rata probabilitas berhasil dihitung.")
    print("[OK] Total probabilitas ensemble valid.")

    # 7. Tampilkan hasil sampel pertama
    print("\n[FIRST SAMPLE RESULT]")

    for name, probabilities in zip(
        models.keys(),
        all_probabilities
    ):
        print(f"\n{name}")

        for label, probability in zip(
            classes,
            probabilities[0]
        ):
            print(f"{label}: {probability:.6f}")

    print("\nRata-rata probabilitas ensemble:")

    for label, probability in zip(
        classes,
        average_probabilities[0]
    ):
        print(f"{label}: {probability:.6f}")

    print(
        "\nPrediksi akhir:",
        ensemble_predictions[0]
    )

    print("\n" + "=" * 65)
    print("ENSEMBLE VALIDATION PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()