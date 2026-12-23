"""Explainable AI untuk model ensemble.

Dua tingkat penjelasan, keduanya model-agnostic sehingga sah untuk keempat
pipeline (Random Forest, Extra Trees, Gradient Boosting, Logistic Regression):

1. GLOBAL  — permutation importance pada data holdout: seberapa besar
   penurunan performa tiap base classifier ketika satu fitur diacak.
2. LOKAL   — atribusi per pasien dengan metode ablation: satu fitur diganti
   nilai acuan (mode untuk biner/GENDER, median untuk AGE), lalu diukur
   perubahan probabilitas kelas hasil prediksi ensemble.

PENTING: semua angka di sini menjelaskan KONTRIBUSI TERHADAP KELUARAN MODEL,
bukan penyebab penyakit. Model hanya menangkap korelasi pada dataset kecil.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "ensemble_model.joblib"
DATA_PATH = ROOT / "data" / "lung_cancer.csv"
CACHE_PATH = ROOT / "artifacts" / "permutation_importance_by_model.json"

RANDOM_STATE = 42
N_REPEATS = 20
POSITIVE = "YES"

_ARTIFACT: dict[str, Any] | None = None
_REFERENCE: dict[str, Any] | None = None


def artifact() -> dict[str, Any]:
    global _ARTIFACT
    if _ARTIFACT is None:
        _ARTIFACT = joblib.load(ARTIFACT_PATH)
    return _ARTIFACT


def features() -> list[str]:
    return list(artifact()["feature_columns"])


def _dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.upper()
    return df


# ---------------------------------------------------------------- ensemble ----
def ensemble_probability(frame: pd.DataFrame) -> float:
    """Probabilitas kelas YES hasil rata-rata keempat base classifier."""
    return float(np.mean([m.predict_proba(frame)[0][1] for m in artifact()["models"].values()]))


def reference_values() -> dict[str, Any]:
    """Nilai acuan tiap fitur diambil dari data TRAIN (bukan data test)."""
    global _REFERENCE
    if _REFERENCE is None:
        df = _dataset()
        train = df.loc[artifact()["train_indices"]]
        ref: dict[str, Any] = {}
        for name in features():
            series = train[name]
            ref[name] = float(series.median()) if name == "AGE" else series.mode().iloc[0]
        _REFERENCE = ref
    return _REFERENCE


# ------------------------------------------------------------------- global ---
def global_importance(force: bool = False) -> pd.DataFrame:
    """Permutation importance per base classifier + rata-ratanya pada holdout.

    Hasil di-cache ke artifacts/permutation_importance_by_model.json karena
    komputasinya (4 model x 15 fitur x 20 ulangan) tidak perlu diulang tiap start.
    """
    if CACHE_PATH.exists() and not force:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return pd.DataFrame(cached["rows"])

    art = artifact()
    df = _dataset()
    test_indices = art["test_indices"]
    X_test = df.loc[test_indices, features()]
    y_test = df.loc[test_indices, art["target"]].astype(str)
    y_bin = (y_test == POSITIVE).astype(int).to_numpy()

    rows: list[dict[str, Any]] = []
    per_model: dict[str, dict[str, float]] = {}
    for model_name, model in art["models"].items():
        result = permutation_importance(
            model, X_test, y_test,
            scoring="roc_auc", n_repeats=N_REPEATS, random_state=RANDOM_STATE,
        )
        per_model[model_name] = {
            f: float(v) for f, v in zip(features(), result.importances_mean)
        }

    for i, name in enumerate(features()):
        values = [per_model[m][name] for m in per_model]
        rows.append({
            "feature": name,
            "importance_mean": float(np.mean(values)),
            "importance_std": float(np.std(values)),
            "min_model": min(per_model, key=lambda m: per_model[m][name]),
            "max_model": max(per_model, key=lambda m: per_model[m][name]),
            **{f"imp__{m}": per_model[m][name] for m in per_model},
        })

    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    CACHE_PATH.write_text(json.dumps({
        "metric": "roc_auc drop on holdout (permutation, n_repeats=%d)" % N_REPEATS,
        "n_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "models": list(per_model),
        "rows": rows,
    }, indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def global_importance_table() -> pd.DataFrame:
    """Tabel siap tampil (Bahasa Indonesia) untuk UI/PDF."""
    df = global_importance()
    out = pd.DataFrame({
        "Fitur": df["feature"],
        "Kontribusi rata-rata (Δ ROC-AUC)": df["importance_mean"].round(4),
        "Simpangan antar model": df["importance_std"].round(4),
        "Paling berpengaruh di": df["max_model"],
        "Paling lemah di": df["min_model"],
    })
    return out


# -------------------------------------------------------------------- lokal ---
def _plain(value: Any) -> Any:
    """Ubah tipe numpy ke tipe Python asli agar aman untuk JSON/Pydantic."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return str(value)
    return value


def local_contributions(
    frame: pd.DataFrame, top_k: int | None = None
) -> list[dict[str, Any]]:
    """Atribusi lokal per pasien dengan ablation terhadap nilai acuan.

    delta = P(kelas prediksi) - P(kelas prediksi setelah fitur diganti nilai acuan)
    delta positif -> fitur mendorong keluaran ke kelas prediksi.
    delta negatif -> fitur menahan keluaran dari kelas prediksi.
    """
    if len(frame) != 1:
        raise ValueError("local_contributions membutuhkan tepat satu baris data.")
    row = frame.iloc[[0]].copy()
    baseline = reference_values()

    p_base = ensemble_probability(row)
    predicted = POSITIVE if p_base >= 0.5 else "NO"
    ref_probs = {POSITIVE: p_base, "NO": 1.0 - p_base}

    results: list[dict[str, Any]] = []
    for name in features():
        original = row.iloc[0][name]
        # Baris baru (bukan mutasi in-place) supaya dtype tetap konsisten.
        ablated_values = {f: row.iloc[0][f] for f in features()}
        ablated_values[name] = baseline[name]
        ablated = pd.DataFrame([ablated_values], columns=features())
        p_new = ensemble_probability(ablated)
        new_probs = {POSITIVE: p_new, "NO": 1.0 - p_new}
        results.append({
            "feature": name,
            "value": _plain(original),
            "reference": _plain(baseline[name]),
            "probability_predicted_class": round(ref_probs[predicted], 6),
            "probability_after_ablation": round(new_probs[predicted], 6),
            "delta": round(ref_probs[predicted] - new_probs[predicted], 6),
        })

    results.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return results[:top_k] if top_k else results


def contributions_for(features_row: dict[str, Any], top_k: int | None = None) -> list[dict[str, Any]]:
    """Versi praktis: terima dict fitur (mis. hasil json.loads dari database)."""
    frame = pd.DataFrame([{f: features_row[f] for f in features()}], columns=features())
    return local_contributions(frame, top_k=top_k)


def local_table(contributions: list[dict[str, Any]], labels: dict[str, str] | None = None) -> pd.DataFrame:
    """Tabel kontribusi siap tampil."""
    labels = labels or {}
    return pd.DataFrame({
        "Fitur": [labels.get(c["feature"], c["feature"]) for c in contributions],
        "Nilai pasien": [c["value"] for c in contributions],
        "Nilai acuan (data train)": [c["reference"] for c in contributions],
        "Δ probabilitas kelas prediksi": [c["delta"] for c in contributions],
        "Arah": ["mendorong" if c["delta"] > 0 else ("menahan" if c["delta"] < 0 else "netral")
                 for c in contributions],
    })


DEMO_PROFILE = {
    "GENDER": "M", "AGE": 58,
    "SMOKING": 2, "YELLOW_FINGERS": 2, "ANXIETY": 1, "PEER_PRESSURE": 1,
    "CHRONIC DISEASE": 1, "FATIGUE": 2, "ALLERGY": 1, "WHEEZING": 1,
    "ALCOHOL CONSUMING": 1, "COUGHING": 2, "SHORTNESS OF BREATH": 1,
    "SWALLOWING DIFFICULTY": 1, "CHEST PAIN": 1,
}


def load_patient(patient_id: int) -> dict[str, Any]:
    """Ambil fitur satu rekam dari database SQLite (untuk CLI --patient)."""
    path = Path(os.getenv("SQLITE_PATH", str(ROOT / "patients.db")))
    if not path.exists():
        raise SystemExit(f"Database tidak ditemukan: {path}")
    con = sqlite3.connect(path)
    try:
        row = con.execute(
            "SELECT id, patient_code, prediction, features FROM patients WHERE id = ?",
            (int(patient_id),),
        ).fetchone()
    finally:
        con.close()
    if row is None:
        raise SystemExit(f"Rekam id {patient_id} tidak ada di {path.name}.")
    return {
        "id": row[0], "patient_code": row[1], "prediction": row[2],
        "features": json.loads(row[3]),
    }


def disclaimer() -> str:
    return (
        "Nilai kontribusi menjelaskan pengaruh sebuah fitur terhadap KELUARAN MODEL, "
        "bukan penyebab penyakit pada pasien. Model hanya menangkap korelasi pada dataset "
        "penelitian berukuran kecil yang tidak seimbang; angka ini bukan bukti kausal dan "
        "bukan dasar diagnosis."
    )


def _print_local(profile: dict[str, Any], title: str, top_k: int = 8) -> None:
    frame = pd.DataFrame([{f: profile[f] for f in features()}], columns=features())
    p_yes = ensemble_probability(frame)
    label = POSITIVE if p_yes >= 0.5 else "NO"
    print(f"\n=== {title} ===")
    print(f"P(YES) = {p_yes:.4f} -> prediksi ensemble: {label}")
    print(local_table(local_contributions(frame, top_k=top_k)).to_string(index=False))
    print("\nCatatan: delta = pengaruh fitur terhadap KELUARAN MODEL, bukan penyebab penyakit.")
    if max(p_yes, 1 - p_yes) > 0.99:
        print("Peringatan: probabilitas sudah jenuh (~1.00), sehingga delta semua fitur "
              "tampak kecil. Untuk demo yang informatif, pilih profil campuran atau "
              "rekam dengan probabilitas mendekati 0.5.")


if __name__ == "__main__":  # python explain.py [--patient ID]
    print("=== Permutation importance global (holdout) ===")
    print(global_importance_table().to_string(index=False))

    args = sys.argv[1:]
    if args and args[0] in ("--patient", "-p") and len(args) > 1:
        record = load_patient(args[1])
        _print_local(record["features"],
                     f"Atribusi lokal rekam id {record['id']} ({record['patient_code']}), "
                     f"tersimpan sebagai {record['prediction']}")
    else:
        _print_local(DEMO_PROFILE, "Contoh atribusi lokal: profil campuran (4 gejala = Ya)")
        print("\nTip: python explain.py --patient 3   untuk menjelaskan rekam di patients.db")
