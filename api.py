"""REST API (FastAPI) + Gradio UI untuk model ensemble LUNG_CANCER.

Satu proses, satu port:
  GET  /                     -> Gradio UI (dipasang lewat mount_gradio_app)
  GET  /docs                 -> Swagger UI (OpenAPI otomatis)
  GET  /api/health           -> status aplikasi
  GET  /api/features         -> skema fitur untuk membangun form
  GET  /api/metrics          -> akurasi OOB tiap base classifier + holdout
  POST /api/predict          -> prediksi + simpan pasien + link laporan PDF
  GET  /api/patients         -> riwayat prediksi (paginasi)
  GET  /api/dashboard        -> statistik agregat
  GET  /api/reports/{id}.pdf -> unduh laporan PDF (dibuat ulang bila file hilang)

Jalankan lokal:  uvicorn api:app --reload --port 7860
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import gradio as gr
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

import app as core
from app import (
    BINARY_FEATURES, CLASSES, ENGINE, FEATURE_LABELS, FEATURES, IS_POSTGRES,
    METRICS, MODELS, REPORT_DIR, demo, make_pdf, save_patient,
    _clean_features, run_ensemble, evaluation_table,
    patient_contributions, patient_record,
)
import agent_core
import explain
import kb

api = FastAPI(
    title="Lung Cancer Ensemble API",
    version="1.0.0",
    description=(
        "Aplikasi prediksi LUNG_CANCER dengan ensemble 4 base classifier. "
        "Prediksi disertai akurasi OOB tiap base classifier (data train asli yang "
        "tidak masuk bootstrap). **Bukan alat diagnosis klinis.**"
    ),
)


# ----------------------------------------------------------------------------
# Skema request/response
# ----------------------------------------------------------------------------
class PatientIn(BaseModel):
    patient_code: str = Field(..., max_length=100, examples=["P-0001"],
                              description="Kode pasien anonim (jangan nama/NIK).")
    age: int = Field(..., ge=1, le=120, examples=[62])
    gender: str = Field(..., pattern="^[MF]$", examples=["M"],
                        description="M atau F.")
    features: dict[str, int] = Field(
        ...,
        description=(
            "Fitur biner dataset, nilai 1 (tidak) atau 2 (ya). "
            "Kunci yang wajib: " + ", ".join(BINARY_FEATURES)
        ),
        examples=[{f: 2 for f in BINARY_FEATURES}],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "patient_code": "P-0001", "age": 62, "gender": "M",
                "features": {f: 2 for f in BINARY_FEATURES},
            }
        }
    }


class BaseClassifierScore(BaseModel):
    name: str
    oob_accuracy: float | None
    oob_sample_count: int | None
    probability_on_prediction: float


class ExplanationOut(BaseModel):
    patient_id: int
    prediction: str
    enabled: bool
    explanation: str
    tools_used: list[str]
    steps: int
    model: str


class KnowledgeHit(BaseModel):
    id: str
    title: str
    score: float
    tags: list[str]
    text: str
    citation: str


class ContributionOut(BaseModel):
    feature: str
    value: Any
    reference: Any
    probability_predicted_class: float
    probability_after_ablation: float
    delta: float


class PredictionOut(BaseModel):
    id: int
    created_at: str
    patient_code: str
    prediction: str
    probabilities: dict[str, float]
    base_classifiers: list[BaseClassifierScore]
    mean_oob_accuracy: float
    holdout_accuracy: float
    report_url: str
    contributions: list[ContributionOut] = Field(
        default_factory=list,
        description="Kontribusi fitur terhadap keluaran model (ablation), bukan penyebab penyakit.",
    )


# ----------------------------------------------------------------------------
# Helper
# ----------------------------------------------------------------------------
def _fetch_patient(patient_id: int) -> dict[str, Any]:
    with ENGINE.connect() as conn:
        row = conn.execute(
            text("""SELECT id, created_at, patient_code, prediction, probabilities,
                           model_probabilities, features
                    FROM patients WHERE id = :pid"""),
            {"pid": patient_id},
        ).mappings().first()
    if row is None:
        raise HTTPException(status_code=404, detail="Rekam prediksi tidak ditemukan.")
    return dict(row)


def _ensure_pdf(patient_id: int) -> str:
    """Kembalikan path PDF; buat ulang dari database bila file sudah hilang
    (filesystem Heroku ephemeral, jadi tidak boleh bergantung pada file lama)."""
    path = REPORT_DIR / f"prediction_{patient_id}.pdf"
    if path.exists():
        return str(path)
    row = _fetch_patient(patient_id)
    make_pdf(
        patient_id, row["created_at"], row["patient_code"], row["prediction"],
        json.loads(row["probabilities"]), json.loads(row["model_probabilities"]),
        json.loads(row["features"]),
    )
    return str(path)


# ----------------------------------------------------------------------------
# Endpoint
# ----------------------------------------------------------------------------
@api.get("/api/health", tags=["system"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "database": "PostgreSQL" if IS_POSTGRES else "SQLite",
        "base_classifiers": list(MODELS),
        "features": len(FEATURES),
        "classes": CLASSES,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@api.get("/api/features", tags=["metadata"])
def features_schema() -> dict[str, Any]:
    return {
        "target": "LUNG_CANCER",
        "classes": CLASSES,
        "features": [
            {
                "name": name,
                "label": FEATURE_LABELS.get(name, name),
                "type": "numeric" if name == "AGE" else ("categorical" if name == "GENDER" else "binary"),
                "allowed": (
                    ["M", "F"] if name == "GENDER"
                    else ([1, 2] if name in BINARY_FEATURES else "1-120")
                ),
            }
            for name in FEATURES
        ],
    }


@api.get("/api/metrics", tags=["metadata"])
def metrics() -> dict[str, Any]:
    return {
        "mean_oob_accuracy": METRICS.get("mean_oob_accuracy"),
        "holdout_accuracy": METRICS.get("holdout_accuracy"),
        "holdout_size": METRICS.get("holdout_size"),
        "roc_auc": METRICS.get("roc_auc"),
        "dataset_rows": METRICS.get("dataset_rows"),
        "oob_accuracy": METRICS.get("oob_accuracy"),
        "oob_sample_count": METRICS.get("oob_sample_count"),
        "confusion_matrix": METRICS.get("confusion_matrix"),
        "base_classifiers": evaluation_table().to_dict(orient="records"),
        "note": METRICS.get("note"),
    }


@api.post("/api/predict", response_model=PredictionOut, tags=["prediction"])
def predict(payload: PatientIn) -> PredictionOut:
    code = str(payload.patient_code or "").strip()
    if not code:
        raise HTTPException(status_code=422, detail="patient_code wajib diisi.")
    try:
        frame = _clean_features({**payload.features, "AGE": payload.age, "GENDER": payload.gender})
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    prediction, probs, per_model = run_ensemble(frame)
    patient_id, created, _features = save_patient(code, frame, prediction, probs, per_model)

    contributions = [
        ContributionOut(**c) for c in explain.local_contributions(frame)[:8]
    ]
    scores = [
        BaseClassifierScore(
            name=name,
            oob_accuracy=METRICS.get("oob_accuracy", {}).get(name),
            oob_sample_count=METRICS.get("oob_sample_count", {}).get(name),
            probability_on_prediction=float(p[prediction]),
        )
        for name, p in per_model.items()
    ]
    return PredictionOut(
        id=patient_id,
        created_at=created,
        patient_code=code,
        prediction=prediction,
        probabilities=probs,
        base_classifiers=scores,
        mean_oob_accuracy=float(METRICS.get("mean_oob_accuracy", 0)),
        holdout_accuracy=float(METRICS.get("holdout_accuracy", 0)),
        report_url=f"/api/reports/{patient_id}.pdf",
        contributions=contributions,
    )


@api.get("/api/patients", tags=["history"])
def patients(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    with ENGINE.connect() as conn:
        rows = conn.execute(
            text("""SELECT id, created_at, patient_code, age, gender, prediction
                    FROM patients ORDER BY id DESC LIMIT :lim OFFSET :off"""),
            {"lim": limit, "off": offset},
        ).mappings().all()
        total = conn.execute(text("SELECT COUNT(*) FROM patients")).scalar_one()
    return {"total": int(total), "limit": limit, "offset": offset,
            "items": [dict(r) for r in rows]}


@api.get("/api/dashboard", tags=["history"])
def dashboard() -> dict[str, Any]:
    with ENGINE.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM patients")).scalar_one()
        counts = conn.execute(
            text("SELECT prediction, COUNT(*) AS total FROM patients GROUP BY prediction")
        ).mappings().all()
    per_class = {str(r["prediction"]): int(r["total"]) for r in counts}
    return {
        "total_predictions": int(total),
        "per_class": per_class,
        "mean_oob_accuracy": METRICS.get("mean_oob_accuracy"),
        "holdout_accuracy": METRICS.get("holdout_accuracy"),
        "database": "PostgreSQL" if IS_POSTGRES else "SQLite",
    }


def _prediction_views(row: dict[str, Any]) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Bangun ringkasan + tabel yang bentuknya sama dengan output UI Gradio."""
    prediction = str(row["prediction"])
    probs = json.loads(row["probabilities"])
    per_model = json.loads(row["model_probabilities"])
    mean_oob = METRICS.get("mean_oob_accuracy", 0)
    markdown = (
        f"## Hasil prediksi: **{prediction}**\n\n"
        f"ID rekam prediksi: **{row['id']}** · "
        f"Rata-rata akurasi OOB base classifier: **{mean_oob * 100:.2f}%**"
    )
    model_rows = [
        [name, f"{METRICS.get('oob_accuracy', {}).get(name, 0) * 100:.2f}%",
         f"{per_model[name][prediction] * 100:.2f}%"]
        for name in per_model
    ]
    model_table = pd.DataFrame(model_rows, columns=["Base classifier", "Akurasi OOB",
                                                     "Probabilitas kelas prediksi"])
    prob_table = pd.DataFrame([[cls, f"{p * 100:.2f}%"] for cls, p in probs.items()],
                              columns=["Kelas", "Probabilitas ensemble"])
    return markdown, model_table, prob_table


@api.get("/api/agent/status", tags=["agent"])
def agent_status() -> dict[str, Any]:
    """Status agent, daftar tool, dan statistik knowledge base."""
    return agent_core.status()


@api.get("/api/xai/global", tags=["xai"])
def xai_global() -> dict[str, Any]:
    """Permutation importance per base classifier pada data holdout."""
    table = explain.global_importance()
    return {
        "method": "permutation importance (ROC-AUC drop on holdout, 20 repeats)",
        "n_samples": int((explain.artifact()["test_indices"]).__len__()),
        "rows": table.to_dict(orient="records"),
        "disclaimer": explain.disclaimer(),
    }


@api.get("/api/xai/local/{patient_id}", tags=["xai"])
def xai_local(patient_id: int, top_k: int = Query(6, ge=1, le=15)) -> dict[str, Any]:
    """Kontribusi fitur untuk satu rekam, dihitung dari data database + model nyata."""
    result = patient_contributions(patient_id, top_k=top_k)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@api.get("/api/knowledge/topics", tags=["knowledge"])
def knowledge_topics() -> dict[str, Any]:
    return {"stats": kb.stats(), "topics": kb.topics()}


@api.get("/api/knowledge", response_model=list[KnowledgeHit], tags=["knowledge"])
def knowledge_search(
    q: str = Query(..., min_length=1, description="Kata kunci pencarian"),
    top_k: int = Query(3, ge=1, le=10),
) -> list[KnowledgeHit]:
    """Pencarian knowledge base lokal (TF-IDF + cosine similarity)."""
    return [KnowledgeHit(**hit) for hit in kb.search(q, top_k=top_k)]


@api.post("/api/explain/{patient_id}", response_model=ExplanationOut, tags=["agent"])
def explain_patient(patient_id: int) -> ExplanationOut:
    """Jalankan AI agent (Groq + tool calling) untuk menjelaskan satu rekam prediksi.

    Nama fungsi sengaja bukan `explain` agar tidak menutupi modul `explain.py`.

    Agent tidak boleh mendiagnosis; hanya menjelaskan hasil model dan keterbatasannya.
    """
    row = _fetch_patient(patient_id)
    markdown, model_table, prob_table = _prediction_views(row)
    outcome = agent_core.run(
        markdown, model_table, prob_table,
        metrics=METRICS, feature_labels=FEATURE_LABELS,
        patient_id=patient_id,
        record_lookup=patient_record,
        contributions_lookup=patient_contributions,
    )
    return ExplanationOut(
        patient_id=patient_id,
        prediction=str(row["prediction"]),
        enabled=outcome["enabled"],
        explanation=outcome["text"],
        tools_used=outcome["tools_used"],
        steps=outcome["steps"],
        model=outcome["model"],
    )


@api.get("/api/reports/{patient_id}.pdf", tags=["report"],
         response_class=FileResponse)
def report(patient_id: int) -> FileResponse:
    path = _ensure_pdf(patient_id)
    return FileResponse(path, media_type="application/pdf",
                        filename=f"prediction_{patient_id}.pdf")


# ----------------------------------------------------------------------------
# Gradio UI dipasang di root, sehingga satu container melayani UI + API.
# ----------------------------------------------------------------------------
app = gr.mount_gradio_app(api, demo, path="/")
