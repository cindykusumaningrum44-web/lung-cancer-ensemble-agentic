"""Pengujian keseluruhan sistem (butir 6) — jalankan di terminal:

    .venv\\Scripts\\python.exe tests/test_system.py              # tanpa memanggil Groq
    .venv\\Scripts\\python.exe tests/test_system.py --with-groq  # ikut 1 panggilan Groq

Tidak memakai pytest agar tidak perlu dependency tambahan. Exit code 1 bila ada
pemeriksaan yang gagal (cocok untuk CI).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WITH_GROQ = "--with-groq" in sys.argv

# --- isolasi: database & PDF ke folder sementara, jangan sentuh data asli ------
TMP = Path(tempfile.mkdtemp(prefix="lce_test_"))
os.environ["SQLITE_PATH"] = str(TMP / "test.db")
os.environ["REPORT_DIR"] = str(TMP / "reports")
os.environ["DATABASE_URL"] = ""
if not WITH_GROQ:
    os.environ["GROQ_API_KEY"] = ""  # paksa jalur "agent belum aktif"

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str):
    def wrapper(fn):
        try:
            fn()
            RESULTS.append((True, name, ""))
        except AssertionError as exc:
            RESULTS.append((False, name, str(exc) or "assert gagal"))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((False, name, f"{type(exc).__name__}: {exc}"))
            if os.getenv("VERBOSE"):
                traceback.print_exc()
        return fn
    return wrapper


# --- impor aplikasi (memicu init_db + build UI Gradio) -----------------------
import pandas as pd  # noqa: E402

import app  # noqa: E402
import agent_core  # noqa: E402
import explain  # noqa: E402
import kb  # noqa: E402
import api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(api.app)
FEATURES = list(app.FEATURES)
BINARY = list(app.BINARY_FEATURES)
STATE: dict[str, int] = {}

payload_all_ya = {"patient_code": "TEST-YES", "age": 62, "gender": "M",
                  "features": {f: 2 for f in BINARY}}
payload_all_tidak = {"patient_code": "TEST-NO", "age": 40, "gender": "F",
                     "features": {f: 1 for f in BINARY}}


# =========================== 1. artefak & dataset ============================
@check("1a. Artefak model dimuat (4 base classifier, 15 fitur, kelas NO/YES)")
def _():
    assert len(app.MODELS) == 4, f"model={len(app.MODELS)}"
    assert len(FEATURES) == 15, f"fitur={len(FEATURES)}"
    assert app.CLASSES == ["NO", "YES"], app.CLASSES
    for required in ("Random Forest", "Extra Trees", "Gradient Boosting", "Logistic Regression"):
        assert required in app.MODELS, f"hilang {required}"


@check("1b. metrics.json konsisten (rata-rata OOB = mean akurasi tiap model)")
def _():
    oob = app.METRICS["oob_accuracy"]
    mean = sum(oob.values()) / len(oob)
    assert abs(mean - app.METRICS["mean_oob_accuracy"]) < 1e-9, f"{mean} != {app.METRICS['mean_oob_accuracy']}"
    assert len(oob) == 4, oob


@check("1c. Dataset sesuai metadata (jumlah baris & fitur)")
def _():
    df = pd.read_csv(ROOT / "data" / "lung_cancer.csv")
    df.columns = df.columns.str.strip()
    assert len(df) == app.METRICS["dataset_rows"], f"{len(df)} != {app.METRICS['dataset_rows']}"
    assert len(df.columns) - 1 == app.METRICS["feature_count"]


# ============================ 2. model & validasi ============================
@check("2a. Prediksi menghasilkan label + probabilitas yang menjumlah 1")
def _():
    frame = app._clean_features({**{f: 2 for f in BINARY}, "AGE": 62, "GENDER": "M"})
    label, probs, per_model = app.run_ensemble(frame)
    assert label in ("YES", "NO"), label
    assert abs(sum(probs.values()) - 1.0) < 1e-6, sum(probs.values())
    assert len(per_model) == 4
    assert probs[label] == max(probs.values())


@check("2b. Prediksi deterministik (input sama -> hasil sama)")
def _():
    frame = app._clean_features({**{f: 2 for f in BINARY}, "AGE": 62, "GENDER": "M"})
    a = app.run_ensemble(frame)[1]
    b = app.run_ensemble(frame)[1]
    assert a == b, (a, b)


@check("2c. Validasi menolak usia di luar 1-120")
def _():
    try:
        app._clean_features({**{f: 2 for f in BINARY}, "AGE": 999, "GENDER": "M"})
    except ValueError:
        return
    raise AssertionError("usia 999 lolos validasi")


@check("2d. Validasi menolak GENDER selain M/F dan fitur biner selain 1/2")
def _():
    try:
        app._clean_features({**{f: 2 for f in BINARY}, "AGE": 50, "GENDER": "X"})
        raise AssertionError("gender X lolos")
    except ValueError:
        pass
    bad = {f: 2 for f in BINARY}
    bad["SMOKING"] = 3
    try:
        app._clean_features({**bad, "AGE": 50, "GENDER": "M"})
        raise AssertionError("SMOKING=3 lolos")
    except ValueError:
        pass


@check("2e. Validasi menolak fitur yang tidak lengkap")
def _():
    try:
        app._clean_features({"AGE": 50, "GENDER": "M"})
        raise AssertionError("fitur kosong lolos")
    except ValueError:
        pass


# ============================== 3. database ==================================
@check("3a. Simpan pasien + hitung agregat dashboard")
def _():
    pid, created, _feat = app.save_patient(
        "TEST-DB", app._clean_features({**{f: 2 for f in BINARY}, "AGE": 55, "GENDER": "F"}),
        "YES", {"NO": 0.1, "YES": 0.9}, {m: {"NO": 0.1, "YES": 0.9} for m in app.MODELS},
    )
    STATE["pid"] = pid
    assert pid >= 1, pid
    hist = app.history()
    assert len(hist) >= 1, "riwayat kosong"
    summary, recent = app.dashboard_overview()
    assert "Total prediksi" in summary and len(recent) >= 1


# ================================ 4. PDF =====================================
@check("4a. PDF dibuat, valid, dan berisi data pasien")
def _():
    pid = STATE.get("pid") or 1
    path = Path(app.make_pdf(
        pid, "2026-01-01T00:00:00+07:00", "TEST-PDF", "YES",
        {"NO": 0.1, "YES": 0.9}, {m: {"NO": 0.1, "YES": 0.9} for m in app.MODELS},
        {f: 2 for f in FEATURES},
    ))
    assert path.exists(), "file PDF tidak ada"
    data = path.read_bytes()
    assert data[:5] == b"%PDF-", "header PDF salah"
    assert len(data) > 2000, f"PDF terlalu kecil: {len(data)}"


# ============================== 5. REST API ==================================
@check("5a. GET /api/health, /api/features, /api/metrics")
def _():
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and len(h["base_classifiers"]) == 4, h
    f = client.get("/api/features").json()
    assert len(f["features"]) == 15 and f["classes"] == ["NO", "YES"], f["classes"]
    m = client.get("/api/metrics").json()
    assert m["mean_oob_accuracy"] > 0.5 and len(m["base_classifiers"]) == 4


@check("5b. POST /api/predict mengembalikan skor OOB tiap base classifier")
def _():
    r = client.post("/api/predict", json=payload_all_ya)
    assert r.status_code == 200, r.text[:200]
    out = r.json()
    STATE["api_id"] = out["id"]
    assert out["prediction"] in ("YES", "NO")
    assert len(out["base_classifiers"]) == 4, out["base_classifiers"]
    for item in out["base_classifiers"]:
        assert item["oob_accuracy"] is not None and 0 <= item["oob_accuracy"] <= 1, item
        assert item["oob_sample_count"] > 0, item
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-6


@check("5c. POST /api/predict menolak payload tidak valid (422)")
def _():
    bad = dict(payload_all_ya, gender="X")
    assert client.post("/api/predict", json=bad).status_code == 422, "gender X diterima"
    missing = dict(payload_all_ya, features={"SMOKING": 2})
    assert client.post("/api/predict", json=missing).status_code == 422, "fitur kurang diterima"


@check("5d. GET /api/patients & /api/dashboard konsisten")
def _():
    p = client.get("/api/patients?limit=5").json()
    assert p["total"] >= 1 and len(p["items"]) >= 1, p
    d = client.get("/api/dashboard").json()
    assert d["total_predictions"] == p["total"], (d, p["total"])


@check("5e. GET /api/reports/{id}.pdf mengunduh PDF valid + 404 untuk id asing")
def _():
    r = client.get(f"/api/reports/{STATE['api_id']}.pdf")
    assert r.status_code == 200, r.status_code
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"
    assert client.get("/api/reports/999999.pdf").status_code == 404


@check("5f. Swagger /docs tersedia dan UI Gradio terpasang di /")
def _():
    assert client.get("/docs").status_code == 200
    root = client.get("/")
    assert root.status_code == 200 and b"gradio" in root.content.lower()


# =========================== 6. knowledge base ==============================
@check("6a. KB memuat semua entri dengan field wajib")
def _():
    st = kb.stats()
    assert st["entries"] >= 15, st
    for entry in kb.topics():
        assert entry["id"].startswith("KB-") and entry["title"], entry


@check("6b. Pencarian KB relevan dan selalu menyertakan sitasi")
def _():
    cases = {"akurasi oob": "KB-08", "privasi data pasien": "KB-14",
             "arti wheezing": "KB-04", "keterbatasan dataset": "KB-11"}
    for query, expected in cases.items():
        hits = kb.search(query, top_k=3)
        assert hits, f"tidak ada hasil untuk {query}"
        ids = [h["id"] for h in hits]
        assert expected in ids, f"{query} -> {ids}, harusnya memuat {expected}"
        for h in hits:
            assert h["citation"].startswith("[KB-") and h["score"] >= 0


@check("6c. GET /api/knowledge & /api/knowledge/topics")
def _():
    r = client.get("/api/knowledge", params={"q": "akurasi oob", "top_k": 2})
    assert r.status_code == 200, r.text[:200]
    hits = r.json()
    assert hits and hits[0]["citation"].startswith("[KB-"), hits
    t = client.get("/api/knowledge/topics").json()
    assert t["stats"]["entries"] >= 15 and len(t["topics"]) >= 15


# =============================== 7. agent ===================================
@check("7a. Agent punya 5 tool terdaftar dan loop dibatasi")
def _():
    st = agent_core.status()
    names = st["tools"]
    for expected in ("get_model_evaluation", "get_feature_dictionary", "search_knowledge_base",
                     "get_patient_record", "get_feature_contributions"):
        assert expected in names, names
    assert st["max_steps"] == agent_core.MAX_STEPS <= 5


@check("7b. GET /api/agent/status melaporkan status key dengan benar")
def _():
    st = client.get("/api/agent/status").json()
    assert st["enabled"] == agent_core.is_enabled(), st
    if not WITH_GROQ:
        assert st["enabled"] is False, "seharusnya nonaktif tanpa key"


@check("7c. POST /api/explain/{id} tidak pernah error 500 tanpa API key")
def _():
    r = client.post(f"/api/explain/{STATE['api_id']}")
    assert r.status_code == 200, r.text[:300]
    body = r.json()
    assert body["explanation"], "penjelasan kosong"
    if not WITH_GROQ:
        assert body["enabled"] is False
        assert "belum aktif" in body["explanation"].lower(), body["explanation"][:120]


@check("7d. Panggilan Groq sungguhan (hanya bila --with-groq)")
def _():
    if not WITH_GROQ:
        print("     (dilewati: jalankan dengan --with-groq untuk menguji Groq)")
        return
    r = client.post(f"/api/explain/{STATE['api_id']}")
    body = r.json()
    assert r.status_code == 200, r.text[:300]
    assert body["enabled"] is True, "GROQ_API_KEY tidak terbaca"
    assert len(body["explanation"]) > 80, body["explanation"][:120]
    STATE["groq_text"] = body["explanation"]
    STATE["groq_tools"] = body["tools_used"]
    print("     model :", body["model"])
    print("     tools :", body["tools_used"], "| putaran:", body["steps"])
    print("     jawaban:", body["explanation"][:160].replace("\n", " "), "...")


# ============================= 8. explainable AI =============================
@check("8a. Permutation importance global: 15 fitur, per base classifier, deterministik")
def _():
    imp = explain.global_importance()
    assert len(imp) == 15, len(imp)
    for model in app.MODELS:
        assert f"imp__{model}" in imp.columns, model
    means = list(imp["importance_mean"])
    assert means == sorted(means, reverse=True), means
    assert list(explain.global_importance()["feature"]) == list(imp["feature"]), "tidak deterministik"


@check("8b. Atribusi lokal: 15 fitur, urut |delta|, konsisten dengan probabilitas ensemble")
def _():
    frame = app._clean_features({**{f: 2 for f in BINARY}, "AGE": 62, "GENDER": "M"})
    contrib = explain.local_contributions(frame)
    assert len(contrib) == 15, len(contrib)
    deltas = [abs(c["delta"]) for c in contrib]
    assert deltas == sorted(deltas, reverse=True), deltas
    assert contrib == explain.local_contributions(frame), "tidak deterministik"
    p = explain.ensemble_probability(frame)
    assert abs(contrib[0]["probability_predicted_class"] - max(p, 1 - p)) < 1e-5
    assert set(contrib[0]) == {"feature", "value", "reference", "probability_predicted_class",
                              "probability_after_ablation", "delta"}


@check("8c. REST XAI: kontribusi di /api/predict, /api/xai/global, /api/xai/local, 404")
def _():
    r = client.post("/api/predict", json=payload_all_tidak)
    out = r.json()
    STATE["xai_id"] = out["id"]
    assert len(out["contributions"]) == 8, len(out["contributions"])
    local = client.get(f"/api/xai/local/{out['id']}?top_k=3").json()
    assert len(local["contributions"]) == 3
    assert "bukan penyebab" in local["note"]
    glob = client.get("/api/xai/global").json()
    assert len(glob["rows"]) == 15, len(glob["rows"])
    assert glob["method"].startswith("permutation importance")
    assert client.get("/api/xai/local/999999").status_code == 404


@check("8d. Laporan PDF memuat bagian kontribusi fitur (Explainable AI)")
def _():
    import reportlab.rl_config as rl_config
    frame = app._clean_features({**{f: 2 for f in BINARY}, "AGE": 60, "GENDER": "F"})
    pred, probs, per_model = app.run_ensemble(frame)
    contrib = explain.local_contributions(frame)
    rl_config.pageCompression = 0  # agar teks bisa diverifikasi langsung
    try:
        path = app.make_pdf(900001, "2026-01-01T00:00:00+07:00", "PDF-XAI", pred, probs,
                            per_model, frame.iloc[0].to_dict(), contributions=contrib)
        data = Path(path).read_bytes()
    finally:
        rl_config.pageCompression = 1
    assert data[:5] == b"%PDF-"
    assert b"Kontribusi fitur" in data, "bagian XAI tidak ada di PDF"
    assert b"penyebab penyakit" in data, "disclaimer XAI tidak ada di PDF"


# ===================== 9. agent terhubung ke fungsi nyata ====================
@check("9a. Tool get_patient_record membaca database nyata, bukan tebakan LLM")
def _():
    from sqlalchemy import text as sql_text
    pid = STATE["api_id"]
    rec = app.patient_record(pid)
    assert rec["id"] == pid and rec["prediction"] in ("YES", "NO"), rec
    with app.ENGINE.connect() as conn:
        row = conn.execute(sql_text("SELECT prediction, features FROM patients WHERE id = :p"),
                           {"p": pid}).mappings().first()
    assert row["prediction"] == rec["prediction"], (row["prediction"], rec["prediction"])
    assert json.loads(row["features"]) == rec["features"], "fitur tidak sama dengan database"
    assert "error" in app.patient_record(999999), "id asing harus menghasilkan error"


@check("9b. Tool get_feature_contributions memakai data DB + model sebenarnya")
def _():
    pid = STATE["api_id"]
    res = app.patient_contributions(pid, top_k=5)
    assert len(res["contributions"]) == 5, res
    expected = explain.contributions_for(app.patient_record(pid)["features"], top_k=5)
    assert res["contributions"] == expected, "kontribusi tidak dihitung dari data DB"
    assert "bukan penyebab" in res["note"]


@check("9c. Tool executor agent menjalankan fungsi Python nyata + menolak tanpa konteks")
def _():
    pid = STATE["api_id"]
    ctx = {"metrics": app.METRICS, "feature_labels": app.FEATURE_LABELS,
           "patient_id": pid, "record_lookup": app.patient_record,
           "contributions_lookup": app.patient_contributions}
    rec = agent_core._execute_tool("get_patient_record", json.dumps({"patient_id": pid}), ctx)
    assert rec["id"] == pid, rec
    contrib = agent_core._execute_tool(
        "get_feature_contributions", json.dumps({"patient_id": pid, "top_k": 3}), ctx)
    assert len(contrib["contributions"]) == 3, contrib
    hits = agent_core._execute_tool("search_knowledge_base", json.dumps({"query": "akurasi oob"}), ctx)
    assert hits[0]["citation"].startswith("[KB-"), hits
    assert "error" in agent_core._execute_tool("get_patient_record", "{}", {}), \
        "tanpa konteks harus error, bukan data palsu"


@check("9d. Tool pasien hanya didaftarkan bila ada patient_id")
def _():
    base = {s["function"]["name"] for s in agent_core.TOOL_SPECS}
    patient = {s["function"]["name"] for s in agent_core.PATIENT_TOOL_SPECS}
    assert not (base & patient), base & patient
    assert len(base) == 3 and len(patient) == 2, (base, patient)


# ============================== laporan akhir ===============================
def main() -> int:
    print("=" * 78)
    print("PENGUJIAN KESELURUHAN SISTEM — Lung Cancer Ensemble")
    print(f"Mode: {'DENGAN panggilan Groq' if WITH_GROQ else 'tanpa Groq (offline)'}")
    print(f"DB  : {os.environ['SQLITE_PATH']}")
    print(f"PDF : {os.environ['REPORT_DIR']}")
    print("=" * 78)
    for ok, name, err in RESULTS:
        print(f"{'[PASS]' if ok else '[FAIL]'} {name}")
        if not ok:
            print(f"        -> {err}")
    passed = sum(1 for ok, _, _ in RESULTS if ok)
    total = len(RESULTS)
    print("-" * 78)
    print(f"HASIL: {passed}/{total} pemeriksaan lulus")
    if passed != total:
        print("STATUS: ADA YANG GAGAL")
        return 1
    print("STATUS: SEMUA LULUS")
    if WITH_GROQ and STATE.get("groq_text"):
        print(f"\nJejak agent: tools={STATE.get('groq_tools')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
