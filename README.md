---
title: Lung Cancer Ensemble
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: hf_api.py
pinned: false
---

# Lung Cancer Ensemble — Agentic AI + Gradio

Aplikasi demonstrasi akademik untuk dataset `lung_cancer.csv`. Empat model base classifier yang sudah dilatih dipakai untuk menghasilkan rata-rata probabilitas kelas. Aplikasi menampilkan akurasi OOB masing-masing base classifier, menyimpan rekam prediksi, membuat PDF, dan menyediakan AI agent penjelas berbasis Groq dengan tool calling terbatas.

> **Peringatan:** bukan alat diagnosis, skrining, triase, atau rekomendasi terapi. Jangan gunakan untuk keputusan medis. Dataset kecil dan tidak seimbang; metrik bukan bukti performa klinis.

## Isi
- `app.py`: UI Gradio, inference ensemble, database, PDF, dan agent Groq.
- `api.py`: REST API FastAPI; memasang UI Gradio pada `/` sehingga satu container melayani UI + API.
- `agent_core.py`: AI agent (loop tool-calling Groq, maks 3 putaran, 5 tool read-only).
- `explain.py`: Explainable AI — permutation importance (global) + ablation per pasien (lokal).
- `kb.py` + `data/knowledge_base.json`: Knowledge Base lokal 17 entri, retrieval TF-IDF + cosine similarity.
- `tests/test_system.py`: pengujian keseluruhan sistem (23 pemeriksaan).
- `models/train_ensemble.py`: training ensemble + perhitungan akurasi OOB tiap base classifier.
- `artifacts/ensemble_model.joblib`: model terlatih.
- `artifacts/metrics.json`: metrik evaluasi OOB dan holdout.
- `data/lung_cancer.csv`: dataset sumber.
- `Dockerfile`, `.dockerignore`, `heroku.yml`: deploy container ke Heroku.
- `Procfile`: perintah web untuk deploy biasa (non-container).

## Arsitektur
```
Browser ──► uvicorn (satu port) ──► FastAPI  /api/*   (+ /docs Swagger)
                                └─► Gradio   /
                                     └─► artifacts/ensemble_model.joblib
                                     └─► SQLite lokal / Heroku Postgres (DATABASE_URL)
```

| Method | Path | Fungsi |
|---|---|---|
| GET | `/` | UI Gradio (4 tab: Dashboard, Prediksi, Evaluasi, Riwayat) |
| GET | `/docs` | Dokumentasi OpenAPI otomatis |
| GET | `/api/health` | Status aplikasi & koneksi database |
| GET | `/api/features` | Skema 15 fitur (nama, label, nilai yang diizinkan) |
| GET | `/api/metrics` | Akurasi OOB tiap base classifier, holdout, ROC-AUC, confusion matrix |
| POST | `/api/predict` | Prediksi + simpan rekam pasien + link PDF |
| GET | `/api/patients?limit=&offset=` | Riwayat prediksi (paginasi) |
| GET | `/api/dashboard` | Statistik agregat |
| GET | `/api/reports/{id}.pdf` | Unduh laporan PDF (dibuat ulang dari DB bila file hilang) |
| GET | `/api/xai/global` | Permutation importance tiap base classifier pada data holdout |
| GET | `/api/xai/local/{id}` | Kontribusi fitur untuk satu rekam (dihitung dari DB + model nyata) |
| GET | `/api/agent/status` | Apakah AI agent (Groq) aktif + daftar tool + statistik KB |
| POST | `/api/explain/{id}` | AI agent menjelaskan satu rekam prediksi (butuh `GROQ_API_KEY`); respons memuat `tools_used` + `steps` |
| GET | `/api/knowledge?q=&top_k=` | Pencarian Knowledge Base lokal (selalu menyertakan sitasi `[KB-xx]`) |
| GET | `/api/knowledge/topics` | Daftar seluruh entri Knowledge Base |

Contoh panggilan API:
```bash
curl -X POST http://localhost:7860/api/predict \
  -H "Content-Type: application/json" \
  -d '{"patient_code":"P-0001","age":62,"gender":"M",
       "features":{"SMOKING":2,"YELLOW_FINGERS":2,"ANXIETY":2,"PEER_PRESSURE":1,
       "CHRONIC DISEASE":1,"FATIGUE":2,"ALLERGY":1,"WHEEZING":2,"ALCOHOL CONSUMING":2,
       "COUGHING":2,"SHORTNESS OF BREATH":2,"SWALLOWING DIFFICULTY":2,"CHEST PAIN":2}}'
```
Respons memuat `prediction`, `probabilities`, dan `base_classifiers[]` berisi `oob_accuracy` +
`oob_sample_count` tiap model — inilah rata-rata akurasi individu base classifier yang diminta tugas.

## Jalankan lokal (Python 3.10/3.11)
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload --port 7860   # UI + API sekaligus
# atau hanya UI Gradio: python app.py
```
Buka `http://127.0.0.1:7860` (UI) dan `http://127.0.0.1:7860/docs` (Swagger).

## Explainable AI (XAI)

Dua tingkat penjelasan, keduanya **model-agnostic** sehingga sah untuk keempat pipeline
(random forest, extra trees, gradient boosting, logistic regression):

1. **Global — permutation importance.** Setiap fitur diacak pada 62 baris holdout, lalu diukur
   penurunan ROC-AUC **per base classifier** (20 ulangan, `sklearn.inspection.permutation_importance`).
   Hasil di-cache ke `artifacts/permutation_importance_by_model.json`. Bukti: ALLERGY, ALCOHOL
   CONSUMING, dan YELLOW_FINGERS adalah fitur paling berpengaruh; SMOKING justru ~0 karena
   tumpang tindih informasi antar fitur.
2. **Lokal — ablation per pasien.** Satu fitur diganti nilai acuan dari **data train** (mode untuk
   biner/GENDER, median untuk AGE), lalu diukur `Δ probabilitas kelas hasil prediksi`. Delta positif =
   fitur mendorong keluaran ke kelas prediksi; negatif = menahan.

Tersedia di UI (tab **Explainable AI**, lengkap dengan grafik batang), di setiap prediksi
(tabel kontribusi), di laporan PDF, dan lewat REST (`/api/xai/global`, `/api/xai/local/{id}`,
serta field `contributions` pada `POST /api/predict`).

> **SHAP tidak dipakai** karena menambah ~100 MB dependency (numba/llvmlite) pada image Heroku tanpa
> menambah kesahihan untuk model ini; permutation importance dan ablation adalah metode model-agnostic
> yang setara untuk tujuan menjelaskan kontribusi terhadap **keluaran model**. Jika kelompok ingin
> menambahkannya: `pip install shap` lalu `shap.Explainer(model.predict_proba, X_train)`.
> Semua angka XAI menjelaskan **kontribusi terhadap keluaran model, bukan penyebab penyakit**.

Uji cepat tanpa server:
```bash
python explain.py
```

## Knowledge Base & Tools (agentic)

**Knowledge Base** — `data/knowledge_base.json` berisi 17 entri Bahasa Indonesia (dataset, arti tiap
fitur, metodologi ensemble, OOB vs holdout, keterbatasan/imbalance, etika & disclaimer, privasi,
alur sistem, batas agent). Retrieval memakai TF-IDF (1–2 gram) + cosine similarity dari scikit-learn,
jadi **tanpa API berbayar, tanpa embedding, dan deterministik**. Setiap hasil selalu membawa sitasi
`[KB-xx]` sehingga jawaban agent dapat ditelusuri.

Uji cepat tanpa server:
```bash
python kb.py "akurasi oob"
python kb.py "privasi data pasien"
```

**Tools yang tersedia untuk agent** (`agent_core.py`, semuanya read-only):

| Tool | Fungsi |
|---|---|
| `get_model_evaluation` | metrik OOB tiap base classifier, holdout, ROC-AUC, confusion matrix |
| `get_feature_dictionary` | kamus 15 nama fitur + label Indonesia |
| `search_knowledge_base(query)` | pencarian KB, mengembalikan kutipan + sitasi `[KB-xx]` |
| `get_patient_record(patient_id)` | **membaca database**: kode, usia, gender, prediksi, probabilitas, seluruh fitur |
| `get_feature_contributions(patient_id, top_k)` | **menjalankan model**: kontribusi fitur rekam tersebut (ablation) |

Dua tool terakhir adalah fungsi Python nyata (`app.patient_record`, `app.patient_contributions`)
yang membaca database dan menjalankan keempat model — agent tidak boleh mengarang angka. Tools ini
hanya didaftarkan bila ada `patient_id`, dan bila tidak ada konteks tool mengembalikan `error`
alih-alih data palsu (lihat pengujian 9c).

Loop tool-calling dibatasi `MAX_STEPS = 3` putaran. Setiap jawaban agent diakhiri jejak
`🔧 Tool agent yang dipanggil: ...`, dan `POST /api/explain/{id}` juga mengembalikan `tools_used`
+ `steps` sehingga bukti pemakaian tool bisa diverifikasi saat demo.

Menambah entri KB cukup mengedit `data/knowledge_base.json` (field `id`, `title`, `tags`, `text`);
index TF-IDF dibangun ulang otomatis saat aplikasi start.

## Pengujian keseluruhan sistem
```bash
python tests/test_system.py                # 31 pemeriksaan, tanpa memanggil Groq
python tests/test_system.py --with-groq    # ikut 1 panggilan Groq sungguhan (pakai kuota)
```
Mencakup 9 kelompok: (1) artefak & dataset, (2) model & validasi input, (3) database, (4) PDF,
(5) seluruh endpoint REST termasuk 404/422, (6) Knowledge Base, (7) agent & status key,
(8) **Explainable AI** (permutation importance, ablation, field `contributions`, isi PDF),
(9) **agent terhubung ke database/model nyata** (tool membaca DB, bukan tebakan LLM).
Database/PDF pengujian diarahkan ke folder sementara agar data asli tidak tersentuh.

## Aktifkan AI Agent Groq
Salin `.env.example` menjadi `.env` lalu isi nilainya (`.env` sudah masuk `.gitignore`, jangan di-commit):
```bash
GROQ_API_KEY=<isi_api_key_groq_anda>
GROQ_MODEL=llama-3.3-70b-versatile
```
`app.py` memuat `.env` otomatis lewat `python-dotenv`. Jika API key tidak ada, prediksi utama tetap
berfungsi (agent hanya membalas "belum aktif"). Di Heroku/Docker, isi lewat `heroku config:set`
atau `-e` saat `docker run`; berkas `.env` tidak ikut dibangun ke image.

## Build & jalankan dengan Docker
```bash
docker build -t lung-cancer-ensemble .
docker run --rm -p 7860:7860 -e PORT=7860 lung-cancer-ensemble
# dengan Postgres eksternal + Groq:
docker run --rm -p 7860:7860 -e PORT=7860 \
  -e DATABASE_URL="postgresql://user:pass@host:5432/db" \
  -e GROQ_API_KEY="$GROQ_API_KEY" \
  lung-cancer-ensemble
```
Image memakai `python:3.10-slim`, user non-root (`appuser`), dan `HEALTHCHECK` ke `/api/health`.
Perintah runtime: `uvicorn api:app --host 0.0.0.0 --port $PORT` (lihat `heroku.yml`).

## Deploy ke Heroku (container stack)
Heroku meng-inject `$PORT`; aplikasi otomatis memakainya. Ada dua jalur:

**A. Build di Heroku dari Git (memakai `heroku.yml`)**
```bash
heroku login
heroku create nama-aplikasi-unik
heroku stack:set container -a nama-aplikasi-unik
heroku addons:create heroku-postgresql:essential-0 -a nama-aplikasi-unik
heroku config:set GROQ_API_KEY=... GROQ_MODEL=llama-3.3-70b-versatile -a nama-aplikasi-unik
heroku git:remote -a nama-aplikasi-unik
git push heroku main
heroku open
heroku logs --tail
```

**B. Build lokal lalu push image (Docker CLI + Heroku CLI)**
```bash
heroku container:login
heroku container:push web -a nama-aplikasi-unik
heroku container:release web -a nama-aplikasi-unik
```

Setelah addon Postgres terpasang, Heroku mengisi `DATABASE_URL`. Aplikasi otomatis memilih PostgreSQL jika `DATABASE_URL` tersedia; jika tidak, ia memakai SQLite lokal.
4. Buka:
```bash
heroku open
heroku logs --tail
```

**Catatan biaya dan persistensi:** cek harga/kuota Heroku dan addon yang berlaku pada akun sebelum membuat resource. Filesystem dyno Heroku tidak persisten, sehingga SQLite tanpa volume eksternal tidak cocok untuk rekam pasien produksi. Gunakan Postgres. Tambahkan autentikasi dan kontrol akses sebelum demo publik.

## Evaluasi yang tersedia pada artefak
| Base classifier | Akurasi OOB |
|---|---:|
| Random Forest | 93.33% |
| Extra Trees | 85.26% |
| Gradient Boosting | 96.47% |
| Logistic Regression | 92.05% |
| **Rata-rata** | **91.78%** |

Holdout accuracy tercatat 90.32% (62 baris). Distribusi target dataset tidak seimbang: YES=270 dan NO=39. Karena itu accuracy saja tidak cukup; evaluasi lanjutan sebaiknya melaporkan sensitivity/recall per kelas, specificity, precision, F1, ROC-AUC/PR-AUC, confidence intervals, serta validasi eksternal. Nilai metrik ini disalin dari artefak proyek yang diberikan, bukan dihitung ulang.

## Batasan dan catatan implementasi
- Input mempertahankan kolom dataset: `GENDER`, `AGE`, dan 13 fitur biner berkode 1/2.
- Prediksi ensemble adalah rata-rata `predict_proba` empat base classifier.
- Akurasi OOB diambil dari `metrics.json` hasil training. Untuk audit penuh, simpan juga indeks bootstrap/OOB tiap model dan skrip training yang menghasilkan artefak tersebut.
- PDF bersifat sementara di filesystem instance. Unduh segera; untuk arsip jangka panjang gunakan object storage.
- Riwayat pasien menyimpan kode anonim, fitur, probabilitas, dan label prediksi. Terapkan minimisasi data, persetujuan, enkripsi, retensi, dan pembatasan akses sesuai kebijakan institusi serta aturan perlindungan data.
