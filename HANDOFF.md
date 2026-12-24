# HANDOFF — Lung Cancer Ensemble (Agentic AI + Gradio)

Terakhir diperbarui: 2026-12-24 (sesi deploy HF Spaces selesai)
Proyek lokal: `C:\Users\CINDY\Downloads\lung_cancer_agentic_gradio_heroku (1)`

> JANGAN menaruh kunci/rahasia di file ini. Kunci ada di: `.env` (lokal),
> HF Space → Settings → Variables and secrets, dan Git Credential Manager.

---

## 1. Status sekarang

| Item | Status |
|---|---|
| Repo GitHub | https://github.com/cindykusumaningrum44-web/lung-cancer-ensemble-agentic |
| Branch | `main`, `feat/fastapi-docker`, `hf-space` |
| Commit terakhir `main` | 68a7d3d (chore: samakan app.py dengan hf-space) |
| Commit terakhir `hf-space` | d1a42ef (+ fix @spaces.GPU) |
| HF Space | https://cindyy287-lung-cancer-ensemble.hf.space (SDK gradio, RUNNING) |
| Secrets HF | `GROQ_API_KEY` ✔ · `GROQ_MODEL`=openai/gpt-oss-20b ✔ · `DATABASE_URL` ❌ (pakai SQLite ephemeral) |
| Uji lokal | `python tests/test_system.py` → **31/31 PASS** |
| Python lokal | `.venv` Python 3.10.0, semua dependency requirements.txt terpasang |

## 2. Arsitektur file

| File | Fungsi |
|---|---|
| `app.py` | UI Gradio (6 tab), inference ensemble, SQLite/Postgres, PDF, XAI di UI/PDF |
| `api.py` | REST API FastAPI + `gr.mount_gradio_app` di "/" → lokal: `uvicorn api:app` |
| `agent_core.py` | Agent Groq tool-calling, MAX_STEPS=3, 5 tool read-only |
| `kb.py` + `data/knowledge_base.json` | Knowledge Base 17 entri, TF-IDF + cosine, sitasi `[KB-xx]` |
| `explain.py` | XAI: permutation importance per model (holdout) + ablation lokal per pasien |
| `models/train_ensemble.py` | Training 4 base classifier + OOB accuracy (bootstrap manual) |
| `tests/test_system.py` | 31 pemeriksaan; `--with-groq` untuk 1 panggilan Groq nyata |
| `render.yaml`, `Dockerfile`, `heroku.yml` | Jalur deploy lain (Render/Heroku) — **tidak dipakai saat ini** |
| `hf_api.py` | **DIHAPUS** — runtime HF Gradio menolak app yang menjalankan uvicorn sendiri |

Catatan: `README.md` di branch `hf-space` punya front-matter:
`sdk: gradio`, `sdk_version: 5.49.1`, `app_file: app.py`.

## 3. 6 poin tugas → implementasi

1. Prediksi pasien baru: `run_ensemble()` rata-rata `predict_proba` 4 model.
2. Input 15 fitur dataset (`GENDER` M/F, `AGE` 1–120, 13 fitur biner 1/2) + validasi.
3. Output + akurasi OOB tiap base classifier (dari baris train yang tidak masuk bootstrap):
   RF 93,33 · ET 85,26 · GB 96,47 · LR 92,05 → rata-rata **91,78%**; holdout 90,32%.
4. Simpan tiap pasien: tabel `patients` (9 kolom) — SQLite lokal / Postgres via `DATABASE_URL`.
5. PDF: reportlab, memuat probabilitas, OOB per model, XAI, fitur, disclaimer.
6. Fitur tambahan: Dashboard, Riwayat, Explainable AI (tab + PDF + REST), Knowledge Base, Agent Groq.

## 4. Keputusan penting

- **FastAPI** (bukan Flask): validasi Pydantic, `/docs` otomatis, bisa mount Gradio → 1 port,
  cocok untuk PAAS yang hanya memberi 1 port.
- **XAI**: permutation importance (sklearn, 20 ulangan, per base classifier, di-cache ke
  `artifacts/permutation_importance_by_model.json`) + **ablation lokal** per pasien
  (ganti fitur ke nilai acuan data train, ukur Δ probabilitas kelas prediksi).
  SHAP tidak dipakai: +100 MB dependency di image tanpa menambah kesahihan.
- **Agent wajib baca data nyata**: tool `get_patient_record` & `get_feature_contributions`
  adalah fungsi Python yang membaca DB dan menjalankan model (bukan tebakan LLM).
  Tanpa konteks, tool mengembalikan `{"error": ...}`.
- **KB retrieval TF-IDF** (tanpa embedding/API berbayar) → deterministik & bersitasi.
- **Hosting**: Heroku (berbayar) → Render (minta kartu) → **HF Spaces** (akhirnya dipakai),
  karena SDK Docker tidak tersedia di akun, jadi dipakai SDK Gradio.

## 5. Jebakan yang sudah dilalui (jangan diulang)

| Masalah | Penyelesaian |
|---|---|
| `app.py` tidak bisa diimpor (IndentationError, `evaluation_table` kosong) | isi fungsinya, hapus dead code |
| Hanya 1 tab tampil | `gr.Tab` harus di dalam `with gr.Tabs():` |
| `history` (fungsi) dioper ke Dataframe | panggil `history()` |
| `.env.example` berisi Groq key → GitHub push protection menolak push | tulis ulang history via `git filter-branch --index-filter`, SHA baru, key kini hanya di refs/freepi checkpoint lokal |
| Disk C: penuh 0,9 GB (Docker vhdx 22,8 GB) | hapus 6 installer duplikat (7,3 GB), purge Docker; sekarang ~24 GB free |
| HF: uvicorn standalone → RUNTIME_ERROR | pakai `app.py` + `demo.launch()` (konsekuensi: REST `/api/*` tidak aktif di HF) |
| HF: `PORT=7861` sudah terpakai (Errno 98) | port dari `GRADIO_SERVER_PORT` → fallback PORT → 7860 |
| HF: `"No @spaces.GPU function detected"` | Space dibuat di hardware ZeroGPU → tambah dekorator `@spaces.GPU` no-op di `app.py` |
| `explain` (fungsi endpoint) menutupi modul `explain.py` | rename endpoint → `explain_patient` |
| `numpy.int64` gagal diserialisasi Pydantic | helper `_plain()` di `explain.py` |
| PostgreSQL `LASTVAL()` tidak aman di pooler Neon | pakai `INSERT ... RETURNING id` |
| `node_modules` (1371 file) ikut terunggah ke Space | dihapus, ignore pattern ditambah |

## 6. Yang belum selesai / next step

1. **`DATABASE_URL` belum diisi di HF Space** → sekarang SQLite ephemeral, riwayat hilang tiap rebuild.
   Isi di Space → Settings → Variables and secrets (secret) dengan connection string Neon.
2. **Rotate password Neon** — connection string pernah dikirim ke chat.
3. (Opsional) Rotate Groq key: masih tersimpan di snapshot `refs/freepi/checkpoints/...` lokal
   (tidak ter-push ke GitHub).
4. **REST API (`/api/*`, `/docs`) tidak aktif di HF** karena SDK Gradio. Kalau perlu:
   jalankan lokal `uvicorn api:app --port 7860`, atau deploy ke Render/Koyeb via Dockerfile.
5. Uji end-to-end dengan Neon: prediksi 1 pasien → Settings → Factory reboot → riwayat harus tetap ada.

## 7. Perintah penting

```powershell
cd "C:\Users\CINDY\Downloads\lung_cancer_agentic_gradio_heroku (1)"
.venv\Scripts\Activate.ps1

.venv\Scripts\python.exe tests\test_system.py              # 31 pemeriksaan, offline
.venv\Scripts\python.exe tests\test_system.py --with-groq  # ikut 1 panggilan Groq
.venv\Scripts\python.exe explain.py                        # tabel XAI global + contoh lokal
.venv\Scripts\python.exe explain.py --patient 1            # XAI rekam tersimpan
python -m uvicorn api:app --host 127.0.0.1 --port 7860     # UI + REST + /docs

git log --oneline -5
hf auth whoami                                             # cek login HF
```

Ulangi upload ke HF Space (setelah edit branch `hf-space`):
```python
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=".", repo_id="cindyy287/lung-cancer-ensemble",
                      repo_type="space",
                      ignore_patterns=[".venv/**", ".git/**", "**/__pycache__/**", ".env",
                                       ".env.*", "*.db", ".freepi/**", "*.log",
                                       "node_modules/**", "neon.ts", "package*.json"],
                      commit_message="update")
```

## 8. Metrik model (dari artifacts/metrics.json)

```
dataset 309 baris · 15 fitur · YES 270 / NO 39
OOB: RF 93.33 · ET 85.26 · GB 96.47 · LR 92.05 · rata-rata 91.78
holdout (62 baris): akurasi 90.32% · ROC-AUC 0.9514
confusion matrix: [[5, 3], [3, 51]]
```

## 9. Pembaruan penting (setelah deploy HF)

- **Model Groq diganti**: `llama-3.3-70b-versatile` dipensiunkan (HTTP 404) →
  `openai/gpt-oss-20b` (120b terlalu boros untuk free tier 8.000 token/menit).
  Di-set di HF space variable `GROQ_MODEL` dan di `.env`.
- **Agent loop**: `MAX_STEPS=5`; putaran terakhir memakai **prompt bersih** tanpa
  riwayat `tool_calls` (Groq menolak `tool_choice="none"` bila riwayat masih memuat
  tool_calls → "Tool choice is none, but model called a tool").
- **HTTP 429** dibalas pesan ramah ("kuota penuh, tunggu ~1 menit").
- **File Heroku dihapus**: `heroku.yml`, `Procfile`, `runtime.txt`, `.python-version`.
  `Dockerfile` + `render.yaml` dipertahankan sebagai jalur alternatif.
- Deploy aktif: Hugging Face Spaces (SDK Gradio) → https://cindyy287-lung-cancer-ensemble.hf.space
- Verifikasi terakhir: `/predict_patient` → YES (id 1); `/agent_explain` → 1.113 karakter
  jawaban yang mengutip OOB 91,78% + kontribusi ablation dari database.

## 10. Database Neon (SELESAI)

- Secret HF bernama **`URL_DATABASE`** (nama kebalik saat dibuat manual). `app.py` kini menerima
  keduanya: `DATABASE_URL` (baku) atau `URL_DATABASE` (alias).
- Verifikasi 2026-12-24:
  - `/dashboard_overview` → `- Database: **PostgreSQL**`
  - `/predict_patient("NEON-TEST-1", 64, "M", ...)` → YES, id 1
  - **Settings → Factory reboot** → `/history` tetap berisi 1 baris (persisten, bukan ephemeral)
- Tabel `patients` dibuat otomatis saat aplikasi start (`CREATE TABLE IF NOT EXISTS`).
