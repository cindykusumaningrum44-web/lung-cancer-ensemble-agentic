"""Entry point untuk Hugging Face Spaces (SDK Gradio, tanpa Docker).

HF Gradio SDK menjalankan `app_file` yang ditunjuk di README lalu mem-proxy
port 7860 (env GRADIO_SERVER_PORT) ke URL publik. File ini menjalankan ASGI app
yang sama dengan produksi: FastAPI (/api/*, /docs) + UI Gradio yang di-mount
di "/".

PENTING: port diambil dari GRADIO_SERVER_PORT (bukan PORT). Di HF Spaces,
env PORT bisa berisi port lain (mis. 7861) yang sudah dipakai proses internal
sehingga uvicorn gagal bind ("address already in use").
"""
from __future__ import annotations

import os

import uvicorn

from api import app

if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("HF_APP_PORT") or "7860")
    print(f"[hf_api] listening on 0.0.0.0:{port}", flush=True)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
