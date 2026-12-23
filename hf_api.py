"""Entry point untuk Hugging Face Spaces (SDK Gradio, tanpa Docker).

HF Gradio SDK menjalankan `app_file` yang ditunjuk di README, lalu meneruskan
port 7860 ke URL publik. File ini menjalankan ASGI app yang sama dengan
produksi: FastAPI (/api/*, /docs) + UI Gradio yang di-mount di "/".

Jalankan lokal bila perlu:  python hf_api.py
"""
from __future__ import annotations

import os

import uvicorn

from api import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
