"""Cek daftar model Groq yang tersedia untuk key di .env (tanpa mencetak key)."""
import json
import urllib.error
import urllib.request

from dotenv import dotenv_values

env = dotenv_values(".env")
key = (env.get("GROQ_API_KEY") or "").strip()
print("key terbaca:", "ya" if key else "TIDAK", "| panjang:", len(key))
print("model di .env:", env.get("GROQ_MODEL"))

req = urllib.request.Request(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": "Bearer " + key},
)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    ids = sorted(m["id"] for m in data.get("data", []))
    print("jumlah model:", len(ids))
    for i in ids:
        print("  -", i)
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print("body:", e.read().decode("utf-8", "replace")[:500])
except Exception as e:  # noqa: BLE001
    print("gagal:", type(e).__name__, str(e)[:200])
