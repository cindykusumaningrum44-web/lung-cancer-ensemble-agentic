"""Agentic AI: loop tool-calling ke Groq dengan 3 tool lokal (read-only).

Alur: LLM memutuskan tool mana yang dipanggil -> tool dijalankan di server ->
hasil dikirim balik sebagai pesan `role: tool` -> LLM menyusun jawaban akhir.
Putaran dibatasi MAX_STEPS supaya agent tidak bisa berputar tanpa henti.

Agent TIDAK boleh menegakkan diagnosis, meresepkan obat, atau menentukan terapi.
"""
from __future__ import annotations

import html
import json
import os
from typing import Any, Callable

import requests

import kb

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_STEPS = 3
TIMEOUT_SECONDS = 40

SYSTEM_PROMPT = (
    "Anda adalah AI agent edukasi untuk membantu membaca hasil model machine learning "
    "prediksi LUNG_CANCER. Anda bukan dokter. Jangan mendiagnosis, jangan menentukan "
    "terapi atau obat, jangan menyatakan kondisi pasien pasti sakit atau pasti sehat. "
    "Gunakan tool yang tersedia bila perlu data metrik, arti fitur, atau rujukan konsep. "
    "Sebutkan selalu keterbatasan dataset: jumlah kecil, kelas tidak seimbang, dan "
    "akurasi OOB bukan akurasi klinis. Jika pasien tampak punya keluhan nyata, sarankan "
    "konsultasi ke tenaga medis. Jawab ringkas dalam Bahasa Indonesia, maksimal 200 kata."
)

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_model_evaluation",
            "description": "Ambil metrik evaluasi model: akurasi OOB tiap base classifier, "
                           "rata-rata OOB, akurasi holdout, ROC-AUC, confusion matrix.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_feature_dictionary",
            "description": "Ambil kamus 15 nama fitur dataset beserta label Bahasa Indonesianya.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Cari penjelasan konsep medis/statistik di knowledge base lokal "
                           "(dataset, arti fitur, OOB, keterbatasan, etika, privasi). "
                           "Selalu mengembalikan sitasi berformat [KB-xx].",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Kata kunci pencarian, misal 'akurasi oob' atau 'arti wheezing'.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


def api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def model_name() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_MODEL)


def is_enabled() -> bool:
    return bool(api_key())


def status() -> dict[str, Any]:
    return {
        "enabled": is_enabled(),
        "model": model_name(),
        "provider": "Groq (OpenAI-compatible chat completions)",
        "tools": [spec["function"]["name"] for spec in TOOL_SPECS],
        "max_steps": MAX_STEPS,
        "knowledge_base": kb.stats(),
        "note": (
            "Agent aktif: loop tool-calling dibatasi "
            f"{MAX_STEPS} putaran."
            if is_enabled()
            else "GROQ_API_KEY belum diset; prediksi tetap berjalan tanpa penjelasan AI."
        ),
    }


def _execute_tool(name: str, raw_args: str, context: dict[str, Any]) -> Any:
    """Jalankan satu tool. Semua tool bersifat read-only."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        args = {}
    if not isinstance(args, dict):
        args = {}

    if name == "get_model_evaluation":
        return context["metrics"]
    if name == "get_feature_dictionary":
        return context["feature_labels"]
    if name == "search_knowledge_base":
        return kb.search(str(args.get("query", "")), top_k=3)
    return {"error": f"Tool tidak dikenal: {name}"}


def _footer(tools_used: list[str], steps: int) -> str:
    if not tools_used:
        return "\n\n---\n🔧 **Agent:** menjawab tanpa memanggil tool."
    counts: dict[str, int] = {}
    for name in tools_used:
        counts[name] = counts.get(name, 0) + 1
    detail = ", ".join(f"`{n}` ×{c}" if c > 1 else f"`{n}`" for n, c in counts.items())
    return (
        f"\n\n---\n🔧 **Tool agent yang dipanggil:** {detail} "
        f"({len(tools_used)} panggilan, {steps} putaran)."
    )


def run(
    result_markdown: str,
    model_table: Any,
    prob_table: Any,
    *,
    metrics: dict[str, Any],
    feature_labels: dict[str, str],
) -> dict[str, Any]:
    """Jalankan agent dan kembalikan teks + jejak tool yang dipakai."""
    if not is_enabled():
        return {
            "enabled": False,
            "text": "**Agent AI belum aktif:** tambahkan `GROQ_API_KEY` pada Environment "
                    "Variables. Prediksi model tetap dapat digunakan.",
            "tools_used": [],
            "steps": 0,
            "model": model_name(),
            "error": None,
        }

    try:
        model_records = model_table.to_dict(orient="records")
        prob_records = prob_table.to_dict(orient="records")
    except AttributeError:
        model_records, prob_records = model_table, prob_table

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Jelaskan ringkasan prediksi ini secara ringkas dan hati-hati. "
                "Gunakan tool bila perlu merujuk metrik, arti fitur, atau konsep.\n\n"
                f"Ringkasan:\n{result_markdown}\n\n"
                f"Tabel base classifier: {json.dumps(model_records, ensure_ascii=False)}\n\n"
                f"Probabilitas ensemble: {json.dumps(prob_records, ensure_ascii=False)}"
            ),
        },
    ]

    context = {"metrics": metrics, "feature_labels": feature_labels}
    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    tools_used: list[str] = []

    try:
        for step in range(1, MAX_STEPS + 1):
            response = requests.post(
                ENDPOINT,
                headers=headers,
                json={
                    "model": model_name(),
                    "messages": messages,
                    "tools": TOOL_SPECS,
                    "tool_choice": "auto",
                    "temperature": 0.2,
                    "max_tokens": 700,
                },
                timeout=TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]

            if not message.get("tool_calls"):
                text = message.get("content") or "Agent tidak menghasilkan penjelasan."
                return {
                    "enabled": True,
                    "text": text + _footer(tools_used, step),
                    "tools_used": tools_used,
                    "steps": step,
                    "model": model_name(),
                    "error": None,
                }

            messages.append(message)
            for call in message["tool_calls"]:
                name = call["function"]["name"]
                tools_used.append(name)
                payload = _execute_tool(name, call["function"].get("arguments", ""), context)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                })

        return {
            "enabled": True,
            "text": _footer(tools_used, MAX_STEPS)
            + "\n\nAgent mencapai batas langkah. Silakan jalankan kembali.",
            "tools_used": tools_used,
            "steps": MAX_STEPS,
            "model": model_name(),
            "error": "max_steps",
        }

    except requests.HTTPError as exc:
        detail = ""
        if exc.response is not None:
            detail = f" (HTTP {exc.response.status_code}"
            try:
                detail += f": {exc.response.json().get('error', {}).get('message', '')[:120]}"
            except (ValueError, AttributeError):
                pass
            detail += ")"
        return {
            "enabled": True,
            "text": f"**Agent Groq gagal dihubungi:** {html.escape(str(exc))}{html.escape(detail)}",
            "tools_used": tools_used,
            "steps": 0,
            "model": model_name(),
            "error": "http_error",
        }
    except requests.RequestException as exc:
        return {
            "enabled": True,
            "text": f"**Agent Groq gagal dihubungi:** {html.escape(str(exc))}",
            "tools_used": tools_used,
            "steps": 0,
            "model": model_name(),
            "error": "network_error",
        }
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "enabled": True,
            "text": f"**Respons agent tidak dapat diproses:** {html.escape(str(exc))}",
            "tools_used": tools_used,
            "steps": 0,
            "model": model_name(),
            "error": "bad_response",
        }
