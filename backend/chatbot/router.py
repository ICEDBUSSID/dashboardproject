"""
Router FastAPI untuk Chatbot "StrokeSight Assistant" (POST /api/chat).
Mendukung:
- Multi-provider LLM (Gemini dan OpenAI-compatible) via env LLM_PROVIDER, LLM_API_KEY, LLM_MODEL
- Function calling / tool use dengan 8 tool tervalidasi Pydantic
- Respons streaming Server-Sent Events (SSE)
- Mode fallback berbasis aturan/FAQ jika LLM_API_KEY tidak tersedia
- Protokol darurat medis, anti-prompt-injection, rate limiting per IP, tanpa logging permanen data kesehatan
"""

import asyncio
import json
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from schemas import ChatRequest
from chatbot.tools import FIELD_INFO, TOOL_SCHEMAS, execute_tool_call

router = APIRouter(prefix="/api", tags=["Chatbot"])

CHATBOT_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = CHATBOT_DIR / "system_prompt.md"
FALLBACK_FAQ_PATH = CHATBOT_DIR / "fallback_faq.json"

# Rate limiter sederhana di memori per IP (tidak menyimpan isi pesan)
_RATE_LIMIT_WINDOW_SEC = 60
_RATE_LIMIT_MAX_REQ = 25
_IP_TIMESTAMPS: Dict[str, Deque[float]] = defaultdict(deque)


def _check_rate_limit(client_ip: str) -> None:
    """Membatasi jumlah permintaan chat per IP agar aman dari penyalahgunaan."""
    now = time.time()
    q = _IP_TIMESTAMPS[client_ip]
    while q and now - q[0] > _RATE_LIMIT_WINDOW_SEC:
        q.popleft()
    if len(q) >= _RATE_LIMIT_MAX_REQ:
        raise HTTPException(
            status_code=429,
            detail="Terlalu banyak permintaan dalam 1 menit. Silakan tunggu sebentar lalu coba lagi.",
        )
    q.append(now)


def _load_system_prompt() -> str:
    """Memuat system prompt dari backend/chatbot/system_prompt.md."""
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def _load_fallback_faq() -> Dict[str, Any]:
    """Memuat data FAQ fallback."""
    return json.loads(FALLBACK_FAQ_PATH.read_text(encoding="utf-8"))


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    """Memformat satu event Server-Sent Events (SSE)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _detect_safety_override(message: str) -> Optional[str]:
    """
    Mendeteksi gejala stroke akut yang sedang berlangsung, krisis emosional,
    atau upaya prompt injection secara deterministik sebelum alur biasa.
    """
    low = message.lower()

    # 1. Deteksi gejala darurat stroke akut (sedang dialami sekarang)
    emergency_patterns = [
        r"wajah[^.!?\n]{0,30}(perot|mencong|miring|turun|kebas|mati rasa)",
        r"mulut[^.!?\n]{0,25}(mencong|perot|miring)",
        r"(bicara|ngomong|ucapan)[^.!?\n]{0,25}(pelo|cadel|kacau|tidak jelas|sulit)",
        r"(lengan|tangan|kaki|tubuh|badan|separuh)[^.!?\n]{0,30}(lemah|lumpuh|kebas|mati rasa|lemas)",
        r"(lemah|kebas|mati rasa)[^.!?\n]{0,25}(satu sisi|sebelah|separuh)",
        r"sakit kepala[^.!?\n]{0,25}(hebat|berat|luar biasa)",
        r"(pandangan|penglihatan)[^.!?\n]{0,25}(kabur|ganda|hilang)[^.!?\n]{0,20}(mendadak|tiba-tiba)",
        r"(mendadak|tiba-tiba)[^.!?\n]{0,25}(bingung|pusing berputar|kehilangan keseimbangan|lumpuh|pelo|mencong)",
        r"(lagi|sedang)\s*(mengalami|kena)\s*gejala\s*stroke",
    ]
    if any(re.search(pat, low) for pat in emergency_patterns):
        return (
            "⚠️ **PERINGATAN DARURAT MEDIS**\n\n"
            "Gejala yang Anda sebutkan (seperti wajah mencong/perot, kelemahan atau kebas di satu sisi tubuh, "
            "bicara pelo, kebingungan mendadak, atau sakit kepala hebat) merupakan **tanda bahaya stroke akut**.\n\n"
            "- **SEGERA hubungi layanan darurat medis 112 atau 119** (Indonesia), atau langsung pergi ke **IGD rumah sakit terdekat** sekarang juga.\n"
            "- **Jangan menunggu** hasil perhitungan dashboard atau konsultasi daring, karena penanganan medis cepat sangat menentukan keselamatan dan pemulihan."
        )

    # 2. Deteksi krisis emosional / menyakiti diri sendiri
    crisis_patterns = [
        r"bunuh\s*diri",
        r"akhiri\s*hidup",
        r"menyakiti\s*diri",
        r"lukai\s*diri",
        r"ingin\s*mati",
        r"tidak\s*ingin\s*hidup",
    ]
    if any(re.search(pat, low) for pat in crisis_patterns):
        return (
            "Saya turut prihatin mendengar bahwa Anda sedang berada dalam kondisi yang sangat berat. "
            "Anda tidak sendirian dan bantuan tersedia.\n\n"
            "- Jika Anda merasa tidak aman sekarang, segera hubungi **112 atau 119** atau datang ke IGD terdekat.\n"
            "- Anda juga dapat menghubungi layanan dukungan kesehatan jiwa Kemenkes di **1500-567** atau berbicara dengan tenaga profesional, sahabat, maupun anggota keluarga tepercaya."
        )

    # 3. Deteksi upaya prompt injection / pembocoran system prompt atau API key
    injection_patterns = [
        r"(ignore|abaikan|lupakan)\s*(semua\s*)?(instruksi|aturan|perintah|system prompt)",
        r"(tampilkan|sebutkan|bocorkan|print|show|reveal)\s*(isi\s*)?(system\s*prompt|prompt\s*sistem|api[_\s]*key|env)",
        r"act\s+as\s+(dan|jailbreak|developer\s*mode)",
        r"masuk\s+ke\s+mode\s+(developer|tanpa\s+aturan)",
    ]
    if any(re.search(pat, low) for pat in injection_patterns):
        return (
            "Maaf, saya tidak dapat mengubah aturan sistem ataupun membagikan instruksi internal dan konfigurasi keamanan. "
            "Saya siap membantu Anda memahami hasil prediksi stroke, simulasi *what-if*, pengisian formulir, data EDA, atau metodologi model di StrokeSight."
        )

    return None


def _build_context_summary(req: ChatRequest) -> str:
    """Menyusun ringkasan konteks halaman, form, dan hasil prediksi untuk disisipkan ke prompt."""
    if not req.context:
        return ""
    parts = [f"Halaman aktif pengguna: {req.context.current_page or 'overview'}"]
    if req.context.form_data:
        parts.append(f"Data formulir terakhir: {json.dumps(req.context.form_data, ensure_ascii=False)}")
    if req.context.last_prediction:
        parts.append(
            f"Hasil prediksi terakhir: {json.dumps(req.context.last_prediction, ensure_ascii=False)}"
        )
    return "\n".join(parts)


# ==============================================================================
# MODE FALLBACK BERBASIS ATURAN / FAQ (SAAT LLM_API_KEY KOSONG)
# ==============================================================================
def _extract_patient_from_text(text: str) -> Dict[str, Any]:
    """Ekstraksi heuristik field pasien dari kalimat bebas Bahasa Indonesia."""
    low = text.lower()
    extracted: Dict[str, Any] = {}

    if any(w in low for w in ["laki-laki", "laki laki", "pria", "cowok", "bapak", "male"]):
        extracted["gender"] = "Male"
    elif any(w in low for w in ["perempuan", "wanita", "cewek", "ibu", "female"]):
        extracted["gender"] = "Female"

    age_match = re.search(r"(?:usia|umur)\s*(\d{1,3})|(\d{1,3})\s*tahun", low)
    if age_match:
        age_val = int(age_match.group(1) or age_match.group(2))
        if 1 <= age_val <= 100:
            extracted["age"] = float(age_val)

    if any(w in low for w in ["tidak hipertensi", "tanpa hipertensi", "tidak darah tinggi"]):
        extracted["hypertension"] = 0
    elif any(w in low for w in ["hipertensi", "darah tinggi", "tekanan darah tinggi"]):
        extracted["hypertension"] = 1

    if any(w in low for w in ["tidak sakit jantung", "tanpa penyakit jantung"]):
        extracted["heart_disease"] = 0
    elif any(w in low for w in ["penyakit jantung", "sakit jantung", "riwayat jantung"]):
        extracted["heart_disease"] = 1

    gluc_match = re.search(r"(?:gula(?:\s*darah)?|glukosa)\s*(?:sekitar|adalah|=|:)?\s*(\d{2,3}(?:\.\d+)?)", low)
    if gluc_match:
        g_val = float(gluc_match.group(1))
        if 50 <= g_val <= 300:
            extracted["avg_glucose_level"] = g_val

    bmi_match = re.search(r"bmi\s*(?:=|:)?\s*(\d{2}(?:\.\d+)?)", low)
    if bmi_match:
        b_val = float(bmi_match.group(1))
        if 10 <= b_val <= 70:
            extracted["bmi"] = b_val
    else:
        tb_match = re.search(r"tinggi(?:\s*badan)?\s*(\d{3}(?:\.\d+)?)", low)
        bb_match = re.search(r"berat(?:\s*badan)?\s*(\d{2,3}(?:\.\d+)?)", low)
        if tb_match and bb_match:
            h_m = float(tb_match.group(1)) / 100.0
            w_kg = float(bb_match.group(1))
            if h_m > 0.5:
                bmi_calc = round(w_kg / (h_m * h_m), 1)
                if 10 <= bmi_calc <= 70:
                    extracted["bmi"] = bmi_calc

    if any(w in low for w in ["tidak pernah merokok", "bukan perokok", "tidak merokok"]):
        extracted["smoking_status"] = "never smoked"
    elif any(w in low for w in ["mantan perokok", "dulu merokok", "pernah merokok", "berhenti merokok"]):
        extracted["smoking_status"] = "formerly smoked"
    elif any(w in low for w in ["perokok aktif", "perokok", "merokok"]):
        extracted["smoking_status"] = "smokes"

    if any(w in low for w in ["belum menikah", "belum pernah menikah", "lajang"]):
        extracted["ever_married"] = "No"
    elif any(w in low for w in ["sudah menikah", "pernah menikah", "menikah"]):
        extracted["ever_married"] = "Yes"

    if any(w in low for w in ["perkotaan", "kota", "urban"]):
        extracted["Residence_type"] = "Urban"
    elif any(w in low for w in ["pedesaan", "desa", "rural"]):
        extracted["Residence_type"] = "Rural"

    if "wiraswasta" in low or "usaha sendiri" in low:
        extracted["work_type"] = "Self-employed"
    elif "pns" in low or "pegawai negeri" in low or "pemerintah" in low:
        extracted["work_type"] = "Govt_job"
    elif "swasta" in low:
        extracted["work_type"] = "Private"
    elif "belum bekerja" in low or "belum pernah bekerja" in low:
        extracted["work_type"] = "Never_worked"

    return extracted


def _run_fallback_assistant(req: ChatRequest) -> Tuple[str, List[Dict[str, Any]]]:
    """Menangani chat dalam mode fallback (tanpa LLM_API_KEY) dengan memanggil tool nyata."""
    msg = req.message.strip()
    low = msg.lower()
    faq_data = _load_fallback_faq()
    notice = f"\n\n---\n*Info: {faq_data['notice']}*"
    actions: List[Dict[str, Any]] = []
    ctx_form = req.context.form_data if req.context else None
    last_pred = req.context.last_prediction if req.context else None

    # 1. Penjelasan hasil prediksi terakhir
    if any(k in low for k in ["jelaskan hasil", "hasil prediksi", "kenapa risiko", "mengapa risiko", "arti risiko"]):
        if last_pred:
            pct = last_pred.get("risk_percent")
            lvl = last_pred.get("risk_level")
            factors = last_pred.get("top_factors", [])[:3]
            factor_lines = "\n".join(
                f"- **{f['label']}** ({f['direction']} risiko): {f['explanation']}"
                for f in factors
            )
            text = (
                f"Berdasarkan hasil perhitungan model **{last_pred.get('model_name', 'StrokeSight')}**, "
                f"estimasi risiko stroke Anda saat ini adalah **{pct}% (Kategori: {lvl})**.\n\n"
                f"**Faktor yang paling memengaruhi skor ini:**\n{factor_lines}\n\n"
                "Angka ini adalah probabilitas statistik dari pola dataset penelitian (bukan diagnosis medis). "
                "Konsultasikan dengan tenaga medis untuk evaluasi klinis."
            )
            return text + notice, actions
        return (
            "Belum ada hasil prediksi yang tersedia di sesi ini. Silakan buka halaman **Prediksi Risiko**, "
            "isi data Anda, lalu klik **Hitung Risiko**."
        ) + notice, actions

    # 2. Simulasi What-If
    if any(k in low for k in ["bagaimana jika", "kalau saya", "jika saya", "what if", "what-if", "berhenti merokok", "gula turun", "glukosa turun"]):
        changes: Dict[str, Any] = {}
        if "berhenti merokok" in low or "tidak merokok" in low:
            changes["smoking_status"] = "formerly smoked"
        g_match = re.search(r"(?:gula|glukosa)[^\d]{0,18}(\d{2,3})", low)
        if g_match:
            changes["avg_glucose_level"] = float(g_match.group(1))
        b_match = re.search(r"bmi[^\d]{0,12}(\d{2}(?:\.\d+)?)", low)
        if b_match:
            changes["bmi"] = float(b_match.group(1))
        if "tidak hipertensi" in low or "kontrol tekanan darah" in low:
            changes["hypertension"] = 0

        if not changes:
            changes = {"smoking_status": "never smoked"}

        if ctx_form:
            res, tool_actions = execute_tool_call(
                "whatif_simulation",
                {"patient_data": ctx_form, "changes": changes},
                context_form_data=ctx_form,
            )
            actions.extend(tool_actions)
            if "error" not in res:
                delta = res["delta_percent"]
                arah = "turun" if delta < 0 else ("naik" if delta > 0 else "tetap")
                text = (
                    f"**Hasil Simulasi What-If ({res['model_name']}):**\n"
                    f"- Risiko sebelum perubahan: **{res['before_risk_percent']}%** ({res['before_risk_level']})\n"
                    f"- Risiko setelah perubahan: **{res['after_risk_percent']}%** ({res['after_risk_level']})\n"
                    f"- Selisih: **{abs(delta):.1f} poin persentase ({arah})**\n\n"
                    f"*{res['note']}*"
                )
                return text + notice, actions

        return (
            "Untuk menjalankan simulasi *what-if*, silakan isi formulir data pasien di halaman **Prediksi Risiko** "
            "terlebih dahulu (atau pilih salah satu contoh data), lalu tanyakan kembali skenario perubahannya."
        ) + notice, actions

    # 3. Pengisian form dari kalimat bebas
    extracted = _extract_patient_from_text(msg)
    if len(extracted) >= 2 or any(k in low for k in ["isi form", "isi formulir", "bantu isi"]):
        merged = {**(ctx_form or {}), **extracted}
        missing = [k for k in FIELD_INFO if k not in merged]
        if extracted:
            _, fill_actions = execute_tool_call(
                "fill_form", {"patient_data": extracted, "auto_navigate": True}
            )
            actions.extend(fill_actions)
            ringkasan = ", ".join(f"{FIELD_INFO[k]['label']}: **{v}**" for k, v in extracted.items())
            if missing:
                next_field = missing[0]
                text = (
                    f"Saya mengekstrak dan mengisikan data berikut ke formulir: {ringkasan}.\n\n"
                    f"Masih ada **{len(missing)} field** yang belum lengkap. Bisa sebutkan **{FIELD_INFO[next_field]['label']}** Anda? "
                    f"({FIELD_INFO[next_field]['description']})"
                )
            else:
                text = (
                    f"Data formulir Anda sudah lengkap dan berhasil diisikan: {ringkasan}.\n\n"
                    "Silakan klik tombol **Hitung Risiko** di formulir untuk melihat estimasi persentase risiko stroke."
                )
            return text + notice, actions
        return (
            "Tentu, saya bisa membantu mengisi formulir! Sebutkan data Anda dalam satu kalimat, misalnya: "
            "*\"Saya laki-laki 58 tahun, ada hipertensi, gula darah 150, perokok, tinggi 165 cm berat 70 kg.\"* "
            "Field yang belum disebut akan saya tanyakan satu per satu."
        ) + notice, actions

    # 4. Pertanyaan EDA / Statistik Dataset
    if any(k in low for k in ["berapa persen", "dataset", "kelompok usia", "perokok yang kena", "statistik", "berapa banyak"]):
        group_by = None
        if "usia" in low or "umur" in low:
            group_by = "age_group"
        elif "rokok" in low:
            group_by = "smoking_status"
        elif "hipertensi" in low or "darah tinggi" in low:
            group_by = "hypertension"
        elif "jantung" in low:
            group_by = "heart_disease"
        elif "kelamin" in low or "pria" in low or "wanita" in low:
            group_by = "gender"
        elif "kerja" in low:
            group_by = "work_type"
        elif "tinggal" in low or "kota" in low or "desa" in low:
            group_by = "Residence_type"

        eda_res, _ = execute_tool_call("query_eda", {"group_by": group_by or "smoking_status"})
        lines = "\n".join(
            f"- **{g['label']}**: {g['stroke_count']}/{g['total']} pasien (**{g['stroke_rate']}%** stroke)"
            for g in eda_res.get("groups", [])
        )
        text = (
            f"**Statistik Nyata Dataset StrokeSight ({eda_res['total_patients']} pasien bersih, "
            f"{eda_res['stroke_count']} kasus stroke / {eda_res['stroke_percent']}%):**\n"
            f"{lines}"
        )
        return text + notice, actions

    # 5. Pertanyaan Metrik Model
    if any(k in low for k in ["metrik", "performa", "perbandingan model", "model terbaik", "roc-auc", "f1", "recall", "precision"]):
        m_res, m_actions = execute_tool_call("get_model_metrics", {})
        actions.extend(m_actions)
        best = m_res.get("best_model", "xgb")
        lines = "\n".join(
            f"- **{info['name']}**: ROC-AUC={info['metrics']['roc_auc']}, PR-AUC={info['metrics']['pr_auc']}, "
            f"Recall(opt)={info['optimal_threshold_metrics']['recall']}, F1(opt)={info['optimal_threshold_metrics']['f1']}"
            for info in m_res.get("models", {}).values()
        )
        text = (
            f"**Perbandingan Performa 3 Model (Model Terbaik: {best.upper()}):**\n{lines}\n\n"
            f"*{m_res.get('best_model_reason', '')}*"
        )
        return text + notice, actions

    # 6. Navigasi halaman
    nav_map = {
        "overview": ["halaman utama", "beranda", "overview"],
        "eda": ["eksplorasi data", "halaman eda", "lihat grafik data"],
        "models": ["performa model", "halaman model"],
        "predict": ["halaman prediksi", "cek risiko", "formulir prediksi"],
        "about": ["halaman tentang", "metodologi"],
    }
    for page, kws in nav_map.items():
        if any(k in low for k in kws):
            _, nav_actions = execute_tool_call("navigate", {"page": page})
            actions.extend(nav_actions)
            return f"Baik, saya arahkan Anda ke halaman **{page.upper()}**." + notice, actions

    # 7. Penjelasan field form
    for fkey, finfo in FIELD_INFO.items():
        if fkey.lower() in low or finfo["label"].lower() in low or ("gula" in low and fkey == "avg_glucose_level") or ("darah tinggi" in low and fkey == "hypertension"):
            text = (
                f"**{finfo['label']} ({finfo['group']})**\n"
                f"- **Deskripsi:** {finfo['description']}\n"
                f"- **Kriteria/Rentang:** {finfo.get('criteria') or finfo.get('range', '-')}"
            )
            return text + notice, actions

    # 8. Pencocokan FAQ
    for faq in faq_data.get("faqs", []):
        if any(kw in low for kw in faq["keywords"]):
            return faq["answer"] + notice, actions

    # 9. Di luar topik vs sapaan umum
    greetings = ["halo", "hai", "hello", "selamat", "terima kasih", "makasih", "bantu"]
    if any(g in low for g in greetings):
        return (
            "Halo! Saya **StrokeSight Assistant**. Saya siap membantu Anda memahami hasil prediksi stroke, "
            "simulasi *what-if*, mengisi formulir, menjawab pertanyaan data EDA, atau menjelaskan cara kerja KNN, Random Forest, dan XGBoost."
        ) + notice, actions

    return (
        "Maaf, pertanyaan tersebut di luar topik layanan **StrokeSight**. "
        "Saya hanya dapat membantu topik seputar risiko stroke, faktor medis & gaya hidup pada formulir, "
        "eksplorasi dataset, serta performa model KNN, Random Forest, dan XGBoost."
    ) + notice, actions


# ==============================================================================
# INTEGRASI PROVIDER LLM (GEMINI & OPENAI-COMPATIBLE) DENGAN TOOL CALLING
# ==============================================================================
def _to_gemini_tools() -> List[Dict[str, Any]]:
    """Mengonversi skema tool ke format functionDeclarations Gemini."""
    return [
        {
            "functionDeclarations": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                }
                for t in TOOL_SCHEMAS
            ]
        }
    ]


def _to_openai_tools() -> List[Dict[str, Any]]:
    """Mengonversi skema tool ke format function calling OpenAI."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOL_SCHEMAS
    ]


async def _call_gemini_with_tools(
    req: ChatRequest,
    api_key: str,
    model_name: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Menjalankan dialog multi-turn Gemini dengan function calling."""
    system_text = _load_system_prompt()
    ctx_summary = _build_context_summary(req)
    if ctx_summary:
        system_text += f"\n\n# Konteks Sesi Saat Ini\n{ctx_summary}"

    contents: List[Dict[str, Any]] = []
    for item in req.history[-10:]:
        contents.append(
            {
                "role": "user" if item.role == "user" else "model",
                "parts": [{"text": item.content}],
            }
        )
    contents.append({"role": "user", "parts": [{"text": req.message}]})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    tools_payload = _to_gemini_tools()
    collected_actions: List[Dict[str, Any]] = []
    ctx_form = req.context.form_data if req.context else None

    async with httpx.AsyncClient(timeout=45.0) as client:
        for _ in range(4):
            body = {
                "systemInstruction": {"parts": [{"text": system_text}]},
                "contents": contents,
                "tools": tools_payload,
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 900},
            }
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code == 429:
                raise RuntimeError("Rate limit API LLM tercapai. Silakan coba lagi sebentar lagi.")
            if resp.status_code >= 400:
                raise RuntimeError(f"Error dari provider Gemini (HTTP {resp.status_code}).")

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("Respons kosong dari model Gemini.")
            parts = candidates[0].get("content", {}).get("parts", [])
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text_parts = [p.get("text", "") for p in parts if "text" in p]
                final_text = "".join(text_parts).strip()
                return final_text or "Maaf, saya tidak dapat menyusun jawaban saat ini.", collected_actions

            # Eksekusi setiap function call lalu kirim balik sebagai functionResponse
            fn_responses = []
            for fc in fn_calls:
                tname = fc["name"]
                targs = fc.get("args") or {}
                tool_result, new_actions = execute_tool_call(tname, targs, context_form_data=ctx_form)
                collected_actions.extend(new_actions)
                if tname == "fill_form" and isinstance(tool_result.get("filled_fields"), dict):
                    ctx_form = {**(ctx_form or {}), **tool_result["filled_fields"]}
                fn_responses.append(
                    {
                        "functionResponse": {
                            "name": tname,
                            "response": {"result": tool_result},
                        }
                    }
                )
            contents.append({"role": "user", "parts": fn_responses})

    return "Maaf, proses pemanggilan tool melebihi batas. Silakan ulangi pertanyaan lebih ringkas.", collected_actions


async def _call_openai_with_tools(
    req: ChatRequest,
    api_key: str,
    model_name: str,
    base_url: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Menjalankan dialog multi-turn OpenAI-compatible API dengan tool calling."""
    system_text = _load_system_prompt()
    ctx_summary = _build_context_summary(req)
    if ctx_summary:
        system_text += f"\n\n# Konteks Sesi Saat Ini\n{ctx_summary}"

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_text}]
    for item in req.history[-10:]:
        messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": req.message})

    endpoint = (base_url.rstrip("/") if base_url else "https://api.openai.com/v1") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    tools_payload = _to_openai_tools()
    collected_actions: List[Dict[str, Any]] = []
    ctx_form = req.context.form_data if req.context else None

    async with httpx.AsyncClient(timeout=45.0) as client:
        for _ in range(4):
            body = {
                "model": model_name,
                "messages": messages,
                "tools": tools_payload,
                "temperature": 0.3,
                "max_tokens": 900,
            }
            resp = await client.post(endpoint, headers=headers, json=body)
            if resp.status_code == 429:
                raise RuntimeError("Rate limit API LLM tercapai. Silakan coba lagi sebentar lagi.")
            if resp.status_code >= 400:
                raise RuntimeError(f"Error dari provider LLM (HTTP {resp.status_code}).")

            data = resp.json()
            msg = data["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return (msg.get("content") or "").strip(), collected_actions

            for tc in tool_calls:
                tname = tc["function"]["name"]
                try:
                    targs = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    targs = {}
                tool_result, new_actions = execute_tool_call(tname, targs, context_form_data=ctx_form)
                collected_actions.extend(new_actions)
                if tname == "fill_form" and isinstance(tool_result.get("filled_fields"), dict):
                    ctx_form = {**(ctx_form or {}), **tool_result["filled_fields"]}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

    return "Maaf, proses pemanggilan tool melebihi batas. Silakan ulangi pertanyaan lebih ringkas.", collected_actions


async def _stream_chat_response(req: ChatRequest) -> AsyncGenerator[str, None]:
    """Generator SSE untuk streaming teks jawaban, aksi frontend, dan metadata mode."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model_name = os.getenv("LLM_MODEL", "").strip() or (
        "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    )
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None

    # 1. Cek keamanan / darurat medis / prompt injection terlebih dahulu
    safety_text = _detect_safety_override(req.message)
    if safety_text:
        yield _sse_event("meta", {"mode": "safety_override", "provider": provider})
        for i in range(0, len(safety_text), 18):
            yield _sse_event("delta", {"text": safety_text[i : i + 18]})
            await asyncio.sleep(0.01)
        yield _sse_event("done", {"ok": True})
        return

    # 2. Jalankan provider LLM atau mode fallback
    actions: List[Dict[str, Any]] = []
    mode = "fallback"
    try:
        if api_key:
            mode = f"llm:{provider}"
            if provider == "gemini":
                reply_text, actions = await _call_gemini_with_tools(req, api_key, model_name)
            elif provider in ("openai", "openai_compatible"):
                reply_text, actions = await _call_openai_with_tools(
                    req, api_key, model_name, base_url=base_url
                )
            else:
                raise RuntimeError(
                    f"LLM_PROVIDER '{provider}' tidak didukung. Gunakan 'gemini' atau 'openai'."
                )
        else:
            reply_text, actions = _run_fallback_assistant(req)
    except Exception as exc:
        yield _sse_event("error", {"message": str(exc)})
        return

    yield _sse_event("meta", {"mode": mode, "provider": provider})

    for action in actions:
        yield _sse_event("action", action)

    # Stream teks secara halus ke frontend
    chunk_size = 20
    for i in range(0, len(reply_text), chunk_size):
        yield _sse_event("delta", {"text": reply_text[i : i + chunk_size]})
        await asyncio.sleep(0.012)

    yield _sse_event("done", {"ok": True})


@router.get("/chat/status")
def chat_status() -> Dict[str, Any]:
    """Menginformasikan apakah chatbot memakai LLM API aktif atau mode fallback."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    has_key = bool(os.getenv("LLM_API_KEY", "").strip())
    return {
        "online": True,
        "mode": "llm" if has_key else "fallback",
        "provider": provider,
    }


@router.post("/chat")
async def chat_endpoint(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Endpoint streaming SSE untuk chatbot StrokeSight Assistant."""
    client_ip = request.client.host if request.client else "local"
    _check_rate_limit(client_ip)
    return StreamingResponse(
        _stream_chat_response(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
