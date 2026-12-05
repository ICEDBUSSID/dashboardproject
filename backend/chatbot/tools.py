"""
Definisi dan eksekusi tool (function calling) untuk StrokeSight Assistant.
Menghubungkan LLM ke layanan ML (/api/predict, /api/whatif), kueri EDA (/api/eda/query),
metrik model, info field formulir, serta aksi tervalidasi ke frontend (fill_form, navigate).
"""

from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from schemas import FrontendAction, PatientInput, WhatIfChanges
from services.eda_service import query_eda_stats
from services.ml_service import (
    get_feature_importance as ml_get_feature_importance,
    get_model_metrics as ml_get_model_metrics,
    predict_stroke_risk,
    simulate_whatif,
)

# Deskripsi dan kriteria resmi setiap field (selaras dengan frontend/src/config/fields.js)
FIELD_INFO: Dict[str, Dict[str, Any]] = {
    "gender": {
        "label": "Jenis Kelamin",
        "group": "A. Data Demografis",
        "options": ["Male (Laki-laki)", "Female (Perempuan)"],
        "description": "Jenis kelamin biologis pasien.",
        "criteria": "Kategori 'Other' tidak tersedia karena hanya terdapat 1 data di dataset asli.",
    },
    "age": {
        "label": "Usia",
        "group": "A. Data Demografis",
        "range": "1–100 tahun",
        "description": "Usia pasien saat ini dalam tahun.",
        "criteria": "Usia adalah salah satu faktor risiko stroke terkuat; risiko meningkat tajam setelah usia 55 tahun.",
    },
    "ever_married": {
        "label": "Status Pernikahan",
        "group": "A. Data Demografis",
        "options": ["Yes (Pernah/Sedang Menikah)", "No (Belum Pernah Menikah)"],
        "description": "Apakah pasien pernah atau sedang menikah.",
        "criteria": "Di dataset ini status pernikahan berkorelasi erat dengan usia pasien, bukan faktor medis langsung.",
    },
    "Residence_type": {
        "label": "Tipe Tempat Tinggal",
        "group": "A. Data Demografis",
        "options": ["Urban (Perkotaan)", "Rural (Pedesaan)"],
        "description": "Lingkungan tempat tinggal utama pasien.",
        "criteria": "Pilih Perkotaan (Urban) atau Pedesaan (Rural) sesuai domisili utama.",
    },
    "work_type": {
        "label": "Jenis Pekerjaan",
        "group": "A. Data Demografis",
        "options": [
            "Private (Swasta)",
            "Self-employed (Wiraswasta)",
            "Govt_job (Pegawai Negeri/Pemerintah)",
            "children (Anak-anak)",
            "Never_worked (Belum Pernah Bekerja)",
        ],
        "description": "Kategori aktivitas atau pekerjaan utama pasien.",
        "criteria": "Gunakan kategori yang paling sesuai dengan aktivitas harian utama saat ini.",
    },
    "hypertension": {
        "label": "Hipertensi",
        "group": "B. Rekam Medis",
        "options": ["1 (Ya)", "0 (Tidak)"],
        "description": "Apakah pasien pernah didiagnosis tekanan darah tinggi.",
        "criteria": "Tekanan darah >= 140/90 mmHg pada pengukuran berulang atau sedang mengonsumsi obat antihipertensi.",
    },
    "heart_disease": {
        "label": "Penyakit Jantung",
        "group": "B. Rekam Medis",
        "options": ["1 (Ya)", "0 (Tidak)"],
        "description": "Riwayat penyakit jantung yang pernah didiagnosis dokter.",
        "criteria": "Mencakup gagal jantung, penyakit jantung koroner, atau gangguan irama jantung seperti fibrilasi atrium.",
    },
    "avg_glucose_level": {
        "label": "Rata-rata Kadar Glukosa Darah",
        "group": "B. Rekam Medis",
        "range": "50–300 mg/dL",
        "description": "Rata-rata kadar gula darah pasien dalam satuan mg/dL.",
        "criteria": "< 100 mg/dL: Normal | 100–125 mg/dL: Pra-diabetes | >= 126 mg/dL: Diabetes / tinggi.",
    },
    "bmi": {
        "label": "Indeks Massa Tubuh (BMI)",
        "group": "B. Rekam Medis",
        "range": "10–70 kg/m²",
        "description": "Rasio berat badan terhadap tinggi badan kuadrat (berat kg / (tinggi m)^2).",
        "criteria": "< 18,5: Kurus | 18,5–24,9: Normal | 25–29,9: Kelebihan berat badan | >= 30: Obesitas.",
    },
    "smoking_status": {
        "label": "Status Merokok",
        "group": "C. Gaya Hidup",
        "options": [
            "never smoked (Tidak Pernah Merokok)",
            "formerly smoked (Mantan Perokok)",
            "smokes (Perokok Aktif)",
            "Unknown (Tidak Diketahui)",
        ],
        "description": "Riwayat kebiasaan merokok pasien.",
        "criteria": "Kategori 'Tidak Diketahui' (Unknown) adalah kategori asli dari dataset bila informasi merokok tidak tercatat.",
    },
}

# Skema deklarasi tool (kompatibel OpenAI function calling dan mudah dikonversi ke Gemini)
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "get_field_info",
        "description": "Mengambil deskripsi, rentang nilai, dan kriteria medis/input untuk field formulir StrokeSight.",
        "parameters": {
            "type": "object",
            "properties": {
                "field_name": {
                    "type": "string",
                    "description": "Nama field (mis. age, hypertension, avg_glucose_level, bmi, smoking_status, dll.) atau 'all' untuk semua field.",
                }
            },
            "required": ["field_name"],
        },
    },
    {
        "name": "predict_risk",
        "description": "Menghitung persentase risiko stroke (0-100%) dari model ML terkalibrasi dan faktor SHAP teratas. Selalu gunakan tool ini untuk angka risiko.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_data": {
                    "type": "object",
                    "description": "Objek lengkap 10 field pasien (gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status).",
                },
                "model": {
                    "type": "string",
                    "enum": ["knn", "rf", "xgb", "all"],
                    "description": "Model yang digunakan (default 'xgb' atau 'all').",
                },
            },
            "required": ["patient_data"],
        },
    },
    {
        "name": "whatif_simulation",
        "description": "Mensimulasikan perubahan faktor risiko (mis. berhenti merokok, menurunkan glukosa atau BMI) dan membandingkan risiko sebelum vs sesudah.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_data": {
                    "type": "object",
                    "description": "Data pasien saat ini (10 field lengkap). Jika kosong, sistem akan memakai form_data dari konteks jika tersedia.",
                },
                "changes": {
                    "type": "object",
                    "description": "Field yang ingin diubah, mis. {'smoking_status': 'never smoked'} atau {'avg_glucose_level': 100}.",
                },
                "model": {
                    "type": "string",
                    "enum": ["knn", "rf", "xgb"],
                    "description": "Model untuk simulasi (default 'xgb').",
                },
            },
            "required": ["changes"],
        },
    },
    {
        "name": "query_eda",
        "description": "Mengambil statistik nyata dari dataset 5.109 pasien (jumlah pasien, jumlah stroke, persentase stroke, rata-rata usia/glukosa/BMI) dengan filter dan pengelompokan.",
        "parameters": {
            "type": "object",
            "properties": {
                "group_by": {
                    "type": "string",
                    "enum": [
                        "age_group",
                        "gender",
                        "hypertension",
                        "heart_disease",
                        "ever_married",
                        "work_type",
                        "Residence_type",
                        "smoking_status",
                    ],
                    "description": "Kolom pengelompokan statistik (opsional).",
                },
                "age_min": {"type": "number"},
                "age_max": {"type": "number"},
                "gender": {"type": "string", "enum": ["Male", "Female"]},
                "hypertension": {"type": "integer", "enum": [0, 1]},
                "heart_disease": {"type": "integer", "enum": [0, 1]},
                "smoking_status": {
                    "type": "string",
                    "enum": ["never smoked", "formerly smoked", "smokes", "Unknown"],
                },
                "residence_type": {"type": "string", "enum": ["Urban", "Rural"]},
            },
        },
    },
    {
        "name": "get_model_metrics",
        "description": "Mengambil metrik performa (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC) untuk KNN, Random Forest, dan XGBoost serta info model terbaik.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_feature_importance",
        "description": "Mengambil peringkat feature importance Random Forest, XGBoost, dan nilai SHAP global.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "fill_form",
        "description": "Mengirim aksi ke frontend untuk mengisi formulir Prediksi Risiko secara otomatis. Gunakan hanya setelah mengonfirmasi data dengan pengguna.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_data": {
                    "type": "object",
                    "description": "Field formulir pasien yang sudah tervalidasi untuk diisikan ke UI.",
                },
                "auto_navigate": {
                    "type": "boolean",
                    "description": "Jika true, arahkan halaman ke Prediksi Risiko.",
                },
            },
            "required": ["patient_data"],
        },
    },
    {
        "name": "navigate",
        "description": "Mengarahkan tampilan dashboard frontend ke halaman tertentu.",
        "parameters": {
            "type": "object",
            "properties": {
                "page": {
                    "type": "string",
                    "enum": ["overview", "eda", "models", "predict", "about"],
                    "description": "Nama halaman tujuan di dashboard.",
                }
            },
            "required": ["page"],
        },
    },
]


def _normalize_patient_dict(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Mengisi tipe angka/boolean secara aman jika LLM mengirim string angka."""
    if not raw:
        return {}
    out = dict(raw)
    for num_key in ("age", "avg_glucose_level", "bmi"):
        if num_key in out and out[num_key] is not None:
            try:
                out[num_key] = float(out[num_key])
            except (TypeError, ValueError):
                pass
    for int_key in ("hypertension", "heart_disease"):
        if int_key in out and out[int_key] is not None:
            if isinstance(out[int_key], bool):
                out[int_key] = int(out[int_key])
            else:
                try:
                    out[int_key] = int(out[int_key])
                except (TypeError, ValueError):
                    pass
    return out


def execute_tool_call(
    tool_name: str,
    arguments: Dict[str, Any],
    context_form_data: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Menjalankan tool call secara aman dan mengembalikan (hasil_json, daftar_aksi_frontend).
    Semua output aksi frontend divalidasi dengan Pydantic FrontendAction.
    """
    actions: List[Dict[str, Any]] = []
    args = arguments or {}

    if tool_name == "get_field_info":
        fname = str(args.get("field_name", "all")).strip()
        if fname == "all":
            return {"fields": FIELD_INFO}, actions
        if fname in FIELD_INFO:
            return {"field": fname, **FIELD_INFO[fname]}, actions
        # Cari kecocokan parsial case-insensitive
        for k, v in FIELD_INFO.items():
            if k.lower() == fname.lower() or fname.lower() in v["label"].lower():
                return {"field": k, **v}, actions
        return {"error": f"Field '{fname}' tidak ditemukan.", "available_fields": list(FIELD_INFO.keys())}, actions

    if tool_name == "predict_risk":
        merged = {**(context_form_data or {}), **_normalize_patient_dict(args.get("patient_data"))}
        try:
            validated = PatientInput(**merged)
        except ValidationError as exc:
            return {"error": "Data pasien belum lengkap atau di luar rentang valid.", "details": exc.errors()}, actions
        model_choice = str(args.get("model") or "all")
        if model_choice not in ("knn", "rf", "xgb", "all"):
            model_choice = "all"
        res = predict_stroke_risk(validated.model_dump(), model_choice=model_choice)
        actions.append(
            FrontendAction(type="show_prediction", payload=res).model_dump()
        )
        return res, actions

    if tool_name == "whatif_simulation":
        base_raw = args.get("patient_data") or context_form_data or {}
        merged = _normalize_patient_dict(base_raw)
        try:
            validated_patient = PatientInput(**merged)
            validated_changes = WhatIfChanges(**_normalize_patient_dict(args.get("changes")))
        except ValidationError as exc:
            return {
                "error": "Data pasien dasar atau perubahan tidak lengkap/valid untuk simulasi what-if.",
                "details": exc.errors(),
            }, actions
        model_key = str(args.get("model") or "")
        if model_key not in ("knn", "rf", "xgb"):
            model_key = ml_get_model_metrics().get("best_model", "xgb")
        res = simulate_whatif(
            validated_patient.model_dump(),
            validated_changes.model_dump(),
            model_key=model_key,
        )
        actions.append(
            FrontendAction(type="show_whatif", payload=res).model_dump()
        )
        return res, actions

    if tool_name == "query_eda":
        res = query_eda_stats(
            group_by=args.get("group_by"),
            age_min=args.get("age_min"),
            age_max=args.get("age_max"),
            gender=args.get("gender"),
            hypertension=args.get("hypertension"),
            heart_disease=args.get("heart_disease"),
            smoking_status=args.get("smoking_status"),
            residence_type=args.get("residence_type"),
        )
        return res, actions

    if tool_name == "get_model_metrics":
        raw_metrics = ml_get_model_metrics()
        summary = {
            "best_model": raw_metrics.get("best_model"),
            "best_model_reason": raw_metrics.get("best_model_reason"),
            "models": {
                k: {
                    "name": v["name"],
                    "metrics": v["metrics"],
                    "optimal_threshold_metrics": v["optimal_threshold_metrics"],
                    "calibration_method": v["calibration_method"],
                }
                for k, v in raw_metrics.get("models", {}).items()
            },
        }
        actions.append(
            FrontendAction(type="show_metrics", payload=summary).model_dump()
        )
        return summary, actions

    if tool_name == "get_feature_importance":
        return ml_get_feature_importance(), actions

    if tool_name == "fill_form":
        raw_patient = _normalize_patient_dict(args.get("patient_data"))
        # Izinkan pengisian penuh atau parsial yang valid
        valid_partial: Dict[str, Any] = {}
        for k, v in raw_patient.items():
            if k in FIELD_INFO:
                valid_partial[k] = v
        if not valid_partial:
            return {"error": "Tidak ada field formulir yang valid untuk diisi."}, actions
        try:
            # Validasi penuh jika semua 10 field ada
            if len(valid_partial) == len(FIELD_INFO):
                valid_partial = PatientInput(**valid_partial).model_dump()
        except ValidationError as exc:
            return {"error": "Sebagian nilai di luar rentang valid.", "details": exc.errors()}, actions

        actions.append(
            FrontendAction(
                type="fill_form",
                payload={"patient_data": valid_partial},
            ).model_dump()
        )
        if args.get("auto_navigate", True):
            actions.append(
                FrontendAction(type="navigate", payload={"page": "predict"}).model_dump()
            )
        return {"status": "ok", "filled_fields": valid_partial}, actions

    if tool_name == "navigate":
        page = str(args.get("page", "overview"))
        if page not in ("overview", "eda", "models", "predict", "about"):
            return {"error": f"Halaman '{page}' tidak dikenal."}, actions
        actions.append(
            FrontendAction(type="navigate", payload={"page": page}).model_dump()
        )
        return {"status": "ok", "navigated_to": page}, actions

    return {"error": f"Tool '{tool_name}' tidak dikenal."}, actions
