"""
Layanan Machine Learning untuk backend StrokeSight.
Memuat model terkalibrasi (KNN, Random Forest, XGBoost), SHAP explainer, dan metrics.json,
serta melayani inferensi prediksi risiko, penjelasan faktor lokal, dan simulasi what-if.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import BASE_FEATURE_LABELS, map_transformed_to_base  # noqa: E402
from preprocess import ALL_FEATURES  # noqa: E402

MODEL_NAMES: Dict[str, str] = {
    "knn": "K-Nearest Neighbors",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}


def classify_risk_level(prob: float) -> Literal["Rendah", "Sedang", "Tinggi"]:
    """
    Mengelompokkan probabilitas terkalibrasi menjadi Rendah, Sedang, atau Tinggi.
    Baseline prevalensi stroke pada dataset adalah ~4,9%.
    - < 5%: di bawah rata-rata populasi (Rendah)
    - 5%–19,9%: 1x–4x rata-rata populasi (Sedang)
    - >= 20%: >= 4x rata-rata populasi (Tinggi)
    """
    if prob < 0.05:
        return "Rendah"
    if prob < 0.20:
        return "Sedang"
    return "Tinggi"


@lru_cache(maxsize=1)
def _load_artifacts() -> Dict[str, Any]:
    """
    Memuat seluruh artefak model dan metrik dari direktori /models.
    Jika model belum ada atau gagal dimuat karena perbedaan versi scikit-learn/Python,
    otomatis melatih ulang via src/train.py agar tetap kompatibel.
    """
    metrics_path = MODELS_DIR / "metrics.json"

    def _read_all() -> Dict[str, Any]:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        models = {
            key: joblib.load(MODELS_DIR / f"{key}_model.joblib")
            for key in ("knn", "rf", "xgb")
        }
        shap_bundle = joblib.load(MODELS_DIR / "shap_bundle.joblib")
        return {
            "metrics": metrics,
            "models": models,
            "shap_bundle": shap_bundle,
        }

    try:
        if not metrics_path.exists():
            raise FileNotFoundError("metrics.json belum tersedia")
        return _read_all()
    except Exception:
        import gc
        import train  # noqa: E402

        # Gunakan n_jobs=1 agar aman di container memori terbatas (mis. Streamlit Cloud)
        train.main(n_jobs=1)
        gc.collect()
        return _read_all()


def reload_artifacts() -> None:
    """Membersihkan cache artefak jika model baru selesai dilatih ulang."""
    _load_artifacts.cache_clear()


def get_model_metrics() -> Dict[str, Any]:
    """Mengembalikan metrik lengkap seluruh model dari metrics.json."""
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)
    return _load_artifacts()["metrics"]


def get_feature_importance() -> Dict[str, Any]:
    """Mengembalikan feature importance (RF & XGBoost) serta ringkasan SHAP."""
    metrics = _load_artifacts()["metrics"]
    return {
        "feature_importance": metrics.get("feature_importance", {}),
        "shap_xgb": metrics.get("shap_xgb", {}),
    }


def _explain_patient_factor(base_feat: str, patient_dict: Dict[str, Any], impact: float) -> str:
    """Menyusun penjelasan bahasa awam untuk satu faktor pengaruh SHAP pasien."""
    arah = "meningkatkan" if impact >= 0 else "menekan"
    val = patient_dict.get(base_feat)

    if base_feat == "age":
        return f"Usia {int(round(float(val)))} tahun berkontribusi {arah} estimasi risiko stroke."
    if base_feat == "avg_glucose_level":
        g = float(val)
        status = "normal" if g < 100 else ("pra-diabetes" if g < 126 else "tinggi/diabetes")
        return f"Kadar glukosa {g:.1f} mg/dL ({status}) {arah} skor risiko model."
    if base_feat == "bmi":
        b = float(val)
        return f"Nilai BMI {b:.1f} kg/m² ikut {arah} profil risiko secara moderat."
    if base_feat == "hypertension":
        teks = "memiliki riwayat hipertensi" if int(val) == 1 else "tidak memiliki hipertensi"
        return f"Status {teks} {arah} probabilitas risiko."
    if base_feat == "heart_disease":
        teks = "memiliki riwayat penyakit jantung" if int(val) == 1 else "tanpa riwayat penyakit jantung"
        return f"Kondisi {teks} {arah} estimasi risiko."
    if base_feat == "smoking_status":
        label_map = {
            "never smoked": "tidak pernah merokok",
            "formerly smoked": "mantan perokok",
            "smokes": "perokok aktif",
            "Unknown": "status merokok tidak diketahui",
        }
        return f"Kebiasaan {label_map.get(str(val), str(val))} {arah} risiko."
    if base_feat == "ever_married":
        teks = "pernah/sedang menikah" if val == "Yes" else "belum pernah menikah"
        return f"Status pernikahan ({teks}) berkorelasi dengan kelompok usia dan {arah} skor."
    if base_feat == "work_type":
        return f"Kategori pekerjaan ({val}) memberikan kontribusi {arah} risiko."
    if base_feat == "Residence_type":
        teks = "perkotaan" if val == "Urban" else "pedesaan"
        return f"Lingkungan tempat tinggal ({teks}) berdampak kecil dan {arah} skor."
    if base_feat == "gender":
        teks = "laki-laki" if val == "Male" else "perempuan"
        return f"Jenis kelamin ({teks}) memberi pengaruh minor dan {arah} skor."
    return f"Faktor {BASE_FEATURE_LABELS.get(base_feat, base_feat)} {arah} estimasi risiko."


def _compute_local_top_factors(patient_dict: Dict[str, Any], top_n: int = 5) -> List[Dict[str, Any]]:
    """Menghitung kontribusi SHAP lokal per fitur asli untuk satu data pasien."""
    artifacts = _load_artifacts()
    shap_bundle = artifacts["shap_bundle"]
    preprocessor = shap_bundle["preprocessor"]
    explainer = shap_bundle["explainer"]
    feature_names = shap_bundle["feature_names"]

    df_one = pd.DataFrame([{k: patient_dict[k] for k in ALL_FEATURES}])
    X_trans = preprocessor.transform(df_one)
    shap_vals = explainer.shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    row_shap = np.asarray(shap_vals)[0]

    grouped: Dict[str, float] = {}
    for fname, sval in zip(feature_names, row_shap):
        base = map_transformed_to_base(fname)
        grouped[base] = grouped.get(base, 0.0) + float(sval)

    factors = []
    for base, impact in grouped.items():
        factors.append(
            {
                "feature": base,
                "label": BASE_FEATURE_LABELS.get(base, base),
                "impact": round(impact, 4),
                "direction": "meningkatkan" if impact >= 0 else "menurunkan",
                "explanation": _explain_patient_factor(base, patient_dict, impact),
            }
        )
    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[:top_n]


def predict_stroke_risk(patient_dict: Dict[str, Any], model_choice: str = "xgb") -> Dict[str, Any]:
    """
    Memprediksi risiko stroke (0–100%) untuk satu pasien dengan ketiga model
    serta mengembalikan faktor teratas berbasis SHAP.
    """
    artifacts = _load_artifacts()
    models = artifacts["models"]
    best_model = artifacts["metrics"].get("best_model", "xgb")

    df_one = pd.DataFrame([{k: patient_dict[k] for k in ALL_FEATURES}])
    all_probs = {
        key: round(float(mdl.predict_proba(df_one)[0, 1]), 4)
        for key, mdl in models.items()
    }

    selected_key = best_model if model_choice == "all" else model_choice
    if selected_key not in all_probs:
        selected_key = best_model

    selected_prob = all_probs[selected_key]
    top_factors = _compute_local_top_factors(patient_dict, top_n=5)

    return {
        "model": model_choice,
        "model_name": (
            f"Perbandingan Semua Model (Utama: {MODEL_NAMES[selected_key]})"
            if model_choice == "all"
            else MODEL_NAMES[selected_key]
        ),
        "probability": selected_prob,
        "risk_percent": round(selected_prob * 100, 1),
        "risk_level": classify_risk_level(selected_prob),
        "all_models": {k: round(v * 100, 1) for k, v in all_probs.items()},
        "top_factors": top_factors,
    }


def simulate_whatif(
    patient_dict: Dict[str, Any],
    changes_dict: Dict[str, Any],
    model_key: str = "xgb",
) -> Dict[str, Any]:
    """
    Menjalankan simulasi 'bagaimana jika' (what-if) dengan mengubah sebagian field
    pasien dan membandingkan probabilitas risiko sebelum vs sesudah.
    """
    artifacts = _load_artifacts()
    models = artifacts["models"]
    if model_key not in models:
        model_key = artifacts["metrics"].get("best_model", "xgb")
    mdl = models[model_key]

    before_df = pd.DataFrame([{k: patient_dict[k] for k in ALL_FEATURES}])
    before_prob = round(float(mdl.predict_proba(before_df)[0, 1]), 4)

    applied = {k: v for k, v in changes_dict.items() if v is not None and k in ALL_FEATURES}
    after_dict = {**patient_dict, **applied}
    after_df = pd.DataFrame([{k: after_dict[k] for k in ALL_FEATURES}])
    after_prob = round(float(mdl.predict_proba(after_df)[0, 1]), 4)

    before_pct = round(before_prob * 100, 1)
    after_pct = round(after_prob * 100, 1)

    return {
        "model": model_key,
        "model_name": MODEL_NAMES[model_key],
        "before_probability": before_prob,
        "before_risk_percent": before_pct,
        "before_risk_level": classify_risk_level(before_prob),
        "after_probability": after_prob,
        "after_risk_percent": after_pct,
        "after_risk_level": classify_risk_level(after_prob),
        "delta_percent": round(after_pct - before_pct, 1),
        "applied_changes": applied,
        "note": (
            "Ini adalah simulasi statistik berdasarkan pola dataset historis, "
            "bukan jaminan hasil klinis nyata. Konsultasikan perubahan gaya hidup "
            "atau pengobatan dengan tenaga medis."
        ),
    }
