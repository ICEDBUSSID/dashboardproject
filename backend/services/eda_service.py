"""
Layanan Eksplorasi Data (EDA) untuk backend StrokeSight.
Menyediakan statistik ringkas KPI, distribusi terfilter untuk chart frontend,
serta endpoint kueri dinamis untuk chatbot dan analisis interaktif.
"""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import load_and_clean_data  # noqa: E402

CATEGORY_LABELS_ID: Dict[str, Dict[Any, str]] = {
    "gender": {"Male": "Laki-laki", "Female": "Perempuan"},
    "hypertension": {0: "Tidak Hipertensi", 1: "Hipertensi"},
    "heart_disease": {0: "Tidak Penyakit Jantung", 1: "Penyakit Jantung"},
    "ever_married": {"Yes": "Pernah/Sedang Menikah", "No": "Belum Pernah Menikah"},
    "work_type": {
        "Private": "Swasta",
        "Self-employed": "Wiraswasta",
        "Govt_job": "Pegawai Pemerintah",
        "children": "Anak-anak",
        "Never_worked": "Belum Pernah Bekerja",
    },
    "Residence_type": {"Urban": "Perkotaan", "Rural": "Pedesaan"},
    "smoking_status": {
        "never smoked": "Tidak Pernah Merokok",
        "formerly smoked": "Mantan Perokok",
        "smokes": "Perokok Aktif",
        "Unknown": "Tidak Diketahui",
    },
}


@lru_cache(maxsize=1)
def _get_cached_dataset() -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Memuat dan menyimpan dataset bersih di memori."""
    return load_and_clean_data(PROJECT_ROOT / "data" / "healthcare-dataset-stroke-data.csv")


def _apply_filters(
    df: pd.DataFrame,
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    gender: Optional[str] = None,
    hypertension: Optional[int] = None,
    heart_disease: Optional[int] = None,
    smoking_status: Optional[str] = None,
    ever_married: Optional[str] = None,
    work_type: Optional[str] = None,
    residence_type: Optional[str] = None,
) -> pd.DataFrame:
    """Menerapkan filter opsional pada DataFrame dataset."""
    filtered = df
    if age_min is not None:
        filtered = filtered[filtered["age"] >= age_min]
    if age_max is not None:
        filtered = filtered[filtered["age"] <= age_max]
    if gender and gender != "all":
        filtered = filtered[filtered["gender"] == gender]
    if hypertension is not None:
        filtered = filtered[filtered["hypertension"] == hypertension]
    if heart_disease is not None:
        filtered = filtered[filtered["heart_disease"] == heart_disease]
    if smoking_status and smoking_status != "all":
        filtered = filtered[filtered["smoking_status"] == smoking_status]
    if ever_married and ever_married != "all":
        filtered = filtered[filtered["ever_married"] == ever_married]
    if work_type and work_type != "all":
        filtered = filtered[filtered["work_type"] == work_type]
    if residence_type and residence_type != "all":
        filtered = filtered[filtered["Residence_type"] == residence_type]
    return filtered


def get_eda_summary() -> Dict[str, Any]:
    """Mengembalikan statistik ringkas KPI untuk halaman Overview dan EDA."""
    df, quality = _get_cached_dataset()
    total = int(len(df))
    stroke_count = int((df["stroke"] == 1).sum())
    non_stroke_count = total - stroke_count
    return {
        "total_patients": total,
        "raw_rows": quality["raw_rows"],
        "stroke_count": stroke_count,
        "non_stroke_count": non_stroke_count,
        "stroke_percent": round((stroke_count / max(total, 1)) * 100, 2),
        "avg_age": round(float(df["age"].mean()), 1),
        "avg_glucose": round(float(df["avg_glucose_level"].mean()), 1),
        "avg_bmi": round(float(df["bmi"].dropna().mean()), 1),
        "missing_bmi_count": quality["missing_values_before_imputation"].get("bmi", 0),
        "quality_report": quality,
    }


def _build_histogram(df: pd.DataFrame, col: str, bins: List[float]) -> List[Dict[str, Any]]:
    """Membuat data histogram stroke vs non-stroke berdasarkan bin tertentu."""
    if df.empty:
        return []
    sub = df[[col, "stroke"]].dropna()
    if sub.empty:
        return []

    cut = pd.cut(sub[col], bins=bins, include_lowest=True)
    grouped = sub.groupby(cut, observed=False)["stroke"].agg(["count", "sum"])
    rows = []
    for interval, row in grouped.iterrows():
        total = int(row["count"])
        pos = int(row["sum"])
        neg = total - pos
        label = f"{int(round(interval.left))}–{int(round(interval.right))}"
        rows.append(
            {
                "bin": label,
                "non_stroke": neg,
                "stroke": pos,
                "total": total,
                "stroke_rate": round((pos / total) * 100, 2) if total > 0 else 0.0,
            }
        )
    return rows


def _build_categorical_rates(df: pd.DataFrame, col: str) -> List[Dict[str, Any]]:
    """Menghitung jumlah dan persentase kasus stroke per kategori."""
    if df.empty:
        return []
    grouped = df.groupby(col, observed=False)["stroke"].agg(["count", "sum"]).reset_index()
    labels_map = CATEGORY_LABELS_ID.get(col, {})
    rows = []
    for _, r in grouped.iterrows():
        key = r[col]
        total = int(r["count"])
        pos = int(r["sum"])
        rows.append(
            {
                "category": str(key),
                "label": labels_map.get(key, str(key)),
                "total": total,
                "stroke_count": pos,
                "non_stroke_count": total - pos,
                "stroke_rate": round((pos / total) * 100, 2) if total > 0 else 0.0,
            }
        )
    rows.sort(key=lambda item: item["stroke_rate"], reverse=True)
    return rows


def get_eda_distributions(
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    gender: Optional[str] = None,
    hypertension: Optional[int] = None,
    heart_disease: Optional[int] = None,
    smoking_status: Optional[str] = None,
    residence_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Mengembalikan seluruh data distribusi terfilter untuk halaman EDA."""
    df_all, _ = _get_cached_dataset()
    df = _apply_filters(
        df_all,
        age_min=age_min,
        age_max=age_max,
        gender=gender,
        hypertension=hypertension,
        heart_disease=heart_disease,
        smoking_status=smoking_status,
        residence_type=residence_type,
    )

    total = int(len(df))
    stroke_count = int((df["stroke"] == 1).sum()) if total > 0 else 0
    non_stroke_count = total - stroke_count

    histograms = {
        "age": _build_histogram(df, "age", [0, 18, 30, 40, 50, 60, 70, 85]),
        "avg_glucose_level": _build_histogram(
            df, "avg_glucose_level", [50, 80, 100, 126, 160, 200, 240, 280]
        ),
        "bmi": _build_histogram(df, "bmi", [10, 18.5, 25, 30, 35, 45, 100]),
    }

    categorical_cols = [
        "gender",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
    ]
    categorical_rates = {col: _build_categorical_rates(df, col) for col in categorical_cols}

    corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
    corr_labels = {
        "age": "Usia",
        "avg_glucose_level": "Glukosa",
        "bmi": "BMI",
        "hypertension": "Hipertensi",
        "heart_disease": "Jantung",
        "stroke": "Stroke",
    }
    if total >= 3:
        corr_df = df[corr_cols].corr().fillna(0).round(3)
        correlation = [
            {
                "row": corr_labels[r],
                "values": {corr_labels[c]: float(corr_df.loc[r, c]) for c in corr_cols},
            }
            for r in corr_cols
        ]
    else:
        correlation = []

    return {
        "filtered_total": total,
        "stroke_count": stroke_count,
        "non_stroke_count": non_stroke_count,
        "stroke_percent": round((stroke_count / total) * 100, 2) if total > 0 else 0.0,
        "target_distribution": [
            {"name": "Tidak Stroke (0)", "value": non_stroke_count, "key": "non_stroke"},
            {"name": "Stroke (1)", "value": stroke_count, "key": "stroke"},
        ],
        "histograms": histograms,
        "categorical_rates": categorical_rates,
        "correlation_matrix": correlation,
    }


def query_eda_stats(
    group_by: Optional[str] = None,
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    gender: Optional[str] = None,
    hypertension: Optional[int] = None,
    heart_disease: Optional[int] = None,
    smoking_status: Optional[str] = None,
    ever_married: Optional[str] = None,
    work_type: Optional[str] = None,
    residence_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Menjalankan kueri statistik dataset secara dinamis (dipakai /api/eda/query & chatbot).
    Mendukung pengelompokan menurut kategori atau 'age_group'.
    """
    df_all, _ = _get_cached_dataset()
    df = _apply_filters(
        df_all,
        age_min=age_min,
        age_max=age_max,
        gender=gender,
        hypertension=hypertension,
        heart_disease=heart_disease,
        smoking_status=smoking_status,
        ever_married=ever_married,
        work_type=work_type,
        residence_type=residence_type,
    )

    total = int(len(df))
    stroke_count = int((df["stroke"] == 1).sum()) if total > 0 else 0
    result: Dict[str, Any] = {
        "total_patients": total,
        "stroke_count": stroke_count,
        "non_stroke_count": total - stroke_count,
        "stroke_percent": round((stroke_count / total) * 100, 2) if total > 0 else 0.0,
        "avg_age": round(float(df["age"].mean()), 1) if total > 0 else None,
        "avg_glucose": round(float(df["avg_glucose_level"].mean()), 1) if total > 0 else None,
        "avg_bmi": round(float(df["bmi"].dropna().mean()), 1)
        if total > 0 and not df["bmi"].dropna().empty
        else None,
        "filters_applied": {
            k: v
            for k, v in {
                "age_min": age_min,
                "age_max": age_max,
                "gender": gender,
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "smoking_status": smoking_status,
                "ever_married": ever_married,
                "work_type": work_type,
                "residence_type": residence_type,
            }.items()
            if v is not None and v != "all"
        },
        "groups": [],
    }

    if group_by and total > 0:
        if group_by == "age_group":
            bins = [0, 18, 35, 45, 55, 65, 75, 100]
            labels = ["0–18 th", "19–35 th", "36–45 th", "46–55 th", "56–65 th", "66–75 th", ">75 th"]
            temp = df.copy()
            temp["age_group"] = pd.cut(temp["age"], bins=bins, labels=labels, include_lowest=True)
            grouped = temp.groupby("age_group", observed=False)["stroke"].agg(["count", "sum"])
            groups = []
            for label, r in grouped.iterrows():
                cnt = int(r["count"])
                pos = int(r["sum"])
                groups.append(
                    {
                        "category": str(label),
                        "label": str(label),
                        "total": cnt,
                        "stroke_count": pos,
                        "stroke_rate": round((pos / cnt) * 100, 2) if cnt > 0 else 0.0,
                    }
                )
            result["groups"] = groups
        elif group_by in CATEGORY_LABELS_ID:
            result["groups"] = _build_categorical_rates(df, group_by)

    return result
