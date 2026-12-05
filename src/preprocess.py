"""
Modul preprocessing data untuk proyek StrokeSight.
Menangani pemuatan dataset, pembersihan data (drop id, hapus gender 'Other',
konversi BMI), analisis missing/duplikat/outlier, pemisahan train/test stratified,
dan pembangunan ColumnTransformer agar tidak terjadi data leakage.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Definisi kolom fitur sesuai spesifikasi dataset
NUMERIC_FEATURES: List[str] = ["age", "avg_glucose_level", "bmi"]
BINARY_FEATURES: List[str] = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
ALL_FEATURES: List[str] = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET_COL: str = "stroke"

# Kategori eksplisit agar urutan one-hot encoding konsisten lintas sesi
CATEGORY_LEVELS = [
    ["Female", "Male"],  # 'Other' dihapus saat pembersihan
    ["No", "Yes"],
    ["Govt_job", "Never_worked", "Private", "Self-employed", "children"],
    ["Rural", "Urban"],
    ["Unknown", "formerly smoked", "never smoked", "smokes"],
]


def get_default_data_path() -> Path:
    """Mengembalikan path default dataset relatif terhadap root proyek."""
    return Path(__file__).resolve().parent.parent / "data" / "healthcare-dataset-stroke-data.csv"


def load_and_clean_data(csv_path: Path | str | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Memuat dataset stroke, membersihkan baris tidak valid, dan merangkum
    statistik kualitas data (missing value, duplikat, outlier IQR).
    """
    path = Path(csv_path) if csv_path else get_default_data_path()
    df_raw = pd.read_csv(path, na_values=["N/A", "NA", ""])

    raw_rows = int(len(df_raw))
    missing_before = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}

    # Buang kolom id karena hanya pengidentifikasi unik, bukan fitur prediktif
    df = df_raw.drop(columns=["id"], errors="ignore").copy()

    # Hapus baris dengan gender 'Other' (hanya 1 baris di dataset)
    other_gender_count = int((df["gender"] == "Other").sum())
    df = df[df["gender"] != "Other"].copy()

    # Pastikan tipe numerik benar
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
    df["hypertension"] = df["hypertension"].astype(int)
    df["heart_disease"] = df["heart_disease"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Cek dan hapus duplikat persis jika ada
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().copy()

    # Deteksi outlier berbasis IQR (hanya dicatat untuk dokumentasi EDA,
    # nilai klinis ekstrem seperti glukosa tinggi / BMI tinggi tetap dipertahankan)
    outliers_iqr: Dict[str, Dict[str, float | int]] = {}
    for col in NUMERIC_FEATURES:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outliers_iqr[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "outlier_count": count,
        }

    df = df.reset_index(drop=True)

    quality_report: Dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "dropped_other_gender": other_gender_count,
        "dropped_duplicates": duplicate_count,
        "missing_values_before_imputation": missing_before,
        "outliers_iqr": outliers_iqr,
        "target_distribution": {
            "non_stroke": int((df[TARGET_COL] == 0).sum()),
            "stroke": int((df[TARGET_COL] == 1).sum()),
            "positive_rate_percent": round(float(df[TARGET_COL].mean() * 100), 2),
        },
    }
    return df, quality_report


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Membagi data menjadi train dan test (80/20 stratified) sebelum melakukan
    imputasi, scaling, atau resampling untuk mencegah data leakage.
    """
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor() -> ColumnTransformer:
    """
    Membangun ColumnTransformer:
    - Numerik (age, avg_glucose_level, bmi): imputasi median + StandardScaler
    - Biner (hypertension, heart_disease): diteruskan apa adanya (0/1)
    - Kategorikal: OneHotEncoder dengan kategori eksplisit
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=CATEGORY_LEVELS,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_readable_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Mengambil daftar nama fitur hasil transformasi ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())
