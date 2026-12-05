"""
Entrypoint aplikasi FastAPI untuk backend StrokeSight.
Menyediakan endpoint EDA, performa & importance model, prediksi risiko,
simulasi what-if, serta router chatbot streaming SSE.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from chatbot.router import router as chatbot_router
from schemas import PredictRequest, PredictResponse, WhatIfRequest, WhatIfResponse
from services.eda_service import get_eda_distributions, get_eda_summary, query_eda_stats
from services.ml_service import (
    get_feature_importance,
    get_model_metrics,
    predict_stroke_risk,
    simulate_whatif,
)

# Muat variabel lingkungan dari .env di root proyek (jika ada)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(
    title="StrokeSight API",
    description="API Backend untuk Prediksi Risiko Stroke (KNN, Random Forest, XGBoost), EDA, dan StrokeSight Assistant.",
    version="1.0.0",
)

# Konfigurasi CORS agar frontend Vite dapat mengakses backend
frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173")
allowed_origins = [
    frontend_url,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(allowed_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chatbot_router)


@app.get("/api/health")
def health_check():
    """Pemeriksaan kesehatan layanan backend."""
    return {"status": "ok", "service": "StrokeSight API"}


@app.get("/api/eda/summary")
def api_eda_summary():
    """Statistik ringkas KPI dataset stroke."""
    return get_eda_summary()


@app.get("/api/eda/distributions")
def api_eda_distributions(
    age_min: Optional[float] = Query(default=None, ge=0, le=100),
    age_max: Optional[float] = Query(default=None, ge=0, le=100),
    gender: Optional[str] = Query(default=None),
    hypertension: Optional[int] = Query(default=None, ge=0, le=1),
    heart_disease: Optional[int] = Query(default=None, ge=0, le=1),
    smoking_status: Optional[str] = Query(default=None),
    residence_type: Optional[str] = Query(default=None),
):
    """Data terfilter untuk seluruh chart eksplorasi data (EDA)."""
    return get_eda_distributions(
        age_min=age_min,
        age_max=age_max,
        gender=gender,
        hypertension=hypertension,
        heart_disease=heart_disease,
        smoking_status=smoking_status,
        residence_type=residence_type,
    )


@app.get("/api/eda/query")
def api_eda_query(
    group_by: Optional[str] = Query(default=None),
    age_min: Optional[float] = Query(default=None, ge=0, le=100),
    age_max: Optional[float] = Query(default=None, ge=0, le=100),
    gender: Optional[str] = Query(default=None),
    hypertension: Optional[int] = Query(default=None, ge=0, le=1),
    heart_disease: Optional[int] = Query(default=None, ge=0, le=1),
    smoking_status: Optional[str] = Query(default=None),
    ever_married: Optional[str] = Query(default=None),
    work_type: Optional[str] = Query(default=None),
    residence_type: Optional[str] = Query(default=None),
):
    """Kueri statistik dinamis untuk chatbot dan analisis berfilter."""
    return query_eda_stats(
        group_by=group_by,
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


@app.get("/api/models/metrics")
def api_models_metrics():
    """Mengembalikan metrik evaluasi ketiga model dan strategi imbalance."""
    try:
        return get_model_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/models/importance")
def api_models_importance():
    """Mengembalikan feature importance (RF & XGBoost) serta SHAP summary."""
    try:
        return get_feature_importance()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/predict", response_model=PredictResponse)
def api_predict(payload: PredictRequest):
    """Menghitung persentase risiko stroke (0–100%) dan faktor SHAP lokal."""
    try:
        patient_dict = payload.model_dump(exclude={"model"})
        return predict_stroke_risk(patient_dict, model_choice=payload.model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/whatif", response_model=WhatIfResponse)
def api_whatif(payload: WhatIfRequest):
    """Simulasi bagaimana-jika (what-if) untuk membandingkan risiko sebelum dan sesudah."""
    try:
        return simulate_whatif(
            payload.patient.model_dump(),
            payload.changes.model_dump(),
            model_key=payload.model,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
