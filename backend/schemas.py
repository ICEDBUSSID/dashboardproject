"""
Skema Pydantic untuk validasi input/output API StrokeSight.
Mencakup validasi ketat rentang medis & gaya hidup pasien, permintaan what-if,
permintaan chatbot, serta validasi output tool call.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PatientInput(BaseModel):
    """Data medis dan gaya hidup pasien untuk prediksi risiko stroke."""

    gender: Literal["Male", "Female"] = Field(
        ..., description="Jenis kelamin biologis (Male/Female)"
    )
    age: float = Field(..., ge=1, le=100, description="Usia pasien (1–100 tahun)")
    hypertension: int = Field(..., ge=0, le=1, description="Riwayat hipertensi (0=Tidak, 1=Ya)")
    heart_disease: int = Field(
        ..., ge=0, le=1, description="Riwayat penyakit jantung (0=Tidak, 1=Ya)"
    )
    ever_married: Literal["Yes", "No"] = Field(..., description="Status pernikahan (Yes/No)")
    work_type: Literal[
        "Private", "Self-employed", "Govt_job", "children", "Never_worked"
    ] = Field(..., description="Jenis pekerjaan pasien")
    Residence_type: Literal["Urban", "Rural"] = Field(
        ..., description="Tipe tempat tinggal (Urban/Rural)"
    )
    avg_glucose_level: float = Field(
        ..., ge=50, le=300, description="Rata-rata kadar glukosa darah (50–300 mg/dL)"
    )
    bmi: float = Field(..., ge=10, le=70, description="Indeks Massa Tubuh / BMI (10–70 kg/m²)")
    smoking_status: Literal[
        "never smoked", "formerly smoked", "smokes", "Unknown"
    ] = Field(..., description="Status kebiasaan merokok")


class PredictRequest(PatientInput):
    """Permintaan prediksi risiko stroke dengan pilihan model."""

    model: Literal["knn", "rf", "xgb", "all"] = Field(
        default="xgb",
        description="Model ML yang digunakan: knn, rf, xgb, atau all",
    )


class TopFactor(BaseModel):
    """Satu faktor paling berpengaruh terhadap hasil prediksi pasien."""

    feature: str
    label: str
    impact: float
    direction: Literal["meningkatkan", "menurunkan"]
    explanation: str


class PredictResponse(BaseModel):
    """Respons standar endpoint POST /api/predict."""

    model: str
    model_name: str
    probability: float
    risk_percent: float
    risk_level: Literal["Rendah", "Sedang", "Tinggi"]
    all_models: Dict[str, float]
    top_factors: List[TopFactor]


class WhatIfChanges(BaseModel):
    """Perubahan fitur pasien untuk simulasi bagaimana-jika (what-if)."""

    gender: Optional[Literal["Male", "Female"]] = None
    age: Optional[float] = Field(default=None, ge=1, le=100)
    hypertension: Optional[int] = Field(default=None, ge=0, le=1)
    heart_disease: Optional[int] = Field(default=None, ge=0, le=1)
    ever_married: Optional[Literal["Yes", "No"]] = None
    work_type: Optional[
        Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    ] = None
    Residence_type: Optional[Literal["Urban", "Rural"]] = None
    avg_glucose_level: Optional[float] = Field(default=None, ge=50, le=300)
    bmi: Optional[float] = Field(default=None, ge=10, le=70)
    smoking_status: Optional[
        Literal["never smoked", "formerly smoked", "smokes", "Unknown"]
    ] = None


class WhatIfRequest(BaseModel):
    """Permintaan simulasi what-if."""

    patient: PatientInput
    changes: WhatIfChanges
    model: Literal["knn", "rf", "xgb"] = Field(default="xgb")


class WhatIfResponse(BaseModel):
    """Respons perbandingan risiko sebelum dan sesudah simulasi what-if."""

    model: str
    model_name: str
    before_probability: float
    before_risk_percent: float
    before_risk_level: Literal["Rendah", "Sedang", "Tinggi"]
    after_probability: float
    after_risk_percent: float
    after_risk_level: Literal["Rendah", "Sedang", "Tinggi"]
    delta_percent: float
    applied_changes: Dict[str, Any]
    note: str


class ChatMessageItem(BaseModel):
    """Satu pesan dalam riwayat percakapan chatbot."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2500)


class ChatContext(BaseModel):
    """Konteks halaman, form, dan hasil prediksi terakhir untuk chatbot."""

    current_page: Optional[str] = "overview"
    form_data: Optional[Dict[str, Any]] = None
    last_prediction: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    """Permintaan ke endpoint streaming POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=1500)
    history: List[ChatMessageItem] = Field(default_factory=list, max_length=20)
    context: Optional[ChatContext] = None

    @field_validator("message")
    @classmethod
    def sanitize_message(cls, value: str) -> str:
        """Membersihkan karakter kontrol tak terduga dan spasi berlebih."""
        cleaned = "".join(ch for ch in value if ch == "\n" or ord(ch) >= 32).strip()
        if not cleaned:
            raise ValueError("Pesan tidak boleh kosong.")
        return cleaned


class FrontendAction(BaseModel):
    """Aksi terstruktur yang divalidasi sebelum dikirim ke frontend dari tool call."""

    type: Literal["fill_form", "navigate", "trigger_predict", "show_whatif", "show_metrics", "show_prediction"]
    payload: Dict[str, Any]
