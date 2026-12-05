"""
Antarmuka Streamlit untuk proyek StrokeSight:
"Prediksi Risiko Stroke Berdasarkan Rekam Medis dan Gaya Hidup Menggunakan
K-Nearest Neighbors, Random Forest, dan XGBoost".

Menjalankan aplikasi:
    streamlit run streamlit_app.py
"""

import asyncio
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(PROJECT_ROOT / ".env")

from chatbot.router import (  # noqa: E402
    _call_gemini_with_tools,
    _call_openai_with_tools,
    _detect_safety_override,
    _run_fallback_assistant,
)
from chatbot.tools import FIELD_INFO  # noqa: E402
from schemas import ChatContext, ChatMessageItem, ChatRequest  # noqa: E402
from services.eda_service import (  # noqa: E402
    get_eda_distributions,
    get_eda_summary,
)
from services.ml_service import (  # noqa: E402
    get_model_metrics,
    predict_stroke_risk,
)

RESEARCH_TITLE = (
    "Prediksi Risiko Stroke Berdasarkan Rekam Medis dan Gaya Hidup Menggunakan "
    "K-Nearest Neighbors, Random Forest, dan XGBoost"
)

NAV_OPTIONS = [
    "Overview",
    "Eksplorasi Data",
    "Performa Model",
    "Prediksi Risiko",
    "Tentang",
]

PAGE_KEY_TO_NAV = {
    "overview": "Overview",
    "eda": "Eksplorasi Data",
    "models": "Performa Model",
    "predict": "Prediksi Risiko",
    "about": "Tentang",
}

SAMPLE_PRESETS = {
    "Dewasa Muda Sehat": {
        "gender": "Female",
        "age": 26,
        "ever_married": "No",
        "Residence_type": "Urban",
        "work_type": "Private",
        "hypertension": 0,
        "heart_disease": 0,
        "avg_glucose_level": 86.5,
        "bmi": 21.8,
        "smoking_status": "never smoked",
    },
    "Paruh Baya Risiko Sedang": {
        "gender": "Male",
        "age": 60,
        "ever_married": "Yes",
        "Residence_type": "Urban",
        "work_type": "Govt_job",
        "hypertension": 1,
        "heart_disease": 0,
        "avg_glucose_level": 135.0,
        "bmi": 28.4,
        "smoking_status": "formerly smoked",
    },
    "Lansia Risiko Tinggi": {
        "gender": "Male",
        "age": 74,
        "ever_married": "Yes",
        "Residence_type": "Rural",
        "work_type": "Self-employed",
        "hypertension": 1,
        "heart_disease": 1,
        "avg_glucose_level": 218.4,
        "bmi": 31.8,
        "smoking_status": "smokes",
    },
}

DEFAULT_FORM = dict(SAMPLE_PRESETS["Dewasa Muda Sehat"])

st.set_page_config(
    page_title="StrokeSight — Prediksi Risiko Stroke",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tema & styling agar selaras dengan identitas visual StrokeSight (aksen teal, kartu rounded)
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
      }
      div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 1rem;
        padding: 1rem 1.1rem;
        background: rgba(13, 148, 136, 0.03);
      }
      .stButton > button[kind="primary"] {
        background-color: #0d9488;
        border-color: #0d9488;
        border-radius: 0.75rem;
        font-weight: 600;
      }
      .stButton > button[kind="primary"]:hover {
        background-color: #0f766e;
        border-color: #0f766e;
      }
      .stButton > button {
        border-radius: 0.75rem;
      }
      .ss-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 1rem;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
      }
      .ss-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(13, 148, 136, 0.12);
        color: #0d9488;
        margin-right: 0.35rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    """Menginisialisasi session_state untuk navigasi, form, hasil prediksi, dan chatbot."""
    if "page" not in st.session_state or st.session_state.page not in NAV_OPTIONS:
        st.session_state.page = "Overview"
    if "form_data" not in st.session_state:
        st.session_state.form_data = dict(DEFAULT_FORM)
    if "form_version" not in st.session_state:
        st.session_state.form_version = 0
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None
    if "chat_open" not in st.session_state:
        st.session_state.chat_open = False
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_chat_prompt" not in st.session_state:
        st.session_state.pending_chat_prompt = ""


@st.cache_data(show_spinner=False)
def cached_eda_summary():
    return get_eda_summary()


@st.cache_data(show_spinner=False)
def cached_model_metrics():
    return get_model_metrics()


def glucose_status(val: float) -> tuple[str, str]:
    if val < 100:
        return "Normal (< 100 mg/dL)", "green"
    if val < 126:
        return "Pra-diabetes (100–125 mg/dL)", "orange"
    return "Diabetes / Tinggi (>= 126 mg/dL)", "red"


def bmi_status(val: float) -> tuple[str, str]:
    if val < 18.5:
        return "Kurus (< 18,5)", "orange"
    if val < 25:
        return "Normal (18,5–24,9)", "green"
    if val < 30:
        return "Kelebihan berat badan (25–29,9)", "orange"
    return "Obesitas (>= 30)", "red"


def render_overview() -> None:
    st.markdown(
        """
        <div style="padding:1.75rem;border-radius:1.25rem;border:1px solid rgba(13,148,136,0.28);background:linear-gradient(135deg, rgba(13,148,136,0.10), transparent);">
            <span class="ss-badge">KNN · Random Forest · XGBoost</span>
            <span class="ss-badge">Dataset: 5.110 pasien</span>
            <h1 style="margin:0.6rem 0 0.2rem 0;font-size:2.5rem;font-weight:800;">Stroke<span style="color:#0d9488;">Sight</span></h1>
            <p style="margin:0;color:#64748b;font-size:1.05rem;">Prediksi Risiko Stroke Berbasis Machine Learning</p>
            <p style="margin:0.65rem 0 0 0;font-size:0.92rem;max-width:46rem;">
                Jelajahi pola klinis pasien stroke, bandingkan keandalan tiga model Machine Learning terkalibrasi,
                dan lakukan simulasi estimasi risiko stroke secara interaktif bersama asisten AI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, _ = st.columns([1.4, 1.4, 3])
    if c1.button("Cek Risiko Sekarang →", type="primary", use_container_width=True):
        st.session_state.page = "Prediksi Risiko"
        st.rerun()
    if c2.button("Lihat Eksplorasi Data", use_container_width=True):
        st.session_state.page = "Eksplorasi Data"
        st.rerun()

    st.subheader("Ringkasan Dataset Klinis")
    summary = cached_eda_summary()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Pasien Bersih", f"{summary['total_patients']:,}".replace(",", "."))
    k2.metric("Kasus Stroke", f"{summary['stroke_count']} ({summary['stroke_percent']}%)")
    k3.metric("Rata-rata Usia", f"{summary['avg_age']} th")
    k4.metric("Rata-rata Glukosa", f"{summary['avg_glucose']} mg/dL")
    k5.metric("Rata-rata BMI", f"{summary['avg_bmi']} kg/m²")

    w1, w2, w3 = st.columns(3)
    with w1:
        with st.container(border=True):
            st.caption("01 · EKSPLORASI DATA")
            st.markdown("**Pola Faktor Risiko**")
            st.write("Filter usia, jenis kelamin, hipertensi, dan merokok untuk melihat laju stroke nyata.")
            if st.button("Buka Eksplorasi Data →", key="ov_eda"):
                st.session_state.page = "Eksplorasi Data"
                st.rerun()
    with w2:
        with st.container(border=True):
            st.caption("02 · EVALUASI MODEL")
            st.markdown("**KNN, Random Forest & XGBoost**")
            st.write("Bandingkan ROC-AUC, PR-AUC, Recall, F1, kalibrasi, serta interpretasi SHAP.")
            if st.button("Lihat Performa Model →", key="ov_mod"):
                st.session_state.page = "Performa Model"
                st.rerun()
    with w3:
        with st.container(border=True):
            st.caption("03 · PREDIKSI & ASISTEN AI")
            st.markdown("**Estimasi Risiko & What-If**")
            st.write("Hitung persentase risiko 0–100% dan tanyakan simulasi ke StrokeSight Assistant.")
            if st.button("Mulai Prediksi →", key="ov_pred"):
                st.session_state.page = "Prediksi Risiko"
                st.rerun()


def render_eda() -> None:
    st.title("Eksplorasi Data")
    st.caption("Pahami pola data pasien di balik prediksi.")

    with st.expander("Filter Interaktif Dataset", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        age_range = f1.slider("Rentang Usia (tahun)", 0, 85, (0, 85))
        gender_opt = f2.selectbox(
            "Jenis Kelamin",
            ["all", "Male", "Female"],
            format_func=lambda x: {"all": "Semua", "Male": "Laki-laki", "Female": "Perempuan"}[x],
        )
        hyp_opt = f3.selectbox(
            "Hipertensi",
            ["all", 1, 0],
            format_func=lambda x: {"all": "Semua", 1: "Hipertensi (Ya)", 0: "Tidak Hipertensi"}[x],
        )
        smoke_opt = f4.selectbox(
            "Status Merokok",
            ["all", "never smoked", "formerly smoked", "smokes", "Unknown"],
            format_func=lambda x: {
                "all": "Semua",
                "never smoked": "Tidak Pernah Merokok",
                "formerly smoked": "Mantan Perokok",
                "smokes": "Perokok Aktif",
                "Unknown": "Tidak Diketahui",
            }[x],
        )

    dist = get_eda_distributions(
        age_min=age_range[0],
        age_max=age_range[1],
        gender=gender_opt,
        hypertension=None if hyp_opt == "all" else int(hyp_opt),
        smoking_status=smoke_opt,
    )
    st.caption(
        f"Data terfilter: **{dist['filtered_total']:,}** pasien · "
        f"Kasus stroke: **{dist['stroke_count']} ({dist['stroke_percent']}%)**"
    )

    c_left, c_right = st.columns([2, 3])
    with c_left:
        st.subheader("Distribusi Target")
        fig_pie = px.pie(
            dist["target_distribution"],
            names="name",
            values="value",
            hole=0.55,
            color="name",
            color_discrete_map={"Tidak Stroke (0)": "#94a3b8", "Stroke (1)": "#e11d48"},
        )
        fig_pie.update_layout(height=320, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_right:
        cat_col = st.selectbox(
            "Tingkat Stroke per Kategori",
            ["hypertension", "heart_disease", "smoking_status", "ever_married", "work_type", "gender", "Residence_type"],
        )
        cat_df = pd.DataFrame(dist["categorical_rates"][cat_col])
        fig_cat = px.bar(
            cat_df,
            x="label",
            y="stroke_rate",
            text="stroke_rate",
            labels={"label": "Kategori", "stroke_rate": "Tingkat Stroke (%)"},
            color_discrete_sequence=["#0d9488"],
        )
        fig_cat.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_cat.update_layout(height=320, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("Distribusi Fitur Numerik (Stroke vs Non-Stroke)")
    h1, h2, h3 = st.columns(3)
    for col_ui, key, title in [
        (h1, "age", "Usia (tahun)"),
        (h2, "avg_glucose_level", "Kadar Glukosa (mg/dL)"),
        (h3, "bmi", "BMI (kg/m²)"),
    ]:
        hdf = pd.DataFrame(dist["histograms"][key])
        if not hdf.empty:
            fig_h = go.Figure()
            fig_h.add_bar(name="Non-Stroke", x=hdf["bin"], y=hdf["non_stroke"], marker_color="#94a3b8")
            fig_h.add_bar(name="Stroke", x=hdf["bin"], y=hdf["stroke"], marker_color="#e11d48")
            fig_h.update_layout(
                title=title,
                barmode="stack",
                height=300,
                margin=dict(t=40, b=20, l=10, r=10),
                legend=dict(orientation="h", y=-0.2),
            )
            col_ui.plotly_chart(fig_h, use_container_width=True)

    if dist["correlation_matrix"]:
        st.subheader("Heatmap Korelasi Fitur Numerik & Biner")
        rows = dist["correlation_matrix"]
        labels = [r["row"] for r in rows]
        z_vals = [[r["values"][c] for c in labels] for r in rows]
        fig_corr = px.imshow(
            z_vals,
            x=labels,
            y=labels,
            text_auto=".2f",
            color_continuous_scale="Teal",
            zmin=-0.2,
            zmax=1.0,
        )
        fig_corr.update_layout(height=380, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_corr, use_container_width=True)


def render_models() -> None:
    st.title("Performa Model")
    st.caption("Bandingkan akurasi dan keandalan tiga model machine learning.")

    data = cached_model_metrics()
    models = data["models"]
    best_key = data["best_model"]
    st.success(f"Model Terbaik Otomatis: **{models[best_key]['name']}** — {data['best_model_reason']}")

    use_opt = st.toggle("Tampilkan metrik pada Threshold Optimal F1", value=True)
    rows = []
    for k in ("knn", "rf", "xgb"):
        m = models[k]
        base = m["metrics"]
        act = m["optimal_threshold_metrics"] if use_opt else base
        rows.append(
            {
                "Model": f"{m['name']}{' (Terbaik)' if k == best_key else ''}",
                "ROC-AUC": base["roc_auc"],
                "PR-AUC": base["pr_auc"],
                "Recall": act["recall"],
                "Precision": act["precision"],
                "F1-Score": act["f1"],
                "Accuracy": act["accuracy"],
                "Brier Score": base["brier_score"],
                "Kalibrasi": m["calibration_method"],
                "Threshold": act["threshold"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    colors = {"knn": "#64748b", "rf": "#0284c7", "xgb": "#0d9488"}

    with c1:
        st.subheader("Kurva ROC Gabungan")
        fig_roc = go.Figure()
        fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94a3b8"))
        for k in ("knn", "rf", "xgb"):
            pts = models[k]["roc_curve"]
            fig_roc.add_scatter(
                x=[p["x"] for p in pts],
                y=[p["y"] for p in pts],
                mode="lines",
                name=f"{models[k]['name']} ({models[k]['metrics']['roc_auc']})",
                line=dict(color=colors[k], width=3 if k == best_key else 2),
            )
        fig_roc.update_layout(height=340, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        st.subheader("Kurva Precision-Recall")
        fig_pr = go.Figure()
        for k in ("knn", "rf", "xgb"):
            pts = models[k]["pr_curve"]
            fig_pr.add_scatter(
                x=[p["x"] for p in pts],
                y=[p["y"] for p in pts],
                mode="lines",
                name=f"{models[k]['name']} (AP={models[k]['metrics']['pr_auc']})",
                line=dict(color=colors[k], width=3 if k == best_key else 2),
            )
        fig_pr.update_layout(height=340, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig_pr, use_container_width=True)

    st.subheader("Confusion Matrix Per Model")
    cm_cols = st.columns(3)
    for col_cm, k in zip(cm_cols, ("knn", "rf", "xgb")):
        m = models[k]
        mat = m["optimal_threshold_metrics"]["confusion_matrix"] if use_opt else m["confusion_matrix"]
        [[tn, fp], [fn, tp]] = mat
        with col_cm:
            with st.container(border=True):
                st.markdown(f"**{m['name']}** {'🏆' if k == best_key else ''}")
                r1a, r1b = st.columns(2)
                r1a.metric("TN", tn)
                r1b.metric("FP", fp)
                r2a, r2b = st.columns(2)
                r2a.metric("FN", fn)
                r2b.metric("TP", tp)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Feature Importance & SHAP")
        imp_src = st.selectbox(
            "Sumber",
            ["shap", "xgb", "rf"],
            format_func=lambda x: {
                "shap": "SHAP Values (XGBoost)",
                "xgb": "Feature Importance (XGBoost)",
                "rf": "Feature Importance (Random Forest)",
            }[x],
        )
        imp_list = data["shap_xgb"]["aggregated"] if imp_src == "shap" else data["feature_importance"][imp_src]
        imp_df = pd.DataFrame(imp_list).iloc[::-1]
        fig_imp = px.bar(imp_df, x="importance_percent", y="label", orientation="h", color_discrete_sequence=["#0d9488"])
        fig_imp.update_layout(height=340, xaxis_title="Kontribusi (%)", yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)

    with c4:
        st.subheader("Strategi Penanganan Imbalance (5-Fold CV)")
        imb_rows = data.get("imbalance_comparison", {}).get("results", [])
        if imb_rows:
            st.dataframe(pd.DataFrame(imb_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Menggunakan parameter terbaik langsung.")


def render_predict() -> None:
    st.title("Prediksi Risiko")
    st.caption("Masukkan data medis dan gaya hidup untuk memperkirakan risiko stroke.")

    p1, p2, p3, p4 = st.columns([1.3, 1.3, 1.3, 1])
    for col_btn, preset_name in [
        (p1, "Dewasa Muda Sehat"),
        (p2, "Paruh Baya Risiko Sedang"),
        (p3, "Lansia Risiko Tinggi"),
    ]:
        if col_btn.button(f"Preset: {preset_name}", use_container_width=True):
            st.session_state.form_data = dict(SAMPLE_PRESETS[preset_name])
            st.session_state.form_version += 1
            st.rerun()
    if p4.button("Reset", use_container_width=True):
        st.session_state.form_data = dict(DEFAULT_FORM)
        st.session_state.last_prediction = None
        st.session_state.form_version += 1
        st.rerun()

    col_form, col_result = st.columns([1.25, 1], gap="large")
    fd = st.session_state.form_data
    v = st.session_state.form_version

    with col_form:
        with st.container(border=True):
            st.subheader("A. Data Demografis")
            c1, c2 = st.columns(2)
            gender_opts = ["Male", "Female"]
            fd["gender"] = c1.radio(
                "Jenis Kelamin",
                gender_opts,
                index=gender_opts.index(fd["gender"]) if fd["gender"] in gender_opts else 0,
                format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan",
                help=f"{FIELD_INFO['gender']['description']} {FIELD_INFO['gender']['criteria']}",
                horizontal=True,
                key=f"w_gender_{v}",
            )
            married_opts = ["Yes", "No"]
            fd["ever_married"] = c2.radio(
                "Status Pernikahan",
                married_opts,
                index=married_opts.index(fd["ever_married"]) if fd["ever_married"] in married_opts else 0,
                format_func=lambda x: "Pernah/Sedang Menikah" if x == "Yes" else "Belum Pernah Menikah",
                help=f"{FIELD_INFO['ever_married']['description']} {FIELD_INFO['ever_married']['criteria']}",
                horizontal=True,
                key=f"w_married_{v}",
            )

            fd["age"] = st.slider(
                "Usia (Tahun)",
                min_value=1,
                max_value=100,
                value=int(float(fd.get("age", 35))),
                help=f"{FIELD_INFO['age']['description']} {FIELD_INFO['age']['criteria']}",
                key=f"w_age_{v}",
            )
            c3, c4 = st.columns(2)
            res_opts = ["Urban", "Rural"]
            fd["Residence_type"] = c3.radio(
                "Tipe Tempat Tinggal",
                res_opts,
                index=res_opts.index(fd["Residence_type"]) if fd["Residence_type"] in res_opts else 0,
                format_func=lambda x: "Perkotaan" if x == "Urban" else "Pedesaan",
                help=FIELD_INFO["Residence_type"]["description"],
                horizontal=True,
                key=f"w_res_{v}",
            )
            work_opts = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            work_labels = {
                "Private": "Swasta (Private)",
                "Self-employed": "Wiraswasta (Self-employed)",
                "Govt_job": "Pegawai Pemerintah (Govt_job)",
                "children": "Anak-anak (children)",
                "Never_worked": "Belum Pernah Bekerja (Never_worked)",
            }
            fd["work_type"] = c4.selectbox(
                "Jenis Pekerjaan",
                work_opts,
                index=work_opts.index(fd["work_type"]) if fd["work_type"] in work_opts else 0,
                format_func=lambda x: work_labels[x],
                help=FIELD_INFO["work_type"]["criteria"],
                key=f"w_work_{v}",
            )

        with st.container(border=True):
            st.subheader("B. Rekam Medis")
            m1, m2 = st.columns(2)
            fd["hypertension"] = m1.radio(
                "Hipertensi",
                [0, 1],
                index=[0, 1].index(int(fd.get("hypertension", 0))),
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                help=f"{FIELD_INFO['hypertension']['description']} Kriteria: {FIELD_INFO['hypertension']['criteria']}",
                horizontal=True,
                key=f"w_hyp_{v}",
            )
            fd["heart_disease"] = m2.radio(
                "Penyakit Jantung",
                [0, 1],
                index=[0, 1].index(int(fd.get("heart_disease", 0))),
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                help=f"{FIELD_INFO['heart_disease']['description']} {FIELD_INFO['heart_disease']['criteria']}",
                horizontal=True,
                key=f"w_heart_{v}",
            )

            fd["avg_glucose_level"] = st.number_input(
                "Rata-rata Kadar Glukosa Darah (mg/dL)",
                min_value=50.0,
                max_value=300.0,
                value=float(fd.get("avg_glucose_level", 90.0)),
                step=0.5,
                help=FIELD_INFO["avg_glucose_level"]["criteria"],
                key=f"w_gluc_{v}",
            )
            g_label, g_color = glucose_status(fd["avg_glucose_level"])
            st.markdown(f"Status glukosa: :{g_color}[**{g_label}**]")

            with st.expander("Kalkulator BMI Otomatis (Tinggi & Berat Badan)"):
                b1, b2, b3 = st.columns([1, 1, 1])
                tinggi = b1.number_input("Tinggi (cm)", min_value=80.0, max_value=240.0, value=165.0)
                berat = b2.number_input("Berat (kg)", min_value=20.0, max_value=250.0, value=62.0)
                if b3.button("Terapkan BMI", use_container_width=True):
                    calc_bmi = round(berat / ((tinggi / 100.0) ** 2), 1)
                    fd["bmi"] = max(10.0, min(70.0, calc_bmi))
                    st.session_state.form_version += 1
                    st.rerun()

            fd["bmi"] = st.number_input(
                "Indeks Massa Tubuh / BMI (kg/m²)",
                min_value=10.0,
                max_value=70.0,
                value=float(fd.get("bmi", 22.0)),
                step=0.1,
                help=FIELD_INFO["bmi"]["criteria"],
                key=f"w_bmi_{v}",
            )
            b_label, b_color = bmi_status(fd["bmi"])
            st.markdown(f"Status BMI: :{b_color}[**{b_label}**]")

        with st.container(border=True):
            st.subheader("C. Gaya Hidup")
            smoke_opts = ["never smoked", "formerly smoked", "smokes", "Unknown"]
            smoke_labels = {
                "never smoked": "Tidak Pernah Merokok",
                "formerly smoked": "Mantan Perokok",
                "smokes": "Perokok Aktif",
                "Unknown": "Tidak Diketahui",
            }
            fd["smoking_status"] = st.selectbox(
                "Status Merokok",
                smoke_opts,
                index=smoke_opts.index(fd["smoking_status"]) if fd["smoking_status"] in smoke_opts else 0,
                format_func=lambda x: smoke_labels[x],
                help=f"{FIELD_INFO['smoking_status']['description']} {FIELD_INFO['smoking_status']['criteria']}",
                key=f"w_smoke_{v}",
            )

        best_key = cached_model_metrics().get("best_model", "rf")
        model_choice = st.selectbox(
            "Pilih Model Prediksi",
            ["all", "xgb", "rf", "knn"],
            format_func=lambda x: {
                "all": f"Bandingkan Semua (Utama: {best_key.upper()})",
                "xgb": "XGBoost",
                "rf": "Random Forest",
                "knn": "K-Nearest Neighbors (KNN)",
            }[x],
        )

        if st.button("Hitung Risiko", type="primary", use_container_width=True):
            try:
                with st.spinner("Menghitung estimasi risiko & faktor SHAP..."):
                    payload = {
                        "gender": fd["gender"],
                        "age": float(fd["age"]),
                        "hypertension": int(fd["hypertension"]),
                        "heart_disease": int(fd["heart_disease"]),
                        "ever_married": fd["ever_married"],
                        "work_type": fd["work_type"],
                        "Residence_type": fd["Residence_type"],
                        "avg_glucose_level": float(fd["avg_glucose_level"]),
                        "bmi": float(fd["bmi"]),
                        "smoking_status": fd["smoking_status"],
                    }
                    st.session_state.last_prediction = predict_stroke_risk(
                        payload, model_choice=model_choice
                    )
            except Exception as exc:
                st.error(f"Gagal menghitung prediksi: {exc}")

        with st.expander("Panduan Pengisian & Ringkasan Kriteria"):
            for info in FIELD_INFO.values():
                st.markdown(
                    f"**{info['label']}** — {info['description']} *(Kriteria: {info.get('criteria') or info.get('range')})*"
                )

    with col_result:
        with st.container(border=True):
            st.subheader("Hasil Estimasi Risiko")
            pred = st.session_state.last_prediction
            if not pred:
                st.info("Isi formulir di sebelah kiri lalu klik **Hitung Risiko**.")
            else:
                pct = pred["risk_percent"]
                lvl = pred["risk_level"]
                bar_color = "#e11d48" if lvl == "Tinggi" else ("#d97706" if lvl == "Sedang" else "#059669")

                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=pct,
                        number={"suffix": "%", "font": {"size": 38}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": bar_color},
                            "steps": [
                                {"range": [0, 5], "color": "rgba(5,150,105,0.12)"},
                                {"range": [5, 20], "color": "rgba(217,119,6,0.12)"},
                                {"range": [20, 100], "color": "rgba(225,29,72,0.12)"},
                            ],
                        },
                    )
                )
                fig_gauge.update_layout(height=230, margin=dict(t=20, b=10, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

                lvl_badge_color = "red" if lvl == "Tinggi" else ("orange" if lvl == "Sedang" else "green")
                st.markdown(
                    f"**Level Risiko:** :{lvl_badge_color}[**Risiko {lvl}**] · Model: `{pred['model_name']}`"
                )

                comp_df = pd.DataFrame(
                    [
                        {"Model": "KNN", "Risiko (%)": pred["all_models"]["knn"]},
                        {"Model": "Random Forest", "Risiko (%)": pred["all_models"]["rf"]},
                        {"Model": "XGBoost", "Risiko (%)": pred["all_models"]["xgb"]},
                    ]
                )
                fig_cmp = px.bar(
                    comp_df,
                    x="Risiko (%)",
                    y="Model",
                    orientation="h",
                    range_x=[0, 100],
                    color_discrete_sequence=["#0d9488"],
                )
                fig_cmp.update_layout(height=180, margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig_cmp, use_container_width=True)

                st.markdown("**Faktor yang Paling Berpengaruh (SHAP):**")
                for fac in pred["top_factors"]:
                    tag = "Meningkatkan" if fac["direction"] == "meningkatkan" else "Menekan"
                    st.markdown(f"- **{fac['label']}** (*{tag} risiko*): {fac['explanation']}")

                if st.button("💬 Tanya Asisten tentang hasil ini", use_container_width=True):
                    st.session_state.pending_chat_prompt = (
                        "Jelaskan hasil prediksi saya saat ini dan faktor apa yang paling berpengaruh."
                    )
                    st.session_state.chat_open = True
                    st.rerun()

                st.warning(
                    "Hasil ini bukan diagnosis medis, hanya alat bantu edukasi dan penelitian. Konsultasikan dengan tenaga medis."
                )


def _run_async_safe(coro):
    """Menjalankan coroutine dengan aman meski event loop Tornado Streamlit sedang aktif."""
    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _run_chat_turn(user_message: str) -> tuple[str, list]:
    """Menjalankan satu giliran chat (safety override + LLM tool calling atau fallback)."""
    safety = _detect_safety_override(user_message)
    if safety:
        return safety, []

    history_items = [
        ChatMessageItem(role=m["role"], content=m["content"])
        for m in st.session_state.chat_history[-10:]
        if m.get("content")
    ]
    req = ChatRequest(
        message=user_message,
        history=history_items,
        context=ChatContext(
            current_page=st.session_state.page.lower(),
            form_data=st.session_state.form_data,
            last_prediction=st.session_state.last_prediction,
        ),
    )

    api_key = os.getenv("LLM_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model_name = os.getenv("LLM_MODEL", "").strip() or (
        "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    )
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None

    if api_key:
        try:
            if provider == "gemini":
                return _run_async_safe(_call_gemini_with_tools(req, api_key, model_name))
            return _run_async_safe(
                _call_openai_with_tools(req, api_key, model_name, base_url=base_url)
            )
        except Exception as exc:
            return f"Terjadi kendala saat menghubungi layanan LLM: {exc}", []

    return _run_fallback_assistant(req)


def render_chatbot_panel() -> None:
    """Panel chatbot StrokeSight Assistant yang tampil di semua halaman saat dibuka."""
    with st.container(border=True):
        h_left, h_clear, h_close = st.columns([3, 1, 0.9])
        h_left.markdown("#### 💬 StrokeSight Assistant")
        if h_clear.button("Hapus", key="chat_clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        if h_close.button("Tutup", key="chat_close", use_container_width=True):
            st.session_state.chat_open = False
            st.rerun()

        has_key = bool(os.getenv("LLM_API_KEY", "").strip())
        st.caption(
            f"Status: **Online** · {'AI LLM Aktif' if has_key else 'Mode FAQ/Aturan'}"
        )

        # Chip saran kontekstual
        chip_cols = st.columns(2)
        chips = [
            "Jelaskan hasil prediksi saya",
            "Bagaimana jika saya berhenti merokok?",
            "Berapa persen perokok stroke?",
            "Apa itu SHAP?",
        ]
        clicked_chip = None
        for idx, text in enumerate(chips):
            if chip_cols[idx % 2].button(text, key=f"chip_{idx}", use_container_width=True):
                clicked_chip = text

        chat_box = st.container(height=380)
        with chat_box:
            if not st.session_state.chat_history:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Halo! Saya **StrokeSight Assistant**. Tanya saya tentang hasil prediksi, "
                        "simulasi *what-if*, pengisian formulir otomatis, atau data & model."
                    )
            for m_idx, msg in enumerate(st.session_state.chat_history):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    for a_idx, act in enumerate(msg.get("actions", [])):
                        if act["type"] == "show_whatif" and act.get("payload"):
                            w = act["payload"]
                            wdf = pd.DataFrame(
                                [
                                    {"Kondisi": "Sebelum", "Risiko (%)": w["before_risk_percent"]},
                                    {"Kondisi": "Sesudah", "Risiko (%)": w["after_risk_percent"]},
                                ]
                            )
                            st.plotly_chart(
                                px.bar(wdf, x="Kondisi", y="Risiko (%)", color_discrete_sequence=["#0d9488"]),
                                use_container_width=True,
                                key=f"wi_chart_{m_idx}_{a_idx}",
                            )
                        elif act["type"] == "fill_form" and act.get("payload", {}).get("patient_data"):
                            if st.button("Buka Formulir & Hitung Risiko", key=f"nav_fill_{m_idx}_{a_idx}"):
                                st.session_state.page = "Prediksi Risiko"
                                st.rerun()

        with st.form("chat_panel_form", clear_on_submit=True):
            in_col, send_col = st.columns([4, 1.2])
            user_text = in_col.text_input(
                "Pesan",
                placeholder="Tanya hasil, what-if, atau isi formulir...",
                label_visibility="collapsed",
            )
            submitted = send_col.form_submit_button("Kirim", type="primary", use_container_width=True)

        active_prompt = st.session_state.pending_chat_prompt or clicked_chip or (user_text if submitted else "")
        if st.session_state.pending_chat_prompt:
            st.session_state.pending_chat_prompt = ""

        if active_prompt and active_prompt.strip():
            st.session_state.chat_history.append({"role": "user", "content": active_prompt.strip()})
            reply, actions = _run_chat_turn(active_prompt.strip())
            for act in actions:
                if act["type"] == "fill_form" and act.get("payload", {}).get("patient_data"):
                    st.session_state.form_data.update(act["payload"]["patient_data"])
                    st.session_state.form_version += 1
                elif act["type"] == "navigate" and act.get("payload", {}).get("page"):
                    target = PAGE_KEY_TO_NAV.get(act["payload"]["page"])
                    if target:
                        st.session_state.page = target
            st.session_state.chat_history.append(
                {"role": "assistant", "content": reply, "actions": actions}
            )
            st.rerun()

        st.caption("Asisten AI bukan pengganti tenaga medis.")


def render_about() -> None:
    st.title("Tentang")
    st.caption("Metodologi penelitian, sumber dataset, dan batasan penggunaan klinis.")
    st.info(f"**Judul Penelitian:** {RESEARCH_TITLE}")
    st.markdown(
        """
        ### Metodologi & Evaluasi
        - **Dataset:** `healthcare-dataset-stroke-data.csv` (5.110 baris, dibersihkan menjadi 5.109 pasien dengan 249 kasus stroke / ~4,87%).
        - **Anti Data Leakage:** Split 80/20 *stratified* (`random_state=42`) sebelum imputasi median BMI, `StandardScaler`, `OneHotEncoder`, dan `SMOTE`.
        - **Mengapa Accuracy Bukan Metrik Utama?** Pada data sangat tidak seimbang (~95,1% negatif), menebak semua negatif memberi accuracy ~95,1% namun Recall 0%. Evaluasi memprioritaskan **ROC-AUC, PR-AUC, Recall, dan F1-Score**.
        - **Kalibrasi & Interpretabilitas:** Probabilitas dikalibrasi dengan `CalibratedClassifierCV` dan faktor risiko dijelaskan menggunakan TreeSHAP XGBoost.

        ### Keterbatasan & Disclaimer
        Dataset publik tidak memuat tekanan darah aktual, kolesterol, atau riwayat keluarga. Hasil hanya untuk **edukasi dan penelitian**, bukan diagnosis medis.
        """
    )


def main() -> None:
    init_state()
    with st.sidebar:
        st.markdown("## 🩺 Stroke**Sight**")
        st.caption("Prediksi Risiko Stroke Berbasis Machine Learning")
        selected = st.radio(
            "Navigasi",
            NAV_OPTIONS,
            index=NAV_OPTIONS.index(st.session_state.page),
            label_visibility="collapsed",
        )
        if selected != st.session_state.page:
            st.session_state.page = selected
            st.rerun()

        st.divider()
        btn_label = "Tutup StrokeSight Assistant" if st.session_state.chat_open else "💬 Buka StrokeSight Assistant"
        if st.button(btn_label, use_container_width=True, type="primary" if not st.session_state.chat_open else "secondary"):
            st.session_state.chat_open = not st.session_state.chat_open
            st.rerun()

        st.divider()
        st.caption("StrokeSight · KNN, Random Forest & XGBoost\n\n**Bukan alat diagnosis medis.**")

    # Baris Header Atas: Tombol Chatbot di kanan atas di SEMUA halaman
    _, top_chat_col = st.columns([4.2, 1.3])
    if top_chat_col.button(
        "💬 Tutup Asisten" if st.session_state.chat_open else "💬 StrokeSight Assistant",
        key="top_chat_toggle",
        use_container_width=True,
    ):
        st.session_state.chat_open = not st.session_state.chat_open
        st.rerun()

    if st.session_state.chat_open:
        main_col, chat_col = st.columns([1.85, 1], gap="large")
    else:
        main_col = st.container()
        chat_col = None

    with main_col:
        page = st.session_state.page
        if page == "Overview":
            render_overview()
        elif page == "Eksplorasi Data":
            render_eda()
        elif page == "Performa Model":
            render_models()
        elif page == "Prediksi Risiko":
            render_predict()
        else:
            render_about()

    if chat_col is not None:
        with chat_col:
            render_chatbot_panel()


if __name__ == "__main__":
    main()
