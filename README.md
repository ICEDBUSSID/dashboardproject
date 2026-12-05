# StrokeSight — Prediksi Risiko Stroke Berbasis Machine Learning

Dashboard web interaktif untuk proyek **"Prediksi Risiko Stroke Berdasarkan Rekam Medis dan Gaya Hidup Menggunakan K-Nearest Neighbors, Random Forest, dan XGBoost"**.

## Fitur Utama
1. **Overview**: Ringkasan KPI dataset (5.109 pasien bersih dari 5.110 baris) dan navigasi cepat.
2. **Eksplorasi Data (EDA)**: Filter interaktif usia, jenis kelamin, hipertensi, dan kebiasaan merokok; distribusi target imbalanced; histogram usia, glukosa, dan BMI; tingkat stroke per kategori; serta heatmap korelasi.
3. **Performa Model**: Perbandingan **K-Nearest Neighbors (KNN)**, **Random Forest**, dan **XGBoost** menggunakan ROC-AUC, PR-AUC, Recall, Precision, F1-Score, kurva ROC, Precision-Recall, Confusion Matrix, kurva kalibrasi (`CalibratedClassifierCV`), Feature Importance, dan nilai **SHAP**.
4. **Prediksi Risiko**: Form 3 bagian (Demografis, Rekam Medis, Gaya Hidup) dengan tooltip kriteria di tiap field, kalkulator BMI otomatis, badge status glukosa/BMI realtime, 3 preset data contoh, gauge animasi 0–100%, perbandingan 3 model, dan faktor pengaruh SHAP lokal.
5. **StrokeSight Assistant (Chatbot)**: Asisten AI melayang di seluruh halaman dengan streaming SSE dan *function calling* untuk menjelaskan hasil prediksi, simulasi *what-if*, mengisi formulir dari kalimat bebas, menjawab pertanyaan data/model dengan angka nyata, edukasi FAST, protokol darurat medis (112/119), serta mode fallback FAQ tanpa API key.

## Alasan Pemilihan Tech Stack (FastAPI + React Vite vs Streamlit)
Proyek ini memilih arsitektur **FastAPI + React (Vite) + Tailwind CSS + Recharts** dibandingkan Streamlit karena:
- Memungkinkan kontrol penuh atas tata letak responsif (sidebar ramping, panel hasil *sticky* 2 kolom, mode gelap konsisten).
- Mendukung *streaming* Server-Sent Events (SSE) dan eksekusi aksi UI terstruktur (*auto-fill form* dan navigasi otomatis dari tool chatbot) tanpa memuat ulang seluruh skrip halaman.
- Pemisahan API backend dan SPA frontend memudahkan validasi ketat Pydantic, *rate limiting* per IP, dan skalabilitas produksi.

## Mengapa Accuracy Bukan Metrik Utama?
Dataset stroke ini sangat tidak seimbang (**~4,87% positif stroke**, 249 dari 5.109 pasien). Model naif yang menebak seluruh pasien sebagai "Tidak Stroke" tetap memperoleh *accuracy* ~95,1% namun memiliki **Recall 0%** (gagal mendeteksi pasien berisiko). Oleh karena itu evaluasi utama menggunakan **ROC-AUC**, **PR-AUC**, **Recall**, dan **F1-Score** pada kelas positif, disertai penanganan *imbalance* khusus di data latih (*SMOTE*, `class_weight="balanced"`, dan `scale_pos_weight`) setelah split 80/20 *stratified* agar bebas *data leakage*.

## Struktur Proyek
```text
project/
├─ run.py                                  # Peluncur satu perintah (training + backend + frontend)
├─ data/healthcare-dataset-stroke-data.csv
├─ notebooks/
│  ├─ 01_eda.ipynb
│  └─ 02_modeling.ipynb
├─ src/
│  ├─ preprocess.py
│  ├─ evaluate.py
│  └─ train.py
├─ models/                                 # Artefak model .joblib dan metrics.json
├─ backend/
│  ├─ main.py
│  ├─ schemas.py
│  ├─ services/
│  └─ chatbot/
├─ frontend/
│  └─ src/
├─ .env.example
├─ requirements.txt
└─ README.md
```

## Instalasi & Menjalankan Aplikasi

### 1. Siapkan Environment Python
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Konfigurasi Chatbot LLM (Opsional)
Salin `.env.example` menjadi `.env`:
```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```
Isi `LLM_PROVIDER` (`gemini` atau `openai`), `LLM_API_KEY`, dan `LLM_MODEL`.
> Jika `LLM_API_KEY` dibiarkan kosong, chatbot tetap berjalan dalam **mode fallback berbasis aturan/FAQ** sehingga seluruh fitur dasar tetap dapat diuji.

### 3. Training Model (Opsional, Otomatis Saat `run.py`)
```bash
python src/train.py
```

### 4. Jalankan Seluruh Aplikasi dengan Satu Perintah
```bash
python run.py
```
`run.py` akan otomatis memeriksa model di `/models` (melatih jika belum ada), memasang `node_modules` di `/frontend` jika belum ada, lalu menyalakan:
- **Backend API**: `http://127.0.0.1:8000/docs`
- **Frontend Dashboard**: `http://localhost:5173`

Tekan `Ctrl+C` di terminal untuk menghentikan kedua server dengan rapi.

### Alternatif: Jalankan via Streamlit
Jika ingin menjalankan antarmuka versi Streamlit (memakai ulang model dan layanan Python yang sama tanpa Node.js):
```bash
streamlit run streamlit_app.py
```

## Disclaimer
Aplikasi ini dibuat untuk keperluan **edukasi dan penelitian akademis**. Hasil estimasi risiko bukan merupakan diagnosis medis dan tidak menggantikan konsultasi dengan dokter atau tenaga medis profesional.
