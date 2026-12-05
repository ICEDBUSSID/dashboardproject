import React from "react";
import { AlertTriangle, BookOpen, Database, ShieldCheck } from "lucide-react";
import { BRAND_CONFIG } from "../config/brand";
import { Badge, Card, CardContent, CardHeader, CardTitle } from "../components/ui";

export function AboutPage() {
  return (
    <div className="page-enter space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
          Tentang
        </h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Metodologi penelitian, sumber dataset, dan batasan penggunaan klinis.
        </p>
      </div>

      {/* Judul Lengkap Penelitian */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-teal-600 dark:text-teal-400" />
            <CardTitle>Judul Lengkap Penelitian</CardTitle>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="rounded-xl bg-slate-50 p-4 text-base font-semibold leading-relaxed text-slate-900 dark:bg-slate-800/70 dark:text-white">
            “{BRAND_CONFIG.researchTitle}”
          </p>
          <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            Dashboard <strong>{BRAND_CONFIG.name}</strong> dibangun sebagai implementasi
            end-to-end dari pipeline pembelajaran mesin terkalibrasi, mulai dari eksplorasi
            data, penanganan kelas tidak seimbang tanpa <em>data leakage</em>, hingga
            antarmuka prediksi interaktif dan asisten AI edukasi.
          </p>
        </CardContent>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-teal-600 dark:text-teal-400" />
              <CardTitle>Sumber & Karakteristik Dataset</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            <p>
              Dataset berasal dari <code>healthcare-dataset-stroke-data.csv</code> (5.110
              baris, 12 kolom). Setelah membuang kolom <code>id</code> dan 1 baris dengan
              kategori <code>gender = Other</code>, tersisa <strong>5.109 pasien</strong>.
            </p>
            <ul className="list-disc space-y-1 pl-5">
              <li>
                <strong>Target sangat imbalanced:</strong> 249 kasus stroke (~4,87%) dan
                4.860 non-stroke (~95,13%).
              </li>
              <li>
                <strong>Missing value BMI:</strong> 201 nilai kosong diimputasi menggunakan{" "}
                <em>median</em> yang di-fit hanya pada data latih.
              </li>
              <li>
                <strong>Preprocessing Pipeline:</strong> <code>StandardScaler</code> untuk
                fitur numerik (wajib untuk KNN) dan <code>OneHotEncoder</code> untuk fitur
                kategorikal dalam satu <code>ColumnTransformer</code>.
              </li>
            </ul>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-teal-600 dark:text-teal-400" />
              <CardTitle>Metodologi Modeling & Evaluasi</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            <ul className="list-disc space-y-1.5 pl-5">
              <li>
                <strong>Split 80/20 Stratified:</strong> Pemisahan dilakukan terlebih
                dahulu dengan <code>random_state=42</code> sebelum imputasi, scaling, dan
                resampling SMOTE agar bebas <em>data leakage</em>.
              </li>
              <li>
                <strong>Penanganan Imbalance:</strong> Membandingkan baseline,{" "}
                <strong>SMOTE</strong> pada data train, dan{" "}
                <code>class_weight</code> / <code>scale_pos_weight</code> menggunakan
                Stratified 5-Fold CV.
              </li>
              <li>
                <strong>Mengapa Accuracy Bukan Metrik Utama?</strong> Karena 95,1% data
                adalah non-stroke, model yang selalu menebak “0” mendapat accuracy 95,1%
                tetapi gagal mendeteksi pasien stroke (Recall 0%). Karena itu digunakan{" "}
                <strong>ROC-AUC, PR-AUC, Recall, dan F1</strong>.
              </li>
              <li>
                <strong>Kalibrasi & SHAP:</strong> Probabilitas dikalibrasi dengan{" "}
                <code>CalibratedClassifierCV</code> agar persentase risiko realistis, lalu
                dijelaskan per pasien menggunakan nilai SHAP XGBoost.
              </li>
            </ul>
          </CardContent>
        </Card>
      </div>

      {/* Keterbatasan Model */}
      <Card className="border-amber-200/80 dark:border-amber-900/60">
        <CardHeader>
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400" />
            <CardTitle>Keterbatasan Model & Disclaimer Medis</CardTitle>
          </div>
        </CardHeader>
        <CardContent className="space-y-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          <div className="flex flex-wrap gap-2 pb-1">
            <Badge tone="yellow">Hanya untuk Edukasi & Penelitian</Badge>
            <Badge tone="neutral">Bukan Diagnosis Klinis</Badge>
          </div>
          <p>
            1. Dataset publik tidak memuat informasi klinis penting lain seperti tekanan
            darah sistolik/diastolik aktual, profil kolesterol (LDL/HDL), riwayat
            keluarga, konsumsi obat rutin, maupun aktivitas fisik terukur.
          </p>
          <p>
            2. Kategori <code>smoking_status = Unknown</code> berjumlah cukup besar di
            dataset asli sehingga interpretasi kebiasaan merokok memiliki keterbatasan.
          </p>
          <p>
            3. Persentase yang dihasilkan merupakan estimasi probabilitas statistik dari
            data historis, bukan diagnosis medis. Selalu konsultasikan kondisi kesehatan
            Anda dengan dokter atau tenaga kesehatan berwenang.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
