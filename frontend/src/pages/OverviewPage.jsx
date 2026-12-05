import React from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  HeartPulse,
  Scale,
  Stethoscope,
  Users,
} from "lucide-react";
import { BRAND_CONFIG } from "../config/brand";
import { Badge, Button, Card, CardContent, Skeleton } from "../components/ui";

export function OverviewPage({ summary, loading, onNavigate }) {
  const kpis = summary
    ? [
        {
          label: "Total Data Pasien",
          value: summary.total_patients.toLocaleString("id-ID"),
          sub: `Dari ${summary.raw_rows.toLocaleString("id-ID")} baris (1 data gender 'Other' dihapus)`,
          icon: Users,
        },
        {
          label: "Kasus Stroke Positif",
          value: `${summary.stroke_count} (${summary.stroke_percent}%)`,
          sub: `${summary.non_stroke_count.toLocaleString("id-ID")} pasien non-stroke (sangat imbalanced)`,
          icon: HeartPulse,
        },
        {
          label: "Rata-rata Usia",
          value: `${summary.avg_age} th`,
          sub: "Rentang dataset 0,08 – 82 tahun",
          icon: Activity,
        },
        {
          label: "Rata-rata Glukosa",
          value: `${summary.avg_glucose} mg/dL`,
          sub: "Rentang 55,12 – 271,74 mg/dL",
          icon: Stethoscope,
        },
        {
          label: "Rata-rata BMI",
          value: `${summary.avg_bmi} kg/m²`,
          sub: `${summary.missing_bmi_count} missing value diimputasi median di data train`,
          icon: Scale,
        },
      ]
    : [];

  return (
    <div className="page-enter space-y-8">
      {/* Hero bersih dan lega */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-200/90 bg-white px-6 py-10 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:px-10 sm:py-12">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-16 -top-16 h-64 w-64 rounded-full bg-teal-500/10 blur-3xl dark:bg-teal-400/10"
        />
        <div className="relative max-w-3xl">
          <div className="flex flex-wrap items-center gap-2">
            {BRAND_CONFIG.badges.map((b) => (
              <Badge key={b} tone="accent">
                {b}
              </Badge>
            ))}
          </div>

          <h1 className="mt-4 text-[32px] font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-[46px] sm:leading-[1.1]">
            {BRAND_CONFIG.nameAccentPrefix}
            <span className="text-teal-600 dark:text-teal-400">
              {BRAND_CONFIG.nameAccentSuffix}
            </span>
          </h1>
          <p className="mt-3 text-base text-slate-500 dark:text-slate-400 sm:text-lg">
            {BRAND_CONFIG.tagline}
          </p>
          <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            Jelajahi pola klinis pasien stroke, bandingkan keandalan tiga model Machine
            Learning terkalibrasi, dan lakukan simulasi estimasi risiko stroke secara
            interaktif bersama asisten AI.
          </p>

          <div className="mt-7 flex flex-wrap items-center gap-3">
            <Button size="lg" onClick={() => onNavigate("predict")}>
              Cek Risiko Sekarang
              <ArrowRight className="h-4 w-4" />
            </Button>
            <Button
              size="lg"
              variant="secondary"
              onClick={() => onNavigate("eda")}
            >
              <BarChart3 className="h-4 w-4" />
              Lihat Eksplorasi Data
            </Button>
          </div>
        </div>
      </section>

      {/* Kartu KPI Dataset */}
      <section aria-labelledby="kpi-heading" className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2
              id="kpi-heading"
              className="text-lg font-semibold tracking-tight text-slate-900 dark:text-white"
            >
              Ringkasan Dataset Klinis
            </h2>
            <p className="text-sm text-slate-500 dark:text-slate-400">
              Statistik deskriptif setelah pembersihan awal sebelum split train/test.
            </p>
          </div>
        </div>

        {loading || !summary ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {Array.from({ length: 5 }).map((_, i) => (
              <Skeleton key={i} className="h-32 w-full rounded-2xl" />
            ))}
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {kpis.map((item) => {
              const Icon = item.icon;
              return (
                <Card key={item.label} className="transition-shadow hover:shadow-md">
                  <CardContent className="pt-5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                        {item.label}
                      </span>
                      <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-teal-50 text-teal-600 dark:bg-teal-950/60 dark:text-teal-400">
                        <Icon className="h-4 w-4" />
                      </span>
                    </div>
                    <p className="mt-3 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
                      {item.value}
                    </p>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                      {item.sub}
                    </p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        )}
      </section>

      {/* Ringkasan Alur Kerja */}
      <section className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardContent className="pt-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-600 dark:text-teal-400">
              01 · Eksplorasi Data
            </p>
            <h3 className="mt-1.5 text-base font-semibold">Pola Faktor Risiko</h3>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Filter usia, jenis kelamin, hipertensi, dan kebiasaan merokok untuk melihat
              laju kasus stroke nyata di dataset.
            </p>
            <Button
              variant="ghost"
              size="sm"
              className="mt-3 px-0 text-teal-600 dark:text-teal-400"
              onClick={() => onNavigate("eda")}
            >
              Buka Eksplorasi Data <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-600 dark:text-teal-400">
              02 · Evaluasi Model
            </p>
            <h3 className="mt-1.5 text-base font-semibold">
              KNN, Random Forest & XGBoost
            </h3>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Bandingkan ROC-AUC, PR-AUC, Recall, F1, kurva kalibrasi, serta interpretasi
              SHAP tanpa data leakage.
            </p>
            <Button
              variant="ghost"
              size="sm"
              className="mt-3 px-0 text-teal-600 dark:text-teal-400"
              onClick={() => onNavigate("models")}
            >
              Lihat Performa Model <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="pt-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-600 dark:text-teal-400">
              03 · Prediksi & Asisten AI
            </p>
            <h3 className="mt-1.5 text-base font-semibold">
              Estimasi Risiko & What-If
            </h3>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Hitung persentase risiko 0–100%, lihat faktor SHAP teratas, dan tanyakan
              simulasi perubahan gaya hidup ke StrokeSight Assistant.
            </p>
            <Button
              variant="ghost"
              size="sm"
              className="mt-3 px-0 text-teal-600 dark:text-teal-400"
              onClick={() => onNavigate("predict")}
            >
              Mulai Prediksi <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </CardContent>
        </Card>
      </section>
    </div>
  );
}
