import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Briefcase,
  Calculator,
  Calendar,
  CheckCircle2,
  Cigarette,
  Droplet,
  HeartHandshake,
  HeartPulse,
  MapPin,
  MessageSquare,
  RotateCcw,
  Scale,
  ShieldAlert,
  Sparkles,
  User,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BRAND_CONFIG } from "../config/brand";
import {
  EMPTY_FORM_DATA,
  FIELD_GROUPS,
  FORM_FIELDS,
  getBmiBadge,
  getGlucoseBadge,
  SAMPLE_PRESETS,
  validateFormData,
} from "../config/fields";
import { postPredict } from "../lib/api";
import { cn } from "../lib/utils";
import {
  AccordionItem,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  TooltipInfo,
} from "../components/ui";

const ICON_MAP = {
  User,
  Calendar,
  HeartHandshake,
  MapPin,
  Briefcase,
  Activity,
  HeartPulse,
  Droplet,
  Scale,
  Cigarette,
};

// Komponen Gauge Speedometer SVG dengan animasi halus
function RiskGauge({ percent, level }) {
  const [animatedPct, setAnimatedPct] = useState(0);

  useEffect(() => {
    const id = requestAnimationFrame(() => setAnimatedPct(percent));
    return () => cancelAnimationFrame(id);
  }, [percent]);

  const clamped = Math.max(0, Math.min(100, animatedPct));
  const radius = 84;
  const circumference = Math.PI * radius; // setengah lingkaran
  const strokeDashoffset = circumference * (1 - clamped / 100);

  const strokeColor =
    level === "Tinggi"
      ? "#e11d48"
      : level === "Sedang"
      ? "#d97706"
      : "#059669";

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 210 125" className="w-56 overflow-visible" aria-hidden="true">
        {/* Track setengah lingkaran */}
        <path
          d="M 21 108 A 84 84 0 0 1 189 108"
          fill="none"
          stroke="currentColor"
          strokeWidth="16"
          strokeLinecap="round"
          className="text-slate-100 dark:text-slate-800"
        />
        {/* Busur aktif teranimasi */}
        <path
          d="M 21 108 A 84 84 0 0 1 189 108"
          fill="none"
          stroke={strokeColor}
          strokeWidth="16"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          style={{ transition: "stroke-dashoffset 700ms cubic-bezier(0.22, 1, 0.36, 1)" }}
        />
        <text
          x="105"
          y="88"
          textAnchor="middle"
          className="fill-slate-900 text-3xl font-extrabold dark:fill-white"
        >
          {percent.toFixed(1)}%
        </text>
        <text
          x="105"
          y="108"
          textAnchor="middle"
          className="fill-slate-500 text-[11px] font-medium dark:fill-slate-400"
        >
          Estimasi Probabilitas Stroke
        </text>
      </svg>
    </div>
  );
}

function RiskLevelBadge({ level }) {
  if (level === "Tinggi") {
    return (
      <Badge tone="red" className="px-3 py-1 text-xs font-semibold">
        <ShieldAlert className="h-3.5 w-3.5" />
        Risiko Tinggi
      </Badge>
    );
  }
  if (level === "Sedang") {
    return (
      <Badge tone="yellow" className="px-3 py-1 text-xs font-semibold">
        <AlertTriangle className="h-3.5 w-3.5" />
        Risiko Sedang
      </Badge>
    );
  }
  return (
    <Badge tone="green" className="px-3 py-1 text-xs font-semibold">
      <CheckCircle2 className="h-3.5 w-3.5" />
      Risiko Rendah
    </Badge>
  );
}

export function PredictPage({
  formData,
  setFormData,
  prediction,
  setPrediction,
  bestModel = "xgb",
  onAskAssistant,
}) {
  const [selectedModel, setSelectedModel] = useState("all");
  const [touched, setTouched] = useState({});
  const [submitting, setSubmitting] = useState(false);
  const [apiError, setApiError] = useState("");
  const [heightCm, setHeightCm] = useState("");
  const [weightKg, setWeightKg] = useState("");
  const [showPresetMenu, setShowPresetMenu] = useState(false);

  const errors = useMemo(() => validateFormData(formData), [formData]);
  const isValid = Object.keys(errors).length === 0;

  const updateField = (name, value) => {
    setFormData((prev) => ({ ...prev, [name]: value }));
    setTouched((prev) => ({ ...prev, [name]: true }));
  };

  // Hitung BMI otomatis bila Tinggi (cm) dan Berat (kg) keduanya terisi valid
  const handleBodyMeasureChange = (nextH, nextW) => {
    setHeightCm(nextH);
    setWeightKg(nextW);
    const h = Number(nextH);
    const w = Number(nextW);
    if (h >= 80 && h <= 240 && w >= 20 && w <= 250) {
      const calc = Math.round((w / ((h / 100) * (h / 100))) * 10) / 10;
      if (calc >= 10 && calc <= 70) {
        updateField("bmi", calc);
      }
    }
  };

  const applyPreset = (preset) => {
    setFormData({ ...preset.data });
    const allTouched = {};
    Object.keys(preset.data).forEach((k) => {
      allTouched[k] = true;
    });
    setTouched(allTouched);
    setHeightCm("");
    setWeightKg("");
    setShowPresetMenu(false);
    setApiError("");
  };

  const handleReset = () => {
    setFormData({ ...EMPTY_FORM_DATA });
    setTouched({});
    setPrediction(null);
    setHeightCm("");
    setWeightKg("");
    setApiError("");
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!isValid) return;
    setSubmitting(true);
    setApiError("");
    try {
      const payload = {
        gender: formData.gender,
        age: Number(formData.age),
        hypertension: Number(formData.hypertension),
        heart_disease: Number(formData.heart_disease),
        ever_married: formData.ever_married,
        work_type: formData.work_type,
        Residence_type: formData.Residence_type,
        avg_glucose_level: Number(formData.avg_glucose_level),
        bmi: Number(formData.bmi),
        smoking_status: formData.smoking_status,
        model: selectedModel,
      };
      const res = await postPredict(payload);
      setPrediction(res);
    } catch (err) {
      setApiError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const modelComparisonBars = useMemo(() => {
    if (!prediction?.all_models) return [];
    return [
      { key: "knn", name: "KNN", risk: prediction.all_models.knn },
      { key: "rf", name: "Random Forest", risk: prediction.all_models.rf },
      { key: "xgb", name: "XGBoost", risk: prediction.all_models.xgb },
    ];
  }, [prediction]);

  const glucoseBadge = getGlucoseBadge(formData.avg_glucose_level);
  const bmiBadge = getBmiBadge(formData.bmi);

  return (
    <div className="page-enter space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
            Prediksi Risiko
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Masukkan data medis dan gaya hidup untuk memperkirakan risiko stroke.
          </p>
        </div>

        {/* Tombol Preset & Reset */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => setShowPresetMenu((v) => !v)}
            >
              <Sparkles className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
              Isi Contoh Data
            </Button>
            {showPresetMenu && (
              <div className="absolute right-0 top-10 z-30 w-64 rounded-2xl border border-slate-200 bg-white p-1.5 shadow-xl dark:border-slate-700 dark:bg-slate-800">
                {SAMPLE_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    className="flex w-full items-center justify-between rounded-xl px-3 py-2 text-left text-xs transition-colors hover:bg-slate-100 dark:hover:bg-slate-700"
                  >
                    <span className="font-medium text-slate-800 dark:text-slate-100">
                      {preset.label}
                    </span>
                    <span className="text-[10px] text-slate-500 dark:text-slate-400">
                      {preset.badge}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <Button type="button" variant="ghost" size="sm" onClick={handleReset}>
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </Button>
        </div>
      </div>

      {/* Layout 2 Kolom: Kiri Form + Panduan, Kanan Sticky Result */}
      <div className="grid items-start gap-6 lg:grid-cols-12">
        <form onSubmit={handleSubmit} className="space-y-5 lg:col-span-7">
          {FIELD_GROUPS.map((group) => {
            const fields = FORM_FIELDS.filter((f) => f.group === group.id);
            return (
              <Card key={group.id}>
                <CardHeader>
                  <CardTitle>{group.title}</CardTitle>
                  <CardDescription>{group.subtitle}</CardDescription>
                </CardHeader>
                <CardContent className="space-y-5">
                  {fields.map((field) => {
                    const Icon = ICON_MAP[field.icon] || User;
                    const value = formData[field.name];
                    const errMsg = touched[field.name] ? errors[field.name] : "";

                    return (
                      <div key={field.name} className="space-y-1.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <label
                            htmlFor={`field-${field.name}`}
                            className="inline-flex items-center gap-2 text-sm font-medium text-slate-800 dark:text-slate-200"
                          >
                            <Icon className="h-4 w-4 text-teal-600 dark:text-teal-400" />
                            {field.label}
                            <TooltipInfo
                              title={field.label}
                              description={field.description}
                              criteria={field.criteria}
                            />
                          </label>

                          {/* Badge status otomatis untuk glukosa & BMI */}
                          {field.name === "avg_glucose_level" && glucoseBadge && (
                            <Badge tone={glucoseBadge.tone}>{glucoseBadge.label}</Badge>
                          )}
                          {field.name === "bmi" && bmiBadge && (
                            <Badge tone={bmiBadge.tone}>{bmiBadge.label}</Badge>
                          )}
                        </div>

                        {/* Radio / Binary Pills */}
                        {(field.type === "radio" || field.type === "binary") && (
                          <div className="grid grid-cols-2 gap-2.5">
                            {field.options.map((opt) => {
                              const active = String(value) === String(opt.value) && value !== "";
                              return (
                                <button
                                  key={String(opt.value)}
                                  type="button"
                                  onClick={() => updateField(field.name, opt.value)}
                                  className={cn(
                                    "rounded-xl border px-3.5 py-2.5 text-left text-xs font-medium transition-all",
                                    active
                                      ? "border-teal-600 bg-teal-50 text-teal-800 ring-1 ring-teal-600 dark:border-teal-400 dark:bg-teal-950/50 dark:text-teal-200"
                                      : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300 dark:hover:bg-slate-800"
                                  )}
                                >
                                  {opt.label}
                                </button>
                              );
                            })}
                          </div>
                        )}

                        {/* Slider + Angka (Usia) */}
                        {field.type === "slider_number" && (
                          <div className="flex items-center gap-3">
                            <input
                              type="range"
                              min={field.min}
                              max={field.max}
                              step={field.step}
                              value={value === "" ? 35 : Number(value)}
                              onChange={(e) => updateField(field.name, Number(e.target.value))}
                              className="w-full accent-teal-600"
                              aria-label={`Slider ${field.label}`}
                            />
                            <input
                              id={`field-${field.name}`}
                              type="number"
                              min={field.min}
                              max={field.max}
                              value={value}
                              placeholder="35"
                              onChange={(e) => updateField(field.name, e.target.value)}
                              className="w-24 rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm font-medium dark:border-slate-700 dark:bg-slate-800"
                            />
                          </div>
                        )}

                        {/* Select Dropdown */}
                        {field.type === "select" && (
                          <select
                            id={`field-${field.name}`}
                            value={value}
                            onChange={(e) => updateField(field.name, e.target.value)}
                            className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm dark:border-slate-700 dark:bg-slate-800"
                          >
                            <option value="">-- Pilih {field.label} --</option>
                            {field.options.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        )}

                        {/* Number input (Glukosa) */}
                        {field.type === "number" && (
                          <div className="relative">
                            <input
                              id={`field-${field.name}`}
                              type="number"
                              step={field.step}
                              min={field.min}
                              max={field.max}
                              value={value}
                              placeholder={`Contoh: 95 (${field.min}–${field.max})`}
                              onChange={(e) => updateField(field.name, e.target.value)}
                              className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 pr-16 text-sm dark:border-slate-700 dark:bg-slate-800"
                            />
                            <span className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                              {field.unit}
                            </span>
                          </div>
                        )}

                        {/* BMI + Kalkulator Tinggi & Berat Otomatis */}
                        {field.type === "bmi" && (
                          <div className="space-y-2.5">
                            <div className="relative">
                              <input
                                id={`field-${field.name}`}
                                type="number"
                                step={field.step}
                                min={field.min}
                                max={field.max}
                                value={value}
                                placeholder="Contoh: 23.5 (10–70)"
                                onChange={(e) => updateField(field.name, e.target.value)}
                                className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 pr-16 text-sm dark:border-slate-700 dark:bg-slate-800"
                              />
                              <span className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                                {field.unit}
                              </span>
                            </div>

                            <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-3 dark:border-slate-700 dark:bg-slate-800/40">
                              <p className="mb-2 flex items-center gap-1.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
                                <Calculator className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
                                Kalkulator BMI Otomatis (opsional)
                              </p>
                              <div className="grid grid-cols-2 gap-2.5">
                                <input
                                  type="number"
                                  placeholder="Tinggi (cm), mis. 168"
                                  value={heightCm}
                                  onChange={(e) =>
                                    handleBodyMeasureChange(e.target.value, weightKg)
                                  }
                                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
                                />
                                <input
                                  type="number"
                                  placeholder="Berat (kg), mis. 65"
                                  value={weightKg}
                                  onChange={(e) =>
                                    handleBodyMeasureChange(heightCm, e.target.value)
                                  }
                                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
                                />
                              </div>
                            </div>
                          </div>
                        )}

                        <p className="text-xs text-slate-500 dark:text-slate-400">
                          {field.helperText}
                        </p>
                        {errMsg && (
                          <p className="flex items-center gap-1 text-xs font-medium text-rose-600 dark:text-rose-400">
                            <AlertCircle className="h-3.5 w-3.5" />
                            {errMsg}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </CardContent>
              </Card>
            );
          })}

          {/* Pilihan Model & Tombol Submit */}
          <Card>
            <CardContent className="flex flex-col gap-4 pt-5 sm:flex-row sm:items-end sm:justify-between">
              <div className="flex-1 space-y-1.5">
                <label
                  htmlFor="model-select"
                  className="text-sm font-medium text-slate-800 dark:text-slate-200"
                >
                  Pilih Model Prediksi
                </label>
                <select
                  id="model-select"
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm dark:border-slate-700 dark:bg-slate-800"
                >
                  <option value="all">
                    Bandingkan Semua (Utama: {bestModel.toUpperCase()})
                  </option>
                  <option value="xgb">XGBoost</option>
                  <option value="rf">Random Forest</option>
                  <option value="knn">K-Nearest Neighbors (KNN)</option>
                </select>
              </div>
              <Button
                type="submit"
                size="lg"
                disabled={!isValid || submitting}
                className="sm:w-48"
              >
                {submitting ? "Menghitung..." : "Hitung Risiko"}
              </Button>
            </CardContent>
          </Card>

          {/* Panel Accordion Panduan Pengisian */}
          <AccordionItem
            title="Panduan Pengisian & Ringkasan Kriteria"
            subtitle="Lihat kriteria medis dan rentang valid seluruh 10 field formulir"
          >
            <div className="space-y-2.5">
              {FORM_FIELDS.map((f) => (
                <div key={f.name} className="border-b border-slate-100 pb-2 last:border-none dark:border-slate-800">
                  <p className="font-semibold text-slate-800 dark:text-slate-100">
                    {f.label}
                  </p>
                  <p>{f.description}</p>
                  <p className="text-[11px] text-teal-700 dark:text-teal-400">
                    Kriteria: {f.criteria}
                  </p>
                </div>
              ))}
            </div>
          </AccordionItem>
        </form>

        {/* Kolom Kanan: Panel Hasil Sticky */}
        <div className="lg:sticky lg:top-6 lg:col-span-5">
          <Card>
            <CardHeader>
              <CardTitle>Hasil Estimasi Risiko</CardTitle>
              <CardDescription>
                Output probabilitas terkalibrasi (0–100%) dan faktor SHAP lokal.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              {apiError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
                  {apiError}
                </div>
              )}

              {!prediction ? (
                <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-200 px-6 py-14 text-center dark:border-slate-800">
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-slate-100 text-slate-400 dark:bg-slate-800">
                    <HeartPulse className="h-6 w-6" />
                  </div>
                  <p className="mt-3 text-sm font-medium text-slate-700 dark:text-slate-200">
                    Belum Ada Hasil Prediksi
                  </p>
                  <p className="mt-1 max-w-xs text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                    Isi formulir lalu klik <strong>Hitung Risiko</strong>, atau gunakan
                    tombol <strong>Isi Contoh Data</strong> di atas untuk mencoba preset.
                  </p>
                </div>
              ) : (
                <>
                  <div className="flex flex-col items-center rounded-2xl bg-slate-50/80 py-5 dark:bg-slate-800/40">
                    <RiskGauge
                      percent={prediction.risk_percent}
                      level={prediction.risk_level}
                    />
                    <div className="mt-2 flex flex-col items-center gap-2">
                      <RiskLevelBadge level={prediction.risk_level} />
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        Model aktif: <strong>{prediction.model_name}</strong>
                      </p>
                    </div>
                  </div>

                  {/* Bar chart perbandingan 3 model */}
                  <div>
                    <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Perbandingan Probabilitas Ketiga Model (%)
                    </p>
                    <div className="h-36">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={modelComparisonBars}
                          layout="vertical"
                          margin={{ top: 2, right: 24, left: 10, bottom: 2 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" horizontal={false} strokeOpacity={0.2} />
                          <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                          <YAxis type="category" dataKey="name" width={100} tick={{ fontSize: 11 }} />
                          <Tooltip formatter={(v) => [`${v}%`, "Risiko"]} />
                          <Bar dataKey="risk" radius={[0, 6, 6, 0]}>
                            {modelComparisonBars.map((entry) => (
                              <Cell
                                key={entry.key}
                                fill={entry.key === bestModel ? "#0d9488" : "#64748b"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Faktor paling berpengaruh (SHAP) */}
                  <div className="space-y-2.5">
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Faktor yang Paling Berpengaruh pada Hasil Ini
                    </p>
                    <div className="space-y-2">
                      {prediction.top_factors.map((factor) => {
                        const up = factor.direction === "meningkatkan";
                        return (
                          <div
                            key={factor.feature}
                            className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                                {factor.label}
                              </span>
                              <Badge tone={up ? "red" : "green"}>
                                {up ? "Meningkatkan risiko" : "Menekan risiko"}
                              </Badge>
                            </div>
                            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                              {factor.explanation}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Tombol Tanya Asisten tentang hasil ini */}
                  <Button
                    type="button"
                    variant="outline"
                    className="w-full"
                    onClick={() =>
                      onAskAssistant(
                        "Jelaskan hasil prediksi saya saat ini dan faktor apa yang paling berpengaruh."
                      )
                    }
                  >
                    <MessageSquare className="h-4 w-4" />
                    Tanya Asisten tentang hasil ini
                  </Button>

                  {/* Disclaimer wajib */}
                  <p className="rounded-xl bg-amber-50/80 p-3 text-[11px] leading-relaxed text-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
                    {BRAND_CONFIG.disclaimerFull}
                  </p>
                </>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
