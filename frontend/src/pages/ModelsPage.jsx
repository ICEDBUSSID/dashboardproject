import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, CheckCircle2, Info } from "lucide-react";
import {
  Badge,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Skeleton,
} from "../components/ui";
import { cn } from "../lib/utils";

const MODEL_COLORS = {
  knn: "#64748b",
  rf: "#0284c7",
  xgb: "#0d9488",
};

function mergeCurves(modelsObj, curveKey) {
  const keys = ["knn", "rf", "xgb"].filter((k) => modelsObj?.[k]?.[curveKey]);
  if (!keys.length) return [];
  // Gunakan grid x seragam 0.00..1.00 agar ketiga model sejajar di satu chart
  const grid = Array.from({ length: 41 }, (_, i) => Number((i * 0.025).toFixed(3)));
  return grid.map((gx) => {
    const point = { x: gx };
    for (const k of keys) {
      const pts = modelsObj[k][curveKey];
      let nearest = pts[0];
      let bestDist = Infinity;
      for (const p of pts) {
        const d = Math.abs(p.x - gx);
        if (d < bestDist) {
          bestDist = d;
          nearest = p;
        }
      }
      point[k] = nearest ? nearest.y : null;
    }
    return point;
  });
}

function ConfusionMatrixBox({ title, matrix, subtitle, isBest }) {
  const [[tn, fp], [fn, tp]] = matrix || [
    [0, 0],
    [0, 0],
  ];
  return (
    <div
      className={cn(
        "rounded-2xl border p-4",
        isBest
          ? "border-teal-300 bg-teal-50/40 dark:border-teal-800 dark:bg-teal-950/20"
          : "border-slate-200 bg-slate-50/40 dark:border-slate-800 dark:bg-slate-800/30"
      )}
    >
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-sm font-semibold text-slate-900 dark:text-white">{title}</p>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">{subtitle}</p>
        </div>
        {isBest && <Badge tone="accent">Terbaik</Badge>}
      </div>
      <div className="grid grid-cols-2 gap-2 text-center text-xs">
        <div className="rounded-xl bg-white p-3 shadow-sm dark:bg-slate-900">
          <p className="text-[11px] text-slate-500">True Negative (TN)</p>
          <p className="mt-1 text-lg font-bold text-slate-800 dark:text-slate-100">{tn}</p>
        </div>
        <div className="rounded-xl bg-amber-50/70 p-3 dark:bg-amber-950/30">
          <p className="text-[11px] text-amber-700 dark:text-amber-300">False Positive (FP)</p>
          <p className="mt-1 text-lg font-bold text-amber-800 dark:text-amber-200">{fp}</p>
        </div>
        <div className="rounded-xl bg-rose-50/70 p-3 dark:bg-rose-950/30">
          <p className="text-[11px] text-rose-700 dark:text-rose-300">False Negative (FN)</p>
          <p className="mt-1 text-lg font-bold text-rose-800 dark:text-rose-200">{fn}</p>
        </div>
        <div className="rounded-xl bg-emerald-50/70 p-3 dark:bg-emerald-950/30">
          <p className="text-[11px] text-emerald-700 dark:text-emerald-300">True Positive (TP)</p>
          <p className="mt-1 text-lg font-bold text-emerald-800 dark:text-emerald-200">{tp}</p>
        </div>
      </div>
    </div>
  );
}

export function ModelsPage({ metricsData, loading }) {
  const [useOptThreshold, setUseOptThreshold] = useState(true);
  const [importanceSource, setImportanceSource] = useState("shap");

  if (loading || !metricsData) {
    return (
      <div className="page-enter space-y-5">
        <Skeleton className="h-12 w-64" />
        <Skeleton className="h-56 w-full rounded-2xl" />
        <div className="grid gap-5 lg:grid-cols-2">
          <Skeleton className="h-72 w-full rounded-2xl" />
          <Skeleton className="h-72 w-full rounded-2xl" />
        </div>
      </div>
    );
  }

  const { models, best_model, best_model_reason, imbalance_comparison, feature_importance, shap_xgb } =
    metricsData;
  const modelKeys = ["knn", "rf", "xgb"].filter((k) => models?.[k]);
  const rocData = mergeCurves(models, "roc_curve");
  const prData = mergeCurves(models, "pr_curve");

  const importanceData =
    importanceSource === "shap"
      ? shap_xgb?.aggregated || []
      : feature_importance?.[importanceSource] || [];

  return (
    <div className="page-enter space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
            Performa Model
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Bandingkan akurasi dan keandalan tiga model machine learning.
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50/70 px-3.5 py-2 text-xs text-teal-800 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-200">
          <Award className="h-4 w-4 shrink-0 text-teal-600 dark:text-teal-400" />
          <span>
            Model Terbaik Otomatis: <strong>{models[best_model]?.name}</strong>
          </span>
        </div>
      </div>

      {/* Catatan Imbalanced Metric */}
      <div className="flex items-start gap-3 rounded-2xl border border-slate-200 bg-white p-4 text-xs leading-relaxed text-slate-600 shadow-sm dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-600 dark:text-teal-400" />
        <div>
          <p className="font-semibold text-slate-900 dark:text-white">
            Catatan Evaluasi Data Imbalanced (~4,9% positif):
          </p>
          <p className="mt-0.5">
            Accuracy saja dapat menyesatkan (menebak semua non-stroke sudah mencapai ~95,1%).
            Evaluasi utama memakai <strong>ROC-AUC</strong>, <strong>PR-AUC</strong>,{" "}
            <strong>Recall</strong>, dan <strong>F1-Score</strong> pada kelas positif.{" "}
            {best_model_reason}
          </p>
        </div>
      </div>

      {/* Tabel Perbandingan 3 Model */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle>Perbandingan Metrik Test Set</CardTitle>
              <CardDescription>
                Seluruh model telah dikalibrasi dengan CalibratedClassifierCV pada 5-Fold CV.
              </CardDescription>
            </div>
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs dark:border-slate-700 dark:bg-slate-800">
              <button
                type="button"
                onClick={() => setUseOptThreshold(true)}
                className={cn(
                  "rounded-lg px-3 py-1.5 font-medium transition-colors",
                  useOptThreshold
                    ? "bg-white text-slate-900 shadow-sm dark:bg-slate-900 dark:text-white"
                    : "text-slate-500"
                )}
              >
                Threshold Optimal F1
              </button>
              <button
                type="button"
                onClick={() => setUseOptThreshold(false)}
                className={cn(
                  "rounded-lg px-3 py-1.5 font-medium transition-colors",
                  !useOptThreshold
                    ? "bg-white text-slate-900 shadow-sm dark:bg-slate-900 dark:text-white"
                    : "text-slate-500"
                )}
              >
                Threshold 0,50
              </button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-3 pr-4 font-medium">Model</th>
                <th className="px-3 py-3 font-medium">ROC-AUC</th>
                <th className="px-3 py-3 font-medium">PR-AUC</th>
                <th className="px-3 py-3 font-medium">Recall</th>
                <th className="px-3 py-3 font-medium">Precision</th>
                <th className="px-3 py-3 font-medium">F1-Score</th>
                <th className="px-3 py-3 font-medium">Accuracy</th>
                <th className="px-3 py-3 font-medium">Kalibrasi (Brier)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {modelKeys.map((k) => {
                const m = models[k];
                const baseM = m.metrics;
                const activeM = useOptThreshold ? m.optimal_threshold_metrics : baseM;
                const isBest = k === best_model;
                return (
                  <tr
                    key={k}
                    className={cn(
                      isBest && "bg-teal-50/40 dark:bg-teal-950/20"
                    )}
                  >
                    <td className="py-3.5 pr-4">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-slate-900 dark:text-white">
                          {m.name}
                        </span>
                        {isBest && (
                          <Badge tone="accent">
                            <CheckCircle2 className="h-3 w-3" /> Terbaik
                          </Badge>
                        )}
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        Threshold: {activeM.threshold} · CV ROC-AUC: {m.cv_roc_auc}
                      </p>
                    </td>
                    <td className="px-3 py-3.5 font-bold text-teal-700 dark:text-teal-400">
                      {baseM.roc_auc.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 font-semibold">{baseM.pr_auc.toFixed(4)}</td>
                    <td className="px-3 py-3.5">{(activeM.recall * 100).toFixed(1)}%</td>
                    <td className="px-3 py-3.5">{(activeM.precision * 100).toFixed(1)}%</td>
                    <td className="px-3 py-3.5 font-medium">{activeM.f1.toFixed(4)}</td>
                    <td className="px-3 py-3.5 text-slate-500">
                      {(activeM.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-3.5 text-xs text-slate-500">
                      {m.calibration_method} ({baseM.brier_score.toFixed(4)})
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* ROC Curve & Precision-Recall Curve */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Kurva ROC Gabungan</CardTitle>
            <CardDescription>
              Membandingkan kemampuan diskriminasi ketiga model terhadap garis acak (0,50).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rocData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 11 }}
                    label={{ value: "False Positive Rate", position: "insideBottom", offset: -2, fontSize: 11 }}
                  />
                  <YAxis dataKey="xgb" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <ReferenceLine
                    segment={[
                      { x: 0, y: 0 },
                      { x: 1, y: 1 },
                    ]}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                  />
                  {modelKeys.map((k) => (
                    <Line
                      key={k}
                      type="monotone"
                      dataKey={k}
                      name={`${models[k].name} (${models[k].metrics.roc_auc})`}
                      stroke={MODEL_COLORS[k]}
                      strokeWidth={k === best_model ? 2.8 : 2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Kurva Precision-Recall (PR Curve)</CardTitle>
            <CardDescription>
              Sangat informatif untuk kelas minoritas stroke (~4,9% positif) dibanding ROC saja.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={prData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {modelKeys.map((k) => (
                    <Line
                      key={k}
                      type="monotone"
                      dataKey={k}
                      name={`${models[k].name} (AP=${models[k].metrics.pr_auc})`}
                      stroke={MODEL_COLORS[k]}
                      strokeWidth={k === best_model ? 2.8 : 2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Confusion Matrix Per Model */}
      <Card>
        <CardHeader>
          <CardTitle>Confusion Matrix Per Model</CardTitle>
          <CardDescription>
            Menampilkan prediksi benar/salah pada test set ({useOptThreshold ? "threshold optimal F1" : "threshold 0,50"}).
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-4 md:grid-cols-3">
          {modelKeys.map((k) => {
            const m = models[k];
            const matrix = useOptThreshold
              ? m.optimal_threshold_metrics.confusion_matrix
              : m.confusion_matrix;
            const thr = useOptThreshold
              ? m.optimal_threshold_metrics.threshold
              : m.metrics.threshold;
            return (
              <ConfusionMatrixBox
                key={k}
                title={m.name}
                subtitle={`Threshold: ${thr}`}
                matrix={matrix}
                isBest={k === best_model}
              />
            );
          })}
        </CardContent>
      </Card>

      {/* Feature Importance & SHAP + Calibration */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Feature Importance & SHAP</CardTitle>
                <CardDescription>
                  Usia dan kadar glukosa konsisten menjadi kontributor utama prediksi risiko stroke.
                </CardDescription>
              </div>
              <select
                aria-label="Sumber importance"
                value={importanceSource}
                onChange={(e) => setImportanceSource(e.target.value)}
                className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="shap">SHAP Values (XGBoost)</option>
                <option value="xgb">Feature Importance (XGBoost)</option>
                <option value="rf">Feature Importance (Random Forest)</option>
              </select>
            </div>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...importanceData].reverse()}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 24, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} strokeOpacity={0.2} />
                  <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={145}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip />
                  <Bar
                    dataKey="importance_percent"
                    name="Kontribusi (%)"
                    fill="#0d9488"
                    radius={[0, 6, 6, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Kurva Kalibrasi & Perbandingan Imbalance</CardTitle>
            <CardDescription>
              Kalibrasi probabilitas memastikan angka persentase risiko (0–100%) selaras
              dengan frekuensi kejadian nyata.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={models[best_model]?.calibration_curve || []}
                  margin={{ top: 4, right: 12, left: -12, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis
                    dataKey="mean_predicted"
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 10 }}
                  />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <ReferenceLine
                    segment={[
                      { x: 0, y: 0 },
                      { x: 1, y: 1 },
                    ]}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                  />
                  <Line
                    type="monotone"
                    dataKey="fraction_positive"
                    name={`Kalibrasi ${models[best_model]?.name}`}
                    stroke="#0d9488"
                    strokeWidth={2.5}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="max-h-40 overflow-y-auto rounded-xl border border-slate-100 p-2.5 dark:border-slate-800">
              <p className="mb-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
                Eksperimen Penanganan Imbalance (5-Fold CV Data Train)
              </p>
              <table className="w-full text-left text-[11px]">
                <thead>
                  <tr className="text-slate-500">
                    <th className="py-1">Strategi</th>
                    <th className="py-1">ROC-AUC</th>
                    <th className="py-1">F1</th>
                    <th className="py-1">Recall</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {(imbalance_comparison?.results || []).map((row) => (
                    <tr key={row.strategy}>
                      <td className="py-1 pr-2 font-medium">{row.strategy}</td>
                      <td className="py-1">{row.cv_roc_auc}</td>
                      <td className="py-1">{row.cv_f1}</td>
                      <td className="py-1">{row.cv_recall}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
