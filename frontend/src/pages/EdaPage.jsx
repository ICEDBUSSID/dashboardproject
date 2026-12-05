import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Filter, RotateCcw } from "lucide-react";
import { fetchEdaDistributions } from "../lib/api";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Skeleton,
} from "../components/ui";

const CATEGORY_TITLES = {
  hypertension: {
    title: "Tingkat Stroke Menurut Hipertensi",
    insight: "Pasien dengan hipertensi menunjukkan proporsi stroke jauh lebih tinggi dibanding non-hipertensi.",
  },
  heart_disease: {
    title: "Tingkat Stroke Menurut Penyakit Jantung",
    insight: "Riwayat penyakit jantung berkaitan dengan peningkatan persentase kasus stroke secara signifikan.",
  },
  smoking_status: {
    title: "Tingkat Stroke Menurut Status Merokok",
    insight: "Mantan perokok dan perokok aktif memiliki laju stroke lebih tinggi daripada yang tidak pernah merokok.",
  },
  ever_married: {
    title: "Tingkat Stroke Menurut Status Pernikahan",
    insight: "Kelompok pernah menikah memiliki laju lebih tinggi karena berkorelasi erat dengan usia lebih tua.",
  },
  work_type: {
    title: "Tingkat Stroke Menurut Jenis Pekerjaan",
    insight: "Kelompok wiraswasta dan pekerja dewasa memiliki laju lebih tinggi dibanding anak-anak.",
  },
  gender: {
    title: "Tingkat Stroke Menurut Jenis Kelamin",
    insight: "Perbandingan laju stroke antara laki-laki dan perempuan relatif berimbang di dataset ini.",
  },
  Residence_type: {
    title: "Tingkat Stroke Menurut Tempat Tinggal",
    insight: "Perbedaan kejadian stroke antara wilayah perkotaan dan pedesaan cenderung sangat kecil.",
  },
};

const DEFAULT_FILTERS = {
  age_min: 0,
  age_max: 85,
  gender: "all",
  smoking_status: "all",
  hypertension: "all",
};

function CustomChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs shadow-md dark:border-slate-700 dark:bg-slate-800">
      {label && <p className="mb-1 font-semibold text-slate-900 dark:text-white">{label}</p>}
      {payload.map((entry) => (
        <div key={entry.name} className="flex items-center justify-between gap-4">
          <span className="text-slate-600 dark:text-slate-300">{entry.name}:</span>
          <span className="font-semibold text-slate-900 dark:text-white">
            {typeof entry.value === "number" ? entry.value.toLocaleString("id-ID") : entry.value}
            {entry.unit || ""}
          </span>
        </div>
      ))}
    </div>
  );
}

export function EdaPage() {
  const [filters, setFilters] = useState(DEFAULT_FILTERS);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [activeCategory, setActiveCategory] = useState("hypertension");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    const query = {
      age_min: filters.age_min,
      age_max: filters.age_max,
      gender: filters.gender,
      smoking_status: filters.smoking_status,
      ...(filters.hypertension !== "all" ? { hypertension: Number(filters.hypertension) } : {}),
    };
    fetchEdaDistributions(query)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [filters]);

  const activeCatMeta = CATEGORY_TITLES[activeCategory];

  return (
    <div className="page-enter space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
            Eksplorasi Data
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Pahami pola data pasien di balik prediksi.
          </p>
        </div>
        {data && (
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="neutral">
              Data terfilter: {data.filtered_total.toLocaleString("id-ID")} pasien
            </Badge>
            <Badge tone="accent">
              Kasus stroke: {data.stroke_count} ({data.stroke_percent}%)
            </Badge>
          </div>
        )}
      </div>

      {/* Filter Interaktif */}
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Filter className="h-4 w-4 text-teal-600 dark:text-teal-400" />
              <CardTitle className="text-sm">Filter Interaktif Dataset</CardTitle>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setFilters(DEFAULT_FILTERS)}
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Filter
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <div>
              <label className="text-xs font-medium text-slate-600 dark:text-slate-300">
                Usia Minimum ({filters.age_min} th)
              </label>
              <input
                type="range"
                min={0}
                max={80}
                value={filters.age_min}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setFilters((f) => ({
                    ...f,
                    age_min: Math.min(v, f.age_max),
                  }));
                }}
                className="mt-2 w-full accent-teal-600"
              />
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600 dark:text-slate-300">
                Usia Maksimum ({filters.age_max} th)
              </label>
              <input
                type="range"
                min={5}
                max={85}
                value={filters.age_max}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setFilters((f) => ({
                    ...f,
                    age_max: Math.max(v, f.age_min),
                  }));
                }}
                className="mt-2 w-full accent-teal-600"
              />
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600 dark:text-slate-300">
                Jenis Kelamin
              </label>
              <select
                value={filters.gender}
                onChange={(e) => setFilters((f) => ({ ...f, gender: e.target.value }))}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="all">Semua</option>
                <option value="Male">Laki-laki</option>
                <option value="Female">Perempuan</option>
              </select>
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600 dark:text-slate-300">
                Status Hipertensi
              </label>
              <select
                value={filters.hypertension}
                onChange={(e) =>
                  setFilters((f) => ({ ...f, hypertension: e.target.value }))
                }
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="all">Semua</option>
                <option value="1">Hipertensi (Ya)</option>
                <option value="0">Tidak Hipertensi</option>
              </select>
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600 dark:text-slate-300">
                Status Merokok
              </label>
              <select
                value={filters.smoking_status}
                onChange={(e) =>
                  setFilters((f) => ({ ...f, smoking_status: e.target.value }))
                }
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="all">Semua</option>
                <option value="never smoked">Tidak Pernah Merokok</option>
                <option value="formerly smoked">Mantan Perokok</option>
                <option value="smokes">Perokok Aktif</option>
                <option value="Unknown">Tidak Diketahui</option>
              </select>
            </div>
          </div>
        </CardContent>
      </Card>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          {error}
        </div>
      )}

      {loading || !data ? (
        <div className="grid gap-5 lg:grid-cols-2">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-80 w-full rounded-2xl" />
          ))}
        </div>
      ) : (
        <>
          {/* Baris 1: Distribusi Target + Tingkat Stroke per Kategori */}
          <div className="grid gap-5 lg:grid-cols-5">
            <Card className="lg:col-span-2">
              <CardHeader>
                <CardTitle>Distribusi Kelas Target (Stroke)</CardTitle>
                <CardDescription>
                  Dataset sangat tidak seimbang (~4,9% stroke positif), sehingga metrik
                  ROC-AUC dan PR-AUC lebih tepat daripada accuracy.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={data.target_distribution}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={56}
                        outerRadius={84}
                        paddingAngle={3}
                      >
                        <Cell fill="#94a3b8" />
                        <Cell fill="#e11d48" />
                      </Pie>
                      <Tooltip content={<CustomChartTooltip />} />
                      <Legend verticalAlign="bottom" iconType="circle" />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-3">
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>{activeCatMeta.title}</CardTitle>
                    <CardDescription>{activeCatMeta.insight}</CardDescription>
                  </div>
                  <select
                    aria-label="Pilih variabel kategori"
                    value={activeCategory}
                    onChange={(e) => setActiveCategory(e.target.value)}
                    className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-800"
                  >
                    <option value="hypertension">Hipertensi</option>
                    <option value="heart_disease">Penyakit Jantung</option>
                    <option value="smoking_status">Status Merokok</option>
                    <option value="ever_married">Status Pernikahan</option>
                    <option value="work_type">Jenis Pekerjaan</option>
                    <option value="gender">Jenis Kelamin</option>
                    <option value="Residence_type">Tipe Tempat Tinggal</option>
                  </select>
                </div>
              </CardHeader>
              <CardContent>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={data.categorical_rates[activeCategory] || []}
                      margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" vertical={false} strokeOpacity={0.25} />
                      <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                      <YAxis unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip content={<CustomChartTooltip />} />
                      <Bar
                        dataKey="stroke_rate"
                        name="Tingkat Stroke (%)"
                        unit="%"
                        fill="#0d9488"
                        radius={[8, 8, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Baris 2: Histogram Numerik (Age, Glucose, BMI) */}
          <div className="grid gap-5 lg:grid-cols-3">
            {[
              {
                key: "age",
                title: "Distribusi Usia Pasien",
                insight: "Kasus stroke terkonsentrasi tajam pada kelompok usia di atas 55 tahun.",
              },
              {
                key: "avg_glucose_level",
                title: "Distribusi Kadar Glukosa (mg/dL)",
                insight: "Kadar glukosa > 126 mg/dL menunjukkan proporsi kasus stroke yang lebih padat.",
              },
              {
                key: "bmi",
                title: "Distribusi Indeks Massa Tubuh (BMI)",
                insight: "Sebagian besar pasien berada pada rentang BMI normal hingga kelebihan berat badan (25–35).",
              },
            ].map((hist) => (
              <Card key={hist.key}>
                <CardHeader>
                  <CardTitle className="text-sm">{hist.title}</CardTitle>
                  <CardDescription className="text-xs">{hist.insight}</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={data.histograms[hist.key] || []}
                        margin={{ top: 4, right: 8, left: -16, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" vertical={false} strokeOpacity={0.2} />
                        <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip content={<CustomChartTooltip />} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar
                          dataKey="non_stroke"
                          name="Non-Stroke"
                          stackId="a"
                          fill="#94a3b8"
                          radius={[0, 0, 0, 0]}
                        />
                        <Bar
                          dataKey="stroke"
                          name="Stroke"
                          stackId="a"
                          fill="#e11d48"
                          radius={[6, 6, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Baris 3: Ringkasan Semua Kategori + Heatmap Korelasi Numerik */}
          <div className="grid gap-5 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Heatmap Korelasi Fitur Numerik & Biner</CardTitle>
                <CardDescription>
                  Usia memiliki korelasi positif paling kuat terhadap kejadian stroke
                  dibanding fitur numerik lainnya.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {data.correlation_matrix.length === 0 ? (
                  <p className="text-sm text-slate-500">
                    Data terlalu sedikit untuk menghitung korelasi.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-center text-xs">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-slate-500">Fitur</th>
                          {Object.keys(data.correlation_matrix[0].values).map((col) => (
                            <th key={col} className="p-2 font-medium text-slate-600 dark:text-slate-300">
                              {col}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {data.correlation_matrix.map((row) => (
                          <tr key={row.row}>
                            <td className="p-2 text-left font-medium text-slate-700 dark:text-slate-200">
                              {row.row}
                            </td>
                            {Object.entries(row.values).map(([col, val]) => {
                              const abs = Math.abs(val);
                              const bg =
                                val >= 0
                                  ? `rgba(13, 148, 136, ${Math.min(0.85, 0.12 + abs * 0.75)})`
                                  : `rgba(225, 29, 72, ${Math.min(0.75, 0.12 + abs * 0.65)})`;
                              return (
                                <td
                                  key={col}
                                  style={{ backgroundColor: bg }}
                                  className="rounded border border-white/60 p-2 font-semibold text-slate-900 dark:border-slate-900 dark:text-white"
                                >
                                  {val.toFixed(2)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Ringkasan Tingkat Stroke Semua Kategori</CardTitle>
                <CardDescription>
                  Perbandingan cepat proporsi stroke di seluruh variabel kategorikal pada
                  filter aktif.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-72 space-y-3 overflow-y-auto pr-1 text-xs">
                  {Object.entries(data.categorical_rates).map(([col, rows]) => (
                    <div key={col} className="rounded-xl border border-slate-100 p-3 dark:border-slate-800">
                      <p className="mb-2 font-semibold text-slate-800 dark:text-slate-200">
                        {CATEGORY_TITLES[col]?.title.replace("Tingkat Stroke Menurut ", "") || col}
                      </p>
                      <div className="space-y-1.5">
                        {rows.map((r) => (
                          <div key={r.category} className="flex items-center justify-between gap-2">
                            <span className="text-slate-600 dark:text-slate-300">
                              {r.label} ({r.stroke_count}/{r.total})
                            </span>
                            <div className="flex items-center gap-2">
                              <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                                <div
                                  className="h-full rounded-full bg-teal-600 dark:bg-teal-400"
                                  style={{ width: `${Math.min(100, r.stroke_rate * 4)}%` }}
                                />
                              </div>
                              <span className="w-12 text-right font-semibold">
                                {r.stroke_rate}%
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
