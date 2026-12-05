// Konfigurasi terpusat seluruh field formulir Prediksi Risiko.
// Dipakai oleh komponen form, panel panduan, dan referensi chatbot.

export const FIELD_GROUPS = [
  {
    id: "A",
    title: "A. Data Demografis",
    subtitle: "Informasi dasar usia, jenis kelamin, dan latar belakang sosial pasien.",
  },
  {
    id: "B",
    title: "B. Rekam Medis",
    subtitle: "Riwayat penyakit dan indikator klinis utama yang memengaruhi risiko stroke.",
  },
  {
    id: "C",
    title: "C. Gaya Hidup",
    subtitle: "Kebiasaan harian yang berkontribusi terhadap kesehatan pembuluh darah.",
  },
];

export const FORM_FIELDS = [
  {
    name: "gender",
    group: "A",
    label: "Jenis Kelamin",
    icon: "User",
    type: "radio",
    helperText: "Pilih jenis kelamin biologis pasien.",
    description:
      "Jenis kelamin biologis pasien. Kategori 'Other' tidak tersedia karena hanya terdapat 1 data di dataset.",
    criteria: "Pilihan: Laki-laki (Male) atau Perempuan (Female).",
    options: [
      { value: "Male", label: "Laki-laki" },
      { value: "Female", label: "Perempuan" },
    ],
  },
  {
    name: "age",
    group: "A",
    label: "Usia (Tahun)",
    icon: "Calendar",
    type: "slider_number",
    min: 1,
    max: 100,
    step: 1,
    unit: "tahun",
    helperText: "Rentang valid 1–100 tahun.",
    description:
      "Usia pasien saat ini. Usia adalah salah satu faktor risiko stroke terkuat; risiko meningkat tajam setelah usia 55 tahun.",
    criteria: "Rentang: 1 hingga 100 tahun. Risiko naik signifikan pada usia > 55 tahun.",
  },
  {
    name: "ever_married",
    group: "A",
    label: "Status Pernikahan",
    icon: "HeartHandshake",
    type: "radio",
    helperText: "Status pernikahan pasien saat ini atau sebelumnya.",
    description:
      "Apakah pasien pernah menikah. Di dataset ini berkorelasi dengan usia, bukan faktor medis langsung.",
    criteria: "Pernah/Sedang Menikah (Yes) atau Belum Pernah Menikah (No).",
    options: [
      { value: "Yes", label: "Pernah/Sedang Menikah" },
      { value: "No", label: "Belum Pernah Menikah" },
    ],
  },
  {
    name: "Residence_type",
    group: "A",
    label: "Tipe Tempat Tinggal",
    icon: "MapPin",
    type: "radio",
    helperText: "Lingkungan domisili utama pasien.",
    description: "Lingkungan tempat tinggal utama pasien.",
    criteria: "Perkotaan (Urban) atau Pedesaan (Rural).",
    options: [
      { value: "Urban", label: "Perkotaan" },
      { value: "Rural", label: "Pedesaan" },
    ],
  },
  {
    name: "work_type",
    group: "A",
    label: "Jenis Pekerjaan",
    icon: "Briefcase",
    type: "select",
    helperText: "Kategori pekerjaan utama pasien.",
    description: "Kategori pekerjaan utama atau aktivitas harian pasien.",
    criteria:
      "Swasta (Private), Wiraswasta (Self-employed), Pegawai Negeri/Pemerintah (Govt_job), Anak-anak (children), atau Belum Pernah Bekerja (Never_worked).",
    options: [
      { value: "Private", label: "Swasta (Private)" },
      { value: "Self-employed", label: "Wiraswasta (Self-employed)" },
      { value: "Govt_job", label: "Pegawai Negeri/Pemerintah (Govt_job)" },
      { value: "children", label: "Anak-anak (children)" },
      { value: "Never_worked", label: "Belum Pernah Bekerja (Never_worked)" },
    ],
  },
  {
    name: "hypertension",
    group: "B",
    label: "Hipertensi",
    icon: "Activity",
    type: "binary",
    helperText: "Riwayat diagnosis tekanan darah tinggi.",
    description: "Apakah pasien pernah didiagnosis tekanan darah tinggi.",
    criteria:
      "Tekanan darah ≥ 140/90 mmHg pada pengukuran berulang atau sedang mengonsumsi obat antihipertensi.",
    options: [
      { value: 0, label: "Tidak (0)" },
      { value: 1, label: "Ya (1)" },
    ],
  },
  {
    name: "heart_disease",
    group: "B",
    label: "Penyakit Jantung",
    icon: "HeartPulse",
    type: "binary",
    helperText: "Riwayat gagal jantung, koroner, atau fibrilasi atrium.",
    description:
      "Riwayat penyakit jantung (mis. gagal jantung, penyakit jantung koroner, fibrilasi atrium).",
    criteria: "Pilih Ya (1) jika pernah didiagnosis dokter memiliki gangguan jantung.",
    options: [
      { value: 0, label: "Tidak (0)" },
      { value: 1, label: "Ya (1)" },
    ],
  },
  {
    name: "avg_glucose_level",
    group: "B",
    label: "Rata-rata Kadar Glukosa Darah",
    icon: "Droplet",
    type: "number",
    min: 50,
    max: 300,
    step: 0.1,
    unit: "mg/dL",
    helperText: "Rentang valid 50–300 mg/dL.",
    description: "Rata-rata kadar gula darah pasien dalam mg/dL.",
    criteria:
      "< 100 mg/dL: Normal (hijau) · 100–125 mg/dL: Pra-diabetes (kuning) · ≥ 126 mg/dL: Diabetes / tinggi (merah).",
  },
  {
    name: "bmi",
    group: "B",
    label: "Indeks Massa Tubuh (BMI)",
    icon: "Scale",
    type: "bmi",
    min: 10,
    max: 70,
    step: 0.1,
    unit: "kg/m²",
    helperText: "Isi BMI langsung (10–70) atau hitung dari tinggi & berat badan.",
    description: "Rasio berat terhadap tinggi badan (kg/m²).",
    criteria:
      "< 18,5: Kurus · 18,5–24,9: Normal · 25–29,9: Kelebihan berat badan · ≥ 30: Obesitas.",
  },
  {
    name: "smoking_status",
    group: "C",
    label: "Status Merokok",
    icon: "Cigarette",
    type: "select",
    helperText: "Riwayat kebiasaan merokok pasien.",
    description:
      "Riwayat kebiasaan merokok pasien. 'Tidak Diketahui' dipakai bila informasi tidak tersedia; kategori ini asli di dataset dan tetap dihitung model.",
    criteria:
      "Tidak Pernah Merokok (never smoked), Mantan Perokok (formerly smoked), Perokok Aktif (smokes), atau Tidak Diketahui (Unknown).",
    options: [
      { value: "never smoked", label: "Tidak Pernah Merokok" },
      { value: "formerly smoked", label: "Mantan Perokok" },
      { value: "smokes", label: "Perokok Aktif" },
      { value: "Unknown", label: "Tidak Diketahui" },
    ],
  },
];

export function getGlucoseBadge(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || value === "" || value === null) return null;
  if (num < 100) {
    return {
      label: "Normal (< 100 mg/dL)",
      tone: "green",
    };
  }
  if (num < 126) {
    return {
      label: "Pra-diabetes (100–125 mg/dL)",
      tone: "yellow",
    };
  }
  return {
    label: "Diabetes / Tinggi (≥ 126 mg/dL)",
    tone: "red",
  };
}

export function getBmiBadge(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || value === "" || value === null) return null;
  if (num < 18.5) {
    return { label: "Kurus (< 18,5)", tone: "yellow" };
  }
  if (num < 25) {
    return { label: "Normal (18,5–24,9)", tone: "green" };
  }
  if (num < 30) {
    return { label: "Kelebihan berat badan (25–29,9)", tone: "yellow" };
  }
  return { label: "Obesitas (≥ 30)", tone: "red" };
}

export const EMPTY_FORM_DATA = {
  gender: "",
  age: "",
  ever_married: "",
  Residence_type: "",
  work_type: "",
  hypertension: "",
  heart_disease: "",
  avg_glucose_level: "",
  bmi: "",
  smoking_status: "",
};

export const SAMPLE_PRESETS = [
  {
    id: "young_healthy",
    label: "Dewasa Muda Sehat",
    badge: "Risiko Rendah",
    data: {
      gender: "Female",
      age: 26,
      ever_married: "No",
      Residence_type: "Urban",
      work_type: "Private",
      hypertension: 0,
      heart_disease: 0,
      avg_glucose_level: 86.5,
      bmi: 21.8,
      smoking_status: "never smoked",
    },
  },
  {
    id: "middle_moderate",
    label: "Paruh Baya Risiko Sedang",
    badge: "Risiko Sedang",
    data: {
      gender: "Male",
      age: 60,
      ever_married: "Yes",
      Residence_type: "Urban",
      work_type: "Govt_job",
      hypertension: 1,
      heart_disease: 0,
      avg_glucose_level: 135.0,
      bmi: 28.4,
      smoking_status: "formerly smoked",
    },
  },
  {
    id: "elderly_high",
    label: "Lansia Risiko Tinggi",
    badge: "Risiko Tinggi",
    data: {
      gender: "Male",
      age: 74,
      ever_married: "Yes",
      Residence_type: "Rural",
      work_type: "Self-employed",
      hypertension: 1,
      heart_disease: 1,
      avg_glucose_level: 218.4,
      bmi: 31.8,
      smoking_status: "smokes",
    },
  },
];

export function validateFormData(data) {
  const errors = {};
  if (!["Male", "Female"].includes(data.gender)) {
    errors.gender = "Pilih jenis kelamin.";
  }
  const age = Number(data.age);
  if (data.age === "" || !Number.isFinite(age) || age < 1 || age > 100) {
    errors.age = "Usia harus antara 1 hingga 100 tahun.";
  }
  if (!["Yes", "No"].includes(data.ever_married)) {
    errors.ever_married = "Pilih status pernikahan.";
  }
  if (!["Urban", "Rural"].includes(data.Residence_type)) {
    errors.Residence_type = "Pilih tipe tempat tinggal.";
  }
  if (
    !["Private", "Self-employed", "Govt_job", "children", "Never_worked"].includes(
      data.work_type
    )
  ) {
    errors.work_type = "Pilih jenis pekerjaan.";
  }
  if (![0, 1].includes(Number(data.hypertension)) || data.hypertension === "") {
    errors.hypertension = "Pilih status hipertensi.";
  }
  if (![0, 1].includes(Number(data.heart_disease)) || data.heart_disease === "") {
    errors.heart_disease = "Pilih status penyakit jantung.";
  }
  const gluc = Number(data.avg_glucose_level);
  if (
    data.avg_glucose_level === "" ||
    !Number.isFinite(gluc) ||
    gluc < 50 ||
    gluc > 300
  ) {
    errors.avg_glucose_level = "Kadar glukosa harus antara 50 hingga 300 mg/dL.";
  }
  const bmi = Number(data.bmi);
  if (data.bmi === "" || !Number.isFinite(bmi) || bmi < 10 || bmi > 70) {
    errors.bmi = "BMI harus antara 10 hingga 70 kg/m².";
  }
  if (
    !["never smoked", "formerly smoked", "smokes", "Unknown"].includes(
      data.smoking_status
    )
  ) {
    errors.smoking_status = "Pilih status merokok.";
  }
  return errors;
}
