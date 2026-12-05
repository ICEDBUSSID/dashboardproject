"""
Modul evaluasi model untuk proyek StrokeSight.
Menghitung metrik klasifikasi imbalanced (Precision, Recall, F1, ROC-AUC, PR-AUC),
kurva ROC, Precision-Recall, Calibration Curve, Confusion Matrix, Feature Importance,
dan nilai SHAP untuk XGBoost.
"""

from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve

try:
    import shap  # type: ignore
except Exception:
    shap = None


class XGBNativeTreeShap:
    """
    Wrapper TreeSHAP menggunakan pred_contribs=True bawaan C++ XGBoost.
    Menghasilkan nilai SHAP identik dengan shap.TreeExplainer tanpa bergantung pada numba.
    """

    def __init__(self, xgb_classifier: Any):
        self.booster = xgb_classifier.get_booster()

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        """Mengembalikan matriks kontribusi SHAP berukuran (n_samples, n_features)."""
        dmat = xgb.DMatrix(X)
        contribs = self.booster.predict(dmat, pred_contribs=True)
        # Kolom terakhir adalah base/expected value (bias), sisanya nilai SHAP tiap fitur
        return contribs[:, :-1]
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Pemetaan nama fitur hasil OneHotEncoder ke fitur asli berbahasa Indonesia
BASE_FEATURE_LABELS: Dict[str, str] = {
    "age": "Usia",
    "avg_glucose_level": "Kadar Glukosa Rata-rata",
    "bmi": "Indeks Massa Tubuh (BMI)",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit Jantung",
    "gender": "Jenis Kelamin",
    "ever_married": "Status Pernikahan",
    "work_type": "Jenis Pekerjaan",
    "Residence_type": "Tipe Tempat Tinggal",
    "smoking_status": "Status Merokok",
}


def map_transformed_to_base(feature_name: str) -> str:
    """Memetakan nama fitur tertransformasi (mis. smoking_status_smokes) ke nama dasar."""
    if feature_name in BASE_FEATURE_LABELS:
        return feature_name
    for base in BASE_FEATURE_LABELS:
        if feature_name.startswith(f"{base}_"):
            return base
    return feature_name


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> List[Dict[str, float]]:
    """Mengurangi jumlah titik kurva agar ukuran JSON ringkas namun tetap halus."""
    n = len(x)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in indices]


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mencari threshold probabilitas yang memaksimalkan F1 pada kelas positif."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return round(float(thresholds[best_idx]), 4)


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float | None = None,
) -> Dict[str, Any]:
    """
    Mengevaluasi model pada test set.
    Mengembalikan metrik ringkas, confusion matrix, kurva ROC, PR, dan kalibrasi.
    """
    y_true = np.asarray(y_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Gunakan threshold default 0.5 atau threshold optimal F1 jika diminta
    used_threshold = 0.5 if threshold is None else float(threshold)
    y_pred = (y_prob >= used_threshold).astype(int)

    # Hitung juga metrik pada threshold optimal F1 sebagai referensi imbalanced
    opt_threshold = find_optimal_f1_threshold(y_true, y_prob)
    y_pred_opt = (y_prob >= opt_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn_o, fp_o, fn_o, tp_o = confusion_matrix(y_true, y_pred_opt, labels=[0, 1]).ravel()

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    # Kurva kalibrasi (8 bin seragam agar tiap bin cukup representatif)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="uniform")
    calibration_points = [
        {"mean_predicted": round(float(p), 4), "fraction_positive": round(float(t), 4)}
        for p, t in zip(prob_pred, prob_true)
    ]

    return {
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
            "threshold": round(used_threshold, 4),
        },
        "optimal_threshold_metrics": {
            "threshold": opt_threshold,
            "accuracy": round(float(accuracy_score(y_true, y_pred_opt)), 4),
            "precision": round(float(precision_score(y_true, y_pred_opt, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred_opt, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred_opt, zero_division=0)), 4),
            "confusion_matrix": [[int(tn_o), int(fp_o)], [int(fn_o), int(tp_o)]],
        },
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(rec_curve[::-1], prec_curve[::-1]),
        "calibration_curve": calibration_points,
    }


def aggregate_by_base_feature(
    feature_names: List[str],
    scores: np.ndarray,
) -> List[Dict[str, Any]]:
    """Mengagregasi skor fitur one-hot kembali ke 10 fitur utama pasien."""
    grouped: Dict[str, float] = {}
    for fname, val in zip(feature_names, scores):
        base = map_transformed_to_base(fname)
        grouped[base] = grouped.get(base, 0.0) + float(val)

    total = sum(grouped.values()) or 1.0
    result = [
        {
            "feature": base,
            "label": BASE_FEATURE_LABELS.get(base, base),
            "importance": round(val, 6),
            "importance_percent": round((val / total) * 100, 2),
        }
        for base, val in grouped.items()
    ]
    result.sort(key=lambda item: item["importance"], reverse=True)
    return result


def compute_shap_summary(
    xgb_classifier: Any,
    preprocessor: Any,
    X_test: pd.DataFrame,
    feature_names: List[str],
    max_samples: int = 300,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Menghitung nilai SHAP menggunakan TreeExplainer untuk model XGBoost.
    Mengembalikan objek explainer dan ringkasan global untuk visualisasi dashboard.
    """
    X_trans = preprocessor.transform(X_test)
    if len(X_trans) > max_samples:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(X_trans), size=max_samples, replace=False)
        X_sample = X_trans[sample_idx]
    else:
        X_sample = X_trans

    if shap is not None:
        explainer: Any = shap.TreeExplainer(xgb_classifier)
    else:
        explainer = XGBNativeTreeShap(xgb_classifier)
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_signed_shap = np.mean(shap_vals, axis=0)

    # Ringkasan per fitur tertransformasi (top 12)
    detailed = []
    for i, fname in enumerate(feature_names):
        base = map_transformed_to_base(fname)
        detailed.append(
            {
                "feature": fname,
                "base_feature": base,
                "label": BASE_FEATURE_LABELS.get(base, base),
                "mean_abs_shap": round(float(mean_abs_shap[i]), 6),
                "mean_shap": round(float(mean_signed_shap[i]), 6),
            }
        )
    detailed.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    # Ringkasan agregat ke 10 fitur utama pasien
    aggregated = aggregate_by_base_feature(feature_names, mean_abs_shap)

    # Titik ringkasan arah pengaruh (positif/negatif) untuk 8 fitur teratas
    top_detailed = detailed[:10]
    summary_beeswarm = []
    for item in top_detailed:
        idx = feature_names.index(item["feature"])
        vals = X_sample[:, idx]
        s_vals = shap_vals[:, idx]
        # Ambil korelasi arah antara nilai fitur dan nilai SHAP
        corr = 0.0
        if np.std(vals) > 1e-9 and np.std(s_vals) > 1e-9:
            corr = float(np.corrcoef(vals, s_vals)[0, 1])
        summary_beeswarm.append(
            {
                "feature": item["feature"],
                "label": item["label"],
                "mean_abs_shap": item["mean_abs_shap"],
                "direction": "meningkatkan" if corr >= 0 else "menurunkan",
                "correlation": round(corr, 3),
                "min_shap": round(float(np.min(s_vals)), 4),
                "max_shap": round(float(np.max(s_vals)), 4),
            }
        )

    return explainer, {
        "aggregated": aggregated,
        "detailed_top": detailed[:15],
        "summary_directions": summary_beeswarm,
    }
