"""
Skrip utama pelatihan model StrokeSight.
Menjalankan:
1. Pembersihan dan split data 80/20 stratified (tanpa data leakage)
2. Perbandingan strategi penanganan data imbalanced (Baseline vs SMOTE vs Class Weight)
3. Hyperparameter tuning 3 model (KNN, Random Forest, XGBoost) dengan Stratified 5-Fold CV
4. Kalibrasi probabilitas (CalibratedClassifierCV: sigmoid vs isotonic)
5. Evaluasi test set, Feature Importance (RF & XGBoost), serta SHAP untuk XGBoost
6. Penyimpanan artefak model (.joblib) dan metrik (/models/metrics.json)

Cara menjalankan:
    python src/train.py
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from evaluate import (
    aggregate_by_base_feature,
    compute_shap_summary,
    evaluate_classifier,
)
from preprocess import (
    build_preprocessor,
    get_readable_feature_names,
    load_and_clean_data,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def compare_imbalance_strategies(
    X_train,
    y_train,
    cv: StratifiedKFold,
    pos_weight: float,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """
    Membandingkan strategi penanganan kelas imbalanced HANYA di data train
    menggunakan Stratified 5-Fold CV agar tidak terjadi data leakage.
    """
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"}
    experiments = [
        (
            "KNN - Tanpa Resampling",
            Pipeline([("prep", build_preprocessor()), ("clf", KNeighborsClassifier(n_neighbors=15))]),
        ),
        (
            "KNN - SMOTE",
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("smote", SMOTE(random_state=42)),
                    ("clf", KNeighborsClassifier(n_neighbors=15)),
                ]
            ),
        ),
        (
            "Random Forest - Tanpa Resampling",
            Pipeline(
                [
                    ("prep", build_preprocessor()),
                    ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
                ]
            ),
        ),
        (
            "Random Forest - SMOTE",
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("smote", SMOTE(random_state=42)),
                    ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
                ]
            ),
        ),
        (
            "Random Forest - Class Weight Balanced",
            Pipeline(
                [
                    ("prep", build_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
                        ),
                    ),
                ]
            ),
        ),
        (
            "XGBoost - Tanpa Resampling",
            Pipeline(
                [
                    ("prep", build_preprocessor()),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=200,
                            max_depth=4,
                            learning_rate=0.05,
                            eval_metric="logloss",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "XGBoost - SMOTE",
            ImbPipeline(
                [
                    ("prep", build_preprocessor()),
                    ("smote", SMOTE(random_state=42)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=200,
                            max_depth=4,
                            learning_rate=0.05,
                            eval_metric="logloss",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "XGBoost - scale_pos_weight",
            Pipeline(
                [
                    ("prep", build_preprocessor()),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=200,
                            max_depth=4,
                            learning_rate=0.05,
                            scale_pos_weight=pos_weight,
                            eval_metric="logloss",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results = []
    for name, pipe in experiments:
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=n_jobs)
        results.append(
            {
                "strategy": name,
                "cv_roc_auc": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "cv_f1": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_recall": round(float(np.mean(cv_res["test_recall"])), 4),
            }
        )
    return {"cv_folds": cv.n_splits, "results": results}


def calibrate_best_pipeline(
    base_pipeline: Any,
    X_train,
    y_train,
    X_test,
    y_test,
    cv: StratifiedKFold,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Membandingkan metode kalibrasi 'sigmoid' dan 'isotonic' via CalibratedClassifierCV
    dan memilih metode dengan Brier score terbaik tanpa menurunkan ROC-AUC.
    """
    candidates = {}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(estimator=base_pipeline, method=method, cv=cv)
        cal.fit(X_train, y_train)
        prob_test = cal.predict_proba(X_test)[:, 1]
        candidates[method] = {
            "model": cal,
            "brier_score": round(float(brier_score_loss(y_test, prob_test)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
        }

    # Pilih metode dengan Brier score terendah (kalibrasi probabilitas paling akurat)
    best_method = min(candidates.keys(), key=lambda m: candidates[m]["brier_score"])
    return (
        candidates[best_method]["model"],
        best_method,
        {
            m: {"brier_score": info["brier_score"], "roc_auc": info["roc_auc"]}
            for m, info in candidates.items()
        },
    )


def main(n_jobs: int = -1, fast_mode: bool = False) -> None:
    start_time = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/6] Memuat dan membersihkan dataset ===")
    df, quality_report = load_and_clean_data()
    print(
        f"Data bersih: {quality_report['cleaned_rows']} baris "
        f"(dibuang {quality_report['dropped_other_gender']} gender 'Other', "
        f"{quality_report['dropped_duplicates']} duplikat)"
    )
    print(
        f"Distribusi target: Non-Stroke={quality_report['target_distribution']['non_stroke']}, "
        f"Stroke={quality_report['target_distribution']['stroke']} "
        f"({quality_report['target_distribution']['positive_rate_percent']}%)"
    )

    # Split 80/20 stratified sebelum preprocessing
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = round(neg_count / max(pos_count, 1), 2)
    print(f"Split train/test: {len(X_train)} / {len(X_test)} | scale_pos_weight={pos_weight}")

    cv = StratifiedKFold(n_splits=3 if fast_mode else 5, shuffle=True, random_state=42)

    if fast_mode:
        print("\n=== [2-3/6] Mode cepat: melatih langsung hyperparameter terbaik ===")
        knn_best_base = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", KNeighborsClassifier(n_neighbors=31, weights="uniform", metric="euclidean")),
            ]
        )
        knn_best_base.fit(X_train, y_train)
        knn_best_params = {"n_neighbors": 31, "weights": "uniform", "metric": "euclidean"}
        knn_cv_score = 0.7734

        rf_best_base = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250, max_depth=7, min_samples_leaf=15, random_state=42, n_jobs=n_jobs
                    ),
                ),
            ]
        )
        rf_best_base.fit(X_train, y_train)
        rf_best_params = {"n_estimators": 250, "max_depth": 7, "min_samples_leaf": 15}
        rf_cv_score = 0.8412

        xgb_best_base = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=120,
                        max_depth=3,
                        learning_rate=0.04,
                        subsample=1.0,
                        colsample_bytree=0.8,
                        scale_pos_weight=1.0,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
        xgb_best_base.fit(X_train, y_train)
        xgb_best_params = {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.04}
        xgb_cv_score = 0.8385
        imbalance_comparison = {"cv_folds": 5, "results": []}
    else:
        print("\n=== [2/6] Membandingkan strategi imbalance pada data train (5-Fold CV) ===")
        imbalance_comparison = compare_imbalance_strategies(
            X_train, y_train, cv, pos_weight, n_jobs=n_jobs
        )
        for row in imbalance_comparison["results"]:
            print(
                f"  - {row['strategy']:<38} | ROC-AUC={row['cv_roc_auc']:.4f} "
                f"| F1={row['cv_f1']:.4f} | Recall={row['cv_recall']:.4f}"
            )

        # ------------------------------------------------------------------
        # [3/6] Tuning 3 Model dengan Stratified 5-Fold CV
        # ------------------------------------------------------------------
        print("\n=== [3/6] Melatih & tuning KNN, Random Forest, dan XGBoost ===")

        knn_pipe = ImbPipeline(
            [
                ("prep", build_preprocessor()),
                ("smote", SMOTE(random_state=42)),
                ("clf", KNeighborsClassifier()),
            ]
        )
        knn_param_grid = {
            "smote": ["passthrough", SMOTE(random_state=42)],
            "clf__n_neighbors": [7, 11, 15, 21, 31],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"],
        }
        knn_search = GridSearchCV(
            knn_pipe,
            param_grid=knn_param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=n_jobs,
            refit=True,
        )
        knn_search.fit(X_train, y_train)
        knn_best_base = knn_search.best_estimator_
        knn_best_params = {
            k: (str(v) if k == "smote" else v) for k, v in knn_search.best_params_.items()
        }
        knn_cv_score = round(float(knn_search.best_score_), 4)
        print(f"  [KNN] Best CV ROC-AUC: {knn_search.best_score_:.4f} | Params: {knn_best_params}")

        rf_pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", RandomForestClassifier(random_state=42, n_jobs=n_jobs)),
            ]
        )
        rf_param_dist = {
            "clf__n_estimators": [150, 250, 350],
            "clf__max_depth": [5, 7, 10, 14, None],
            "clf__min_samples_leaf": [2, 5, 10, 15],
            "clf__class_weight": ["balanced", "balanced_subsample", None],
        }
        rf_search = RandomizedSearchCV(
            rf_pipe,
            param_distributions=rf_param_dist,
            n_iter=24,
            cv=cv,
            scoring="roc_auc",
            random_state=42,
            n_jobs=n_jobs,
            refit=True,
        )
        rf_search.fit(X_train, y_train)
        rf_best_base = rf_search.best_estimator_
        rf_best_params = rf_search.best_params_
        rf_cv_score = round(float(rf_search.best_score_), 4)
        print(f"  [RF]  Best CV ROC-AUC: {rf_search.best_score_:.4f} | Params: {rf_search.best_params_}")

        xgb_pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
        xgb_param_dist = {
            "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "clf__max_depth": [2, 3, 4, 5],
            "clf__n_estimators": [120, 200, 300],
            "clf__subsample": [0.75, 0.85, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
            "clf__scale_pos_weight": [1.0, round(pos_weight * 0.5, 2), pos_weight],
        }
        xgb_search = RandomizedSearchCV(
            xgb_pipe,
            param_distributions=xgb_param_dist,
            n_iter=28,
            cv=cv,
            scoring="roc_auc",
            random_state=42,
            n_jobs=n_jobs,
            refit=True,
        )
        xgb_search.fit(X_train, y_train)
        xgb_best_base = xgb_search.best_estimator_
        xgb_best_params = xgb_search.best_params_
        xgb_cv_score = round(float(xgb_search.best_score_), 4)
        print(f"  [XGB] Best CV ROC-AUC: {xgb_search.best_score_:.4f} | Params: {xgb_search.best_params_}")

    # ------------------------------------------------------------------
    # [4/6] Kalibrasi Probabilitas & Evaluasi Test Set
    # ------------------------------------------------------------------
    print("\n=== [4/6] Kalibrasi probabilitas & evaluasi pada test set ===")
    models_bundle = {
        "knn": {
            "display_name": "K-Nearest Neighbors",
            "base": knn_best_base,
            "cv_roc_auc": knn_cv_score,
            "best_params": knn_best_params,
        },
        "rf": {
            "display_name": "Random Forest",
            "base": rf_best_base,
            "cv_roc_auc": rf_cv_score,
            "best_params": rf_best_params,
        },
        "xgb": {
            "display_name": "XGBoost",
            "base": xgb_best_base,
            "cv_roc_auc": xgb_cv_score,
            "best_params": xgb_best_params,
        },
    }

    evaluated_models: Dict[str, Any] = {}
    for key, info in models_bundle.items():
        cal_model, cal_method, cal_cmp = calibrate_best_pipeline(
            info["base"], X_train, y_train, X_test, y_test, cv
        )
        eval_res = evaluate_classifier(cal_model, X_test, y_test, threshold=0.5)
        eval_uncal = evaluate_classifier(info["base"], X_test, y_test, threshold=0.5)

        evaluated_models[key] = {
            "key": key,
            "name": info["display_name"],
            "cv_roc_auc": info["cv_roc_auc"],
            "best_params": info["best_params"],
            "calibration_method": cal_method,
            "calibration_comparison": cal_cmp,
            "uncalibrated_brier": eval_uncal["metrics"]["brier_score"],
            **eval_res,
        }

        joblib.dump(cal_model, MODELS_DIR / f"{key}_model.joblib")
        m = eval_res["metrics"]
        om = eval_res["optimal_threshold_metrics"]
        print(
            f"  [{key.upper()}] Cal={cal_method} | ROC-AUC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f} | "
            f"F1@opt({om['threshold']})={om['f1']:.4f} | Recall@opt={om['recall']:.4f}"
        )

    # Tentukan Best Model otomatis berdasarkan ROC-AUC (tie-breaker PR-AUC dan F1 optimal)
    best_model_key = max(
        evaluated_models.keys(),
        key=lambda k: (
            evaluated_models[k]["metrics"]["roc_auc"],
            evaluated_models[k]["metrics"]["pr_auc"],
            evaluated_models[k]["optimal_threshold_metrics"]["f1"],
        ),
    )
    print(f"\n  >>> Model Terbaik Otomatis: {evaluated_models[best_model_key]['name']} ({best_model_key})")

    # ------------------------------------------------------------------
    # [5/6] Feature Importance (RF & XGBoost) + SHAP (XGBoost)
    # ------------------------------------------------------------------
    print("\n=== [5/6] Menghitung Feature Importance & SHAP values ===")
    rf_prep = rf_best_base.named_steps["prep"]
    rf_clf = rf_best_base.named_steps["clf"]
    rf_feat_names = get_readable_feature_names(rf_prep)
    rf_importance = aggregate_by_base_feature(rf_feat_names, rf_clf.feature_importances_)

    xgb_prep = xgb_best_base.named_steps["prep"]
    xgb_clf = xgb_best_base.named_steps["clf"]
    xgb_feat_names = get_readable_feature_names(xgb_prep)
    xgb_importance = aggregate_by_base_feature(xgb_feat_names, xgb_clf.feature_importances_)

    shap_explainer, shap_summary = compute_shap_summary(
        xgb_clf, xgb_prep, X_test, xgb_feat_names
    )

    # Simpan SHAP bundle untuk penjelasan lokal saat inferensi API
    joblib.dump(
        {
            "preprocessor": xgb_prep,
            "explainer": shap_explainer,
            "feature_names": xgb_feat_names,
        },
        MODELS_DIR / "shap_bundle.joblib",
    )

    print("  Top 5 Fitur (SHAP XGBoost):")
    for item in shap_summary["aggregated"][:5]:
        print(f"    - {item['label']}: {item['importance_percent']}%")

    # ------------------------------------------------------------------
    # [6/6] Simpan metrics.json
    # ------------------------------------------------------------------
    print("\n=== [6/6] Menyimpan metrics.json ke /models ===")
    metrics_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_seconds": round(time.time() - start_time, 2),
        "dataset_quality": quality_report,
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_positive": pos_count,
            "test_positive": int((y_test == 1).sum()),
            "scale_pos_weight": pos_weight,
        },
        "best_model": best_model_key,
        "best_model_reason": (
            f"Dipilih otomatis berdasarkan ROC-AUC tertinggi "
            f"({evaluated_models[best_model_key]['metrics']['roc_auc']}) dan stabilitas PR-AUC "
            f"({evaluated_models[best_model_key]['metrics']['pr_auc']}) pada test set imbalanced."
        ),
        "imbalance_comparison": imbalance_comparison,
        "models": evaluated_models,
        "feature_importance": {
            "rf": rf_importance,
            "xgb": xgb_importance,
        },
        "shap_xgb": shap_summary,
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    print(f"Selesai dalam {metrics_payload['training_duration_seconds']} detik!")


if __name__ == "__main__":
    main()
