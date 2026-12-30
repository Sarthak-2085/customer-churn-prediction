"""End-to-end training pipeline for Customer Churn Prediction using Logistic Regression.

Steps performed:
1. Load raw Telco CSV, clean data, save processed dataset to data/processed/.
2. Perform a reproducible stratified 80/20 train/test split (test set held out).
3. Compare Baseline LR (raw features) vs Feature-Engineered LR via stratified 5-fold CV.
4. Run GridSearchCV hyperparameter tuning for Logistic Regression on CV ROC-AUC.
5. Select the final model strictly using CV performance (never test-set performance).
6. Compute an out-of-fold threshold trade-off table on the training set.
7. Run final evaluation and error analysis on the untouched held-out test set.
8. Save fitted joblib pipelines, JSON/text reports, and static diagnostic plots.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from src.config import (
    BASELINE_MODEL_PATH,
    CV_FOLDS,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TEST_SIZE,
    TUNED_MODEL_PATH,
)
from src.evaluate import (
    compute_classification_metrics,
    compute_curve_data,
    extract_global_coefficients,
    generate_eda_summary,
    run_error_analysis,
    save_evaluation_plots,
    write_evaluation_reports,
)
from src.preprocessing import (
    build_pipeline_steps,
    prepare_features_and_target,
    save_processed_data,
    stratified_split,
)


def _summarize_cv(cv_results: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {
        "roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "roc_auc_std": round(float(np.std(cv_results["test_roc_auc"])), 4),
        "f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
        "recall_mean": round(float(np.mean(cv_results["test_recall"])), 4),
        "precision_mean": round(float(np.mean(cv_results["test_precision"])), 4),
        "accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
    }


def _compute_oof_threshold_table(
    pipeline: Pipeline,
    X_train,
    y_train,
    cv: StratifiedKFold,
) -> List[Dict[str, float]]:
    """Evaluate decision thresholds using out-of-fold probabilities on training data."""
    oof_probs = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    rows = []
    for threshold in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        preds = (oof_probs >= threshold).astype(int)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "accuracy": round(float(accuracy_score(y_train, preds)), 4),
                "precision": round(float(precision_score(y_train, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_train, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_train, preds, zero_division=0)), 4),
                "predicted_churn_rate": round(float(np.mean(preds) * 100.0), 2),
            }
        )
    return rows


def train_and_evaluate() -> Dict[str, Any]:
    start_time = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading, cleaning, and saving processed dataset...")
    processed_df = save_processed_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)
    print(f"   Saved cleaned dataset: {PROCESSED_DATA_PATH} ({processed_df.shape[0]:,} rows, {processed_df.shape[1]} cols)")

    X, y = prepare_features_and_target(processed_df)
    X_train, X_test, y_train, y_test = stratified_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(
        f"2. Stratified split: train={len(X_train):,} ({y_train.mean()*100:.2f}% churn) | "
        f"test={len(X_test):,} ({y_test.mean()*100:.2f}% churn)"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "f1", "recall", "precision", "accuracy"]

    # Baseline Logistic Regression (raw cleaned features, default regularization)
    print("3. Cross-validating Baseline Logistic Regression (raw features)...")
    baseline_pipeline = Pipeline(
        steps=build_pipeline_steps(use_engineered=False)
        + [("classifier", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE))]
    )
    baseline_cv = _summarize_cv(
        cross_validate(baseline_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    )
    print(
        f"   Baseline CV -> ROC-AUC: {baseline_cv['roc_auc_mean']:.4f} ± {baseline_cv['roc_auc_std']:.4f} | "
        f"F1: {baseline_cv['f1_mean']:.4f} | Recall: {baseline_cv['recall_mean']:.4f}"
    )

    # Feature-Engineered Logistic Regression (default params) — verifies feature engineering impact
    print("4. Cross-validating Feature-Engineered Logistic Regression (default params)...")
    eng_default_pipeline = Pipeline(
        steps=build_pipeline_steps(use_engineered=True)
        + [("classifier", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE))]
    )
    eng_default_cv = _summarize_cv(
        cross_validate(eng_default_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    )
    print(
        f"   Engineered CV -> ROC-AUC: {eng_default_cv['roc_auc_mean']:.4f} ± {eng_default_cv['roc_auc_std']:.4f} | "
        f"F1: {eng_default_cv['f1_mean']:.4f} | Recall: {eng_default_cv['recall_mean']:.4f}"
    )

    # Choose feature set for tuning strictly on CV ROC-AUC
    use_eng_for_tuning = eng_default_cv["roc_auc_mean"] >= baseline_cv["roc_auc_mean"]
    print(
        f"   Feature engineering kept for tuning: {use_eng_for_tuning} "
        f"(delta ROC-AUC: {eng_default_cv['roc_auc_mean'] - baseline_cv['roc_auc_mean']:+.4f})"
    )

    # Hyperparameter tuning via GridSearchCV (sklearn 1.9 uses l1_ratio instead of deprecated penalty)
    print("5. Running GridSearchCV for Tuned Logistic Regression...")
    tune_base = Pipeline(
        steps=build_pipeline_steps(use_engineered=use_eng_for_tuning)
        + [("classifier", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))]
    )
    param_grid = [
        {
            "classifier__solver": ["lbfgs"],
            "classifier__l1_ratio": [0.0],
            "classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        {
            "classifier__solver": ["liblinear"],
            "classifier__l1_ratio": [1.0],
            "classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        {
            "classifier__solver": ["saga"],
            "classifier__l1_ratio": [0.5],
            "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
            "classifier__class_weight": [None, "balanced"],
        },
    ]

    grid = GridSearchCV(
        estimator=tune_base,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit="roc_auc",
        n_jobs=-1,
        return_train_score=False,
    )
    grid.fit(X_train, y_train)

    best_idx = grid.best_index_
    tuned_cv = {
        "roc_auc_mean": round(float(grid.cv_results_["mean_test_roc_auc"][best_idx]), 4),
        "roc_auc_std": round(float(grid.cv_results_["std_test_roc_auc"][best_idx]), 4),
        "f1_mean": round(float(grid.cv_results_["mean_test_f1"][best_idx]), 4),
        "recall_mean": round(float(grid.cv_results_["mean_test_recall"][best_idx]), 4),
        "precision_mean": round(float(grid.cv_results_["mean_test_precision"][best_idx]), 4),
        "accuracy_mean": round(float(grid.cv_results_["mean_test_accuracy"][best_idx]), 4),
    }
    best_params = {
        k.replace("classifier__", ""): v for k, v in grid.best_params_.items()
    }
    print(f"   Best params: {best_params}")
    print(
        f"   Tuned CV -> ROC-AUC: {tuned_cv['roc_auc_mean']:.4f} ± {tuned_cv['roc_auc_std']:.4f} | "
        f"F1: {tuned_cv['f1_mean']:.4f} | Recall: {tuned_cv['recall_mean']:.4f}"
    )

    # Top 5 GridSearchCV candidates for transparency
    top_order = np.argsort(grid.cv_results_["mean_test_roc_auc"])[::-1][:5]
    top_candidates = []
    for idx in top_order:
        p = {k.replace("classifier__", ""): v for k, v in grid.cv_results_["params"][idx].items()}
        top_candidates.append(
            {
                "params": p,
                "cv_roc_auc": round(float(grid.cv_results_["mean_test_roc_auc"][idx]), 4),
                "cv_f1": round(float(grid.cv_results_["mean_test_f1"][idx]), 4),
                "cv_recall": round(float(grid.cv_results_["mean_test_recall"][idx]), 4),
                "cv_precision": round(float(grid.cv_results_["mean_test_precision"][idx]), 4),
            }
        )

    # Fit baseline on full training set
    baseline_pipeline.fit(X_train, y_train)
    tuned_pipeline = grid.best_estimator_

    # Model selection strictly from CV ROC-AUC
    if tuned_cv["roc_auc_mean"] >= baseline_cv["roc_auc_mean"]:
        selected_name = "Tuned Logistic Regression"
        selected_pipeline = tuned_pipeline
    else:
        selected_name = "Baseline Logistic Regression"
        selected_pipeline = baseline_pipeline

    # Compute out-of-fold threshold trade-off on training data only
    print("6. Computing out-of-fold threshold trade-off analysis (training set only)...")
    oof_thresholds = _compute_oof_threshold_table(selected_pipeline, X_train, y_train, cv)

    # Recommend balanced F1 threshold from OOF (strictly without touching test set)
    best_oof_f1_row = max(oof_thresholds, key=lambda r: r["f1"])

    # Also build a comparison candidate for class_weight="balanced" vs None on CV
    balanced_best = None
    unweighted_best = None
    for idx in np.argsort(grid.cv_results_["mean_test_roc_auc"])[::-1]:
        cw = grid.cv_results_["params"][idx]["classifier__class_weight"]
        entry = {
            "params": {k.replace("classifier__", ""): v for k, v in grid.cv_results_["params"][idx].items()},
            "cv_roc_auc": round(float(grid.cv_results_["mean_test_roc_auc"][idx]), 4),
            "cv_f1": round(float(grid.cv_results_["mean_test_f1"][idx]), 4),
            "cv_recall": round(float(grid.cv_results_["mean_test_recall"][idx]), 4),
            "cv_precision": round(float(grid.cv_results_["mean_test_precision"][idx]), 4),
            "cv_accuracy": round(float(grid.cv_results_["mean_test_accuracy"][idx]), 4),
        }
        if cw == "balanced" and balanced_best is None:
            balanced_best = entry
        if cw is None and unweighted_best is None:
            unweighted_best = entry
        if balanced_best is not None and unweighted_best is not None:
            break

    # Final evaluation on untouched held-out test set
    print("7. Evaluating models on untouched held-out test set...")
    base_proba = baseline_pipeline.predict_proba(X_test)[:, 1]
    base_pred = (base_proba >= 0.50).astype(int)
    baseline_test = compute_classification_metrics(y_test, base_pred, base_proba)
    baseline_curves = compute_curve_data(y_test, base_proba)

    tuned_proba = tuned_pipeline.predict_proba(X_test)[:, 1]
    tuned_pred = (tuned_proba >= 0.50).astype(int)
    tuned_test = compute_classification_metrics(y_test, tuned_pred, tuned_proba)
    tuned_curves = compute_curve_data(y_test, tuned_proba)

    selected_proba = tuned_proba if selected_name == "Tuned Logistic Regression" else base_proba
    selected_pred = tuned_pred if selected_name == "Tuned Logistic Regression" else base_pred

    print(
        f"   Baseline Test -> Acc: {baseline_test['accuracy']:.4f} | Prec: {baseline_test['precision']:.4f} | "
        f"Rec: {baseline_test['recall']:.4f} | F1: {baseline_test['f1']:.4f} | AUC: {baseline_test['roc_auc']:.4f}"
    )
    print(
        f"   Tuned Test    -> Acc: {tuned_test['accuracy']:.4f} | Prec: {tuned_test['precision']:.4f} | "
        f"Rec: {tuned_test['recall']:.4f} | F1: {tuned_test['f1']:.4f} | AUC: {tuned_test['roc_auc']:.4f}"
    )

    # Error analysis, global coefficients, and EDA summary
    print("8. Running error analysis, extracting coefficients, and generating reports...")
    error_analysis = run_error_analysis(X_test, y_test, selected_pred, selected_proba)
    coefficients = extract_global_coefficients(selected_pipeline, top_n=12)
    eda_summary = generate_eda_summary(processed_df)

    # Save fitted joblib pipelines
    joblib.dump(baseline_pipeline, BASELINE_MODEL_PATH)
    joblib.dump(selected_pipeline, TUNED_MODEL_PATH)
    print(f"   Saved deployed model: {TUNED_MODEL_PATH}")
    print(f"   Saved baseline model: {BASELINE_MODEL_PATH}")

    metrics_payload = {
        "selected_model": selected_name,
        "selection_criterion": "5-fold Stratified CV ROC-AUC (test set untouched until final evaluation)",
        "decision_threshold": 0.50,
        "recommended_oof_f1_threshold": best_oof_f1_row,
        "feature_engineering_used_in_tuned": use_eng_for_tuning,
        "random_state": RANDOM_STATE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "best_params": best_params,
        "baseline": {
            "name": "Baseline Logistic Regression",
            "features": "Raw cleaned features (19 columns)",
            "cv": baseline_cv,
            "test": baseline_test,
            "curves": baseline_curves,
        },
        "engineered_default": {
            "name": "Feature-Engineered Logistic Regression (default)",
            "features": "Raw + 4 engineered features (23 columns)",
            "cv": eng_default_cv,
        },
        "tuned": {
            "name": "Tuned Logistic Regression",
            "features": (
                "Raw + 4 engineered features (23 columns)"
                if use_eng_for_tuning
                else "Raw cleaned features (19 columns)"
            ),
            "params": best_params,
            "cv": tuned_cv,
            "test": tuned_test,
            "curves": tuned_curves,
        },
        "class_weight_comparison_cv": {
            "unweighted_best": unweighted_best,
            "balanced_best": balanced_best,
        },
        "top_cv_candidates": top_candidates,
        "oof_threshold_tradeoff": oof_thresholds,
        "training_seconds": round(float(time.time() - start_time), 2),
    }

    save_evaluation_plots(
        baseline_metrics=baseline_test,
        tuned_metrics=tuned_test,
        baseline_curves=baseline_curves,
        tuned_curves=tuned_curves,
        error_analysis=error_analysis,
        selected_name=selected_name,
        reports_dir=REPORTS_DIR,
    )
    write_evaluation_reports(
        y_test=y_test,
        y_pred_selected=selected_pred,
        metrics_payload=metrics_payload,
        error_analysis=error_analysis,
        coefficients=coefficients,
        eda_summary=eda_summary,
        reports_dir=REPORTS_DIR,
    )

    print(f"Done in {metrics_payload['training_seconds']:.2f}s. Selected model: {selected_name}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
