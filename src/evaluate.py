"""Model evaluation, error analysis, EDA summary generation, and static report plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    COEFFICIENTS_PATH,
    CONFUSION_MATRIX_PLOT,
    EDA_SUMMARY_PATH,
    ERROR_ANALYSIS_PATH,
    ERROR_ANALYSIS_PLOT,
    MODEL_COMPARISON_PLOT,
    PR_CURVE_PLOT,
    REPORTS_DIR,
    ROC_CURVE_PLOT,
)
from src.predict import _humanize_feature_name
from src.preprocessing import add_engineered_features, clean_telco_data

# ChurnIQ warm neutral + muted teal palette for static report figures
PALETTE = {
    "bg": "#F7F6F2",
    "surface": "#FFFFFF",
    "ink": "#1F2421",
    "muted": "#5A625E",
    "grid": "#E6E3DC",
    "teal": "#1F6E6C",
    "teal_light": "#6CA8A5",
    "terracotta": "#B84A39",
    "amber": "#B7791F",
    "slate": "#7A8682",
}


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["surface"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["ink"],
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Compute core binary classification metrics focusing on the churn class (1)."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_proba)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support_positive": int(tp + fn),
        "support_negative": int(tn + fp),
    }


def compute_curve_data(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    max_points: int = 200,
) -> Dict[str, List[float]]:
    """Compute downsampled ROC and Precision-Recall curve points for JSON storage."""
    fpr, tpr, roc_thresh = roc_curve(y_true, y_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_proba)

    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr, tpr, roc_thresh = fpr[idx], tpr[idx], roc_thresh[idx]
    if len(pr_prec) > max_points:
        idx = np.linspace(0, len(pr_prec) - 1, max_points, dtype=int)
        pr_prec, pr_rec = pr_prec[idx], pr_rec[idx]

    return {
        "roc_fpr": [round(float(x), 4) for x in fpr],
        "roc_tpr": [round(float(x), 4) for x in tpr],
        "roc_thresholds": [
            round(float(x), 4) if np.isfinite(x) else 1.0 for x in roc_thresh
        ],
        "pr_precision": [round(float(x), 4) for x in pr_prec],
        "pr_recall": [round(float(x), 4) for x in pr_rec],
    }


def extract_global_coefficients(model_pipeline, top_n: int = 12) -> Dict[str, Any]:
    """Extract standardized Logistic Regression coefficients for global interpretability."""
    classifier = model_pipeline.named_steps["classifier"]
    preprocessor = model_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_.ravel()

    rows = []
    for name, coef in zip(feature_names, coefs):
        rows.append(
            {
                "feature": str(name),
                "label": _humanize_feature_name(str(name)),
                "coefficient": round(float(coef), 4),
                "odds_ratio": round(float(np.exp(coef)), 4),
            }
        )

    positive = sorted(
        [r for r in rows if r["coefficient"] > 0],
        key=lambda r: r["coefficient"],
        reverse=True,
    )[:top_n]
    negative = sorted(
        [r for r in rows if r["coefficient"] < 0],
        key=lambda r: r["coefficient"],
    )[:top_n]

    return {
        "intercept": round(float(classifier.intercept_[0]), 4),
        "n_features_encoded": len(rows),
        "top_churn_increasing": positive,
        "top_churn_reducing": negative,
        "all_coefficients": sorted(rows, key=lambda r: abs(r["coefficient"]), reverse=True),
    }


def run_error_analysis(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Analyze false positives, false negatives, and segment-level error rates."""
    analysis_df = add_engineered_features(clean_telco_data(X_test, drop_duplicates=False)).reset_index(drop=True)
    analysis_df["actual"] = np.asarray(y_test, dtype=int)
    analysis_df["predicted"] = np.asarray(y_pred, dtype=int)
    analysis_df["churn_prob"] = np.asarray(y_proba, dtype=float)
    analysis_df["SeniorStatus"] = analysis_df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})

    conditions = [
        (analysis_df["actual"] == 1) & (analysis_df["predicted"] == 1),
        (analysis_df["actual"] == 0) & (analysis_df["predicted"] == 0),
        (analysis_df["actual"] == 0) & (analysis_df["predicted"] == 1),
        (analysis_df["actual"] == 1) & (analysis_df["predicted"] == 0),
    ]
    labels = ["TP", "TN", "FP", "FN"]
    analysis_df["outcome"] = np.select(conditions, labels, default="TN")

    # Summary statistics by outcome group
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlyCharge", "ServiceCount", "churn_prob"]
    outcome_summary: Dict[str, Dict[str, Any]] = {}
    for outcome in ["TP", "TN", "FP", "FN"]:
        sub = analysis_df[analysis_df["outcome"] == outcome]
        if sub.empty:
            outcome_summary[outcome] = {"count": 0}
            continue
        stats = {"count": int(len(sub)), "share_pct": round(float(len(sub) / len(analysis_df) * 100), 2)}
        for col in numeric_cols:
            stats[f"{col}_mean"] = round(float(sub[col].mean()), 2)
            stats[f"{col}_median"] = round(float(sub[col].median()), 2)
        outcome_summary[outcome] = stats

    # Segment-level error rates
    segment_cols = [
        "Contract",
        "TenureGroup",
        "InternetService",
        "PaymentMethod",
        "SeniorStatus",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
    ]
    segment_errors: Dict[str, List[Dict[str, Any]]] = {}
    for col in segment_cols:
        records = []
        for val, grp in analysis_df.groupby(col, observed=False):
            n_total = len(grp)
            n_actual_pos = int((grp["actual"] == 1).sum())
            n_actual_neg = int((grp["actual"] == 0).sum())
            n_fp = int((grp["outcome"] == "FP").sum())
            n_fn = int((grp["outcome"] == "FN").sum())
            n_tp = int((grp["outcome"] == "TP").sum())
            n_tn = int((grp["outcome"] == "TN").sum())
            records.append(
                {
                    "segment": str(val),
                    "count": int(n_total),
                    "actual_churn_rate": round(float(n_actual_pos / n_total * 100), 2) if n_total else 0.0,
                    "tp": n_tp,
                    "tn": n_tn,
                    "fp": n_fp,
                    "fn": n_fn,
                    "error_rate": round(float((n_fp + n_fn) / n_total * 100), 2) if n_total else 0.0,
                    "fp_rate": round(float(n_fp / n_actual_neg * 100), 2) if n_actual_neg else 0.0,
                    "fn_rate": round(float(n_fn / n_actual_pos * 100), 2) if n_actual_pos else 0.0,
                }
            )
        segment_errors[col] = sorted(records, key=lambda r: r["error_rate"], reverse=True)

    # Borderline predictions (0.40 - 0.60)
    borderline = analysis_df[(analysis_df["churn_prob"] >= 0.40) & (analysis_df["churn_prob"] <= 0.60)]
    borderline_summary = {
        "count": int(len(borderline)),
        "share_pct": round(float(len(borderline) / len(analysis_df) * 100), 2),
        "error_count": int((borderline["actual"] != borderline["predicted"]).sum()),
        "error_rate": round(
            float((borderline["actual"] != borderline["predicted"]).mean() * 100), 2
        )
        if len(borderline)
        else 0.0,
    }

    return {
        "total_test_samples": int(len(analysis_df)),
        "outcome_summary": outcome_summary,
        "borderline_040_060": borderline_summary,
        "segment_errors": segment_errors,
    }


def generate_eda_summary(processed_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute EDA metrics and segment churn rates directly from the cleaned dataset."""
    df = processed_df.copy()
    df["SeniorStatus"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    churn_bool = (df["Churn"] == "Yes").astype(int)

    total = int(len(df))
    churned = int(churn_bool.sum())
    retained = total - churned

    def _group_table(col: str, order: List[str] | None = None) -> List[Dict[str, Any]]:
        grouped = (
            df.assign(_churn=churn_bool)
            .groupby(col, observed=False)
            .agg(
                customers=("_churn", "count"),
                churned=("_churn", "sum"),
                churn_rate=("_churn", lambda s: s.mean() * 100.0),
                avg_monthly_charges=("MonthlyCharges", "mean"),
                avg_tenure=("tenure", "mean"),
            )
            .reset_index()
        )
        grouped["retained"] = grouped["customers"] - grouped["churned"]
        if order:
            grouped["_ord"] = grouped[col].astype(str).map({k: i for i, k in enumerate(order)})
            grouped = grouped.sort_values("_ord").drop(columns=["_ord"])
        else:
            grouped = grouped.sort_values("churn_rate", ascending=False)

        records = []
        for _, r in grouped.iterrows():
            records.append(
                {
                    "segment": str(r[col]),
                    "customers": int(r["customers"]),
                    "churned": int(r["churned"]),
                    "retained": int(r["retained"]),
                    "churn_rate": round(float(r["churn_rate"]), 2),
                    "avg_monthly_charges": round(float(r["avg_monthly_charges"]), 2),
                    "avg_tenure": round(float(r["avg_tenure"]), 1),
                }
            )
        return records

    segments = {
        "Contract": _group_table("Contract", ["Month-to-month", "One year", "Two year"]),
        "TenureGroup": _group_table("TenureGroup", ["0-12", "13-24", "25-48", "49-60", "61-72"]),
        "PaymentMethod": _group_table("PaymentMethod"),
        "InternetService": _group_table("InternetService"),
        "SeniorStatus": _group_table("SeniorStatus", ["Non-Senior", "Senior"]),
        "OnlineSecurity": _group_table("OnlineSecurity"),
        "TechSupport": _group_table("TechSupport"),
        "PaperlessBilling": _group_table("PaperlessBilling"),
    }

    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": retained,
        "overall_churn_rate": round(float(churned / total * 100.0), 2),
        "retention_rate": round(float(retained / total * 100.0), 2),
        "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "avg_tenure_months": round(float(df["tenure"].mean()), 1),
        "monthly_revenue_at_risk": round(float(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()), 2),
        "total_monthly_revenue": round(float(df["MonthlyCharges"].sum()), 2),
        "segments": segments,
    }


def save_evaluation_plots(
    baseline_metrics: Dict[str, Any],
    tuned_metrics: Dict[str, Any],
    baseline_curves: Dict[str, List[float]],
    tuned_curves: Dict[str, List[float]],
    error_analysis: Dict[str, Any],
    selected_name: str,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Render and persist static PNG charts for reports and README documentation."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    _apply_plot_style()

    # 1. Confusion matrix (selected model)
    chosen = tuned_metrics if "Tuned" in selected_name else baseline_metrics
    cm_dict = chosen["confusion_matrix"]
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm, cmap=plt.cm.GnBu, alpha=0.88)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Stay", "Predicted Churn"])
    ax.set_yticklabels(["Actual Stay", "Actual Churn"])
    ax.set_title(f"Confusion Matrix — {selected_name} (Test Set)", pad=14)
    labels_grid = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            text_color = "#FFFFFF" if cm[i, j] > cm.max() * 0.55 else PALETTE["ink"]
            ax.text(
                j,
                i,
                f"{labels_grid[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=text_color,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. ROC Curve (baseline vs tuned)
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.plot(
        baseline_curves["roc_fpr"],
        baseline_curves["roc_tpr"],
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=1.9,
        label=f"Baseline LR (AUC = {baseline_metrics['roc_auc']:.4f})",
    )
    ax.plot(
        tuned_curves["roc_fpr"],
        tuned_curves["roc_tpr"],
        color=PALETTE["teal"],
        linewidth=2.4,
        label=f"Tuned LR (AUC = {tuned_metrics['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], color=PALETTE["grid"], linestyle=":", linewidth=1.3, label="Random (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Churn Recall)")
    ax.set_title("ROC Curve — Baseline vs. Tuned Logistic Regression", pad=12)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"])
    fig.tight_layout()
    fig.savefig(ROC_CURVE_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    prevalence = chosen["support_positive"] / (chosen["support_positive"] + chosen["support_negative"])
    ax.plot(
        baseline_curves["pr_recall"],
        baseline_curves["pr_precision"],
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=1.9,
        label=f"Baseline LR (AP = {baseline_metrics['average_precision']:.4f})",
    )
    ax.plot(
        tuned_curves["pr_recall"],
        tuned_curves["pr_precision"],
        color=PALETTE["teal"],
        linewidth=2.4,
        label=f"Tuned LR (AP = {tuned_metrics['average_precision']:.4f})",
    )
    ax.axhline(prevalence, color=PALETTE["amber"], linestyle=":", linewidth=1.4, label=f"No-skill ({prevalence:.2%})")
    ax.set_xlabel("Recall (Churners Captured)")
    ax.set_ylabel("Precision (Flagged Who Actually Churn)")
    ax.set_title("Precision-Recall Curve — Test Set", pad=12)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"])
    fig.tight_layout()
    fig.savefig(PR_CURVE_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Baseline vs Tuned metric comparison
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    base_vals = [baseline_metrics[k] for k in metric_keys]
    tuned_vals = [tuned_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline LR", color=PALETTE["slate"])
    b2 = ax.bar(x + width / 2, tuned_vals, width, label="Tuned LR", color=PALETTE["teal"])
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison — Test Set", pad=12)
    ax.grid(axis="y", alpha=0.6)
    for bar_group in (b1, b2):
        for bar in bar_group:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=PALETTE["ink"],
            )
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"])
    fig.tight_layout()
    fig.savefig(MODEL_COMPARISON_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Error analysis by Contract & TenureGroup
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for ax, col, title in [
        (axes[0], "Contract", "Error Rates by Contract"),
        (axes[1], "TenureGroup", "Error Rates by Tenure Group (months)"),
    ]:
        rows = error_analysis["segment_errors"][col]
        if col == "TenureGroup":
            order = {"0-12": 0, "13-24": 1, "25-48": 2, "49-60": 3, "61-72": 4}
            rows = sorted(rows, key=lambda r: order.get(r["segment"], 99))
        labels = [r["segment"] for r in rows]
        fp_rates = [r["fp_rate"] for r in rows]
        fn_rates = [r["fn_rate"] for r in rows]
        xx = np.arange(len(labels))
        w = 0.36
        ax.bar(xx - w / 2, fp_rates, w, label="False Positive Rate", color=PALETTE["amber"])
        ax.bar(xx + w / 2, fn_rates, w, label="False Negative Rate", color=PALETTE["terracotta"])
        ax.set_xticks(xx)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Rate (%)")
        ax.set_title(title, pad=10)
        ax.grid(axis="y", alpha=0.6)
        ax.legend(fontsize=8.5, frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["grid"])
    fig.tight_layout()
    fig.savefig(ERROR_ANALYSIS_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_evaluation_reports(
    y_test: pd.Series,
    y_pred_selected: np.ndarray,
    metrics_payload: Dict[str, Any],
    error_analysis: Dict[str, Any],
    coefficients: Dict[str, Any],
    eda_summary: Dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Write all structured JSON and text reports to disk."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(ERROR_ANALYSIS_PATH, "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)

    with open(COEFFICIENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(coefficients, f, indent=2)

    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    report_text = classification_report(
        y_test,
        y_pred_selected,
        target_names=["Retained (No)", "Churned (Yes)"],
        digits=4,
    )
    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Selected Deployed Model: {metrics_payload['selected_model']}\n")
        f.write(f"Selection Criterion (CV only): {metrics_payload['selection_criterion']}\n")
        f.write("=" * 64 + "\n\n")
        f.write(report_text)
