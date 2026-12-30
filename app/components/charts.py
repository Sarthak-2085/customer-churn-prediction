"""Reusable Plotly visualizations styled for the ChurnIQ design system."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.components.styles import COLORS

_BASE_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", color=COLORS["ink"], size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=16, r=16, t=36, b=16),
    hoverlabel=dict(
        bgcolor=COLORS["surface"],
        bordercolor=COLORS["border"],
        font=dict(color=COLORS["ink"], size=12),
    ),
)


def _apply_layout(fig: go.Figure, title: str = "", height: int = 330, **overrides) -> go.Figure:
    layout = dict(**_BASE_LAYOUT)
    layout["height"] = height
    if title:
        layout["title"] = dict(
            text=title,
            x=0,
            xanchor="left",
            font=dict(size=14, color=COLORS["ink"], family="Plus Jakarta Sans, Inter, sans-serif"),
        )
    layout.update(overrides)
    fig.update_layout(**layout)
    return fig


def churn_donut_chart(retained: int, churned: int) -> go.Figure:
    """Clean donut chart of overall retained vs churned customers."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Retained", "Churned"],
                values=[retained, churned],
                hole=0.66,
                marker=dict(
                    colors=[COLORS["teal"], COLORS["terracotta"]],
                    line=dict(color=COLORS["surface"], width=3),
                ),
                textinfo="percent",
                textfont=dict(size=13, color="#FFFFFF"),
                hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    total = retained + churned
    churn_pct = (churned / total * 100.0) if total else 0.0
    fig.add_annotation(
        text=f"<b>{churn_pct:.1f}%</b><br><span style='font-size:11px;color:{COLORS['ink_muted']}'>Churn Rate</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=20, color=COLORS["ink"]),
    )
    return _apply_layout(
        fig,
        title="Customer Retention vs Churn",
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=-0.10, xanchor="center", x=0.5),
        margin=dict(l=12, r=12, t=42, b=28),
    )


def segment_bar_chart(
    df: pd.DataFrame,
    segment_col: str,
    title: str,
    horizontal: bool = False,
    highlight_threshold: float = 35.0,
    height: int = 310,
) -> go.Figure:
    """Plot churn rate (%) across a categorical segment with customer counts on hover."""
    colors = [
        COLORS["terracotta"] if v >= highlight_threshold else (COLORS["amber"] if v >= 22.0 else COLORS["teal"])
        for v in df["churn_rate"]
    ]
    custom = np.stack([df["customers"], df["churned"]], axis=-1)

    if horizontal:
        fig = go.Figure(
            go.Bar(
                y=df[segment_col].astype(str),
                x=df["churn_rate"],
                orientation="h",
                marker=dict(color=colors, cornerradius=5),
                text=[f"{v:.1f}%" for v in df["churn_rate"]],
                textposition="outside",
                customdata=custom,
                hovertemplate=(
                    "<b>%{y}</b><br>Churn Rate: %{x:.2f}%<br>"
                    "Churned: %{customdata[1]:,} of %{customdata[0]:,}<extra></extra>"
                ),
            )
        )
        max_x = max(float(df["churn_rate"].max()) * 1.24, 15.0) if len(df) else 50.0
        fig.update_xaxes(title="Churn Rate (%)", range=[0, max_x], gridcolor=COLORS["border"], zeroline=False)
        fig.update_yaxes(title="", autorange="reversed", showgrid=False)
        return _apply_layout(fig, title=title, height=height, margin=dict(l=12, r=36, t=44, b=36))

    fig = go.Figure(
        go.Bar(
            x=df[segment_col].astype(str),
            y=df["churn_rate"],
            marker=dict(color=colors, cornerradius=5),
            text=[f"{v:.1f}%" for v in df["churn_rate"]],
            textposition="outside",
            customdata=custom,
            hovertemplate=(
                "<b>%{x}</b><br>Churn Rate: %{y:.2f}%<br>"
                "Churned: %{customdata[1]:,} of %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    max_y = max(float(df["churn_rate"].max()) * 1.22, 15.0) if len(df) else 50.0
    fig.update_yaxes(title="Churn Rate (%)", range=[0, max_y], gridcolor=COLORS["border"], zeroline=False)
    fig.update_xaxes(title="", showgrid=False)
    return _apply_layout(fig, title=title, height=height, margin=dict(l=16, r=16, t=44, b=36))


def charges_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Overlaid histogram of MonthlyCharges for retained vs churned customers."""
    fig = go.Figure()
    for label, color, name in [
        ("No", COLORS["teal"], "Retained"),
        ("Yes", COLORS["terracotta"], "Churned"),
    ]:
        sub = df.loc[df["Churn"] == label, "MonthlyCharges"]
        fig.add_trace(
            go.Histogram(
                x=sub,
                nbinsx=28,
                name=name,
                opacity=0.62,
                marker_color=color,
                hovertemplate=f"<b>{name}</b><br>Monthly Charge: $%{{x:.0f}}<br>Count: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Monthly Charges ($)", showgrid=False)
    fig.update_yaxes(title="Customers", gridcolor=COLORS["border"], zeroline=False)
    return _apply_layout(
        fig,
        title="Monthly Charges Distribution by Churn Status",
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )


def confusion_matrix_chart(cm: Dict[str, int], model_name: str) -> go.Figure:
    """Interactive confusion matrix heatmap."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    row_totals = [max(cm["tn"] + cm["fp"], 1), max(cm["fn"] + cm["tp"], 1)]
    text = [
        [
            f"<b>TN</b><br>{cm['tn']:,}<br>{cm['tn']/row_totals[0]*100:.1f}%",
            f"<b>FP</b><br>{cm['fp']:,}<br>{cm['fp']/row_totals[0]*100:.1f}%",
        ],
        [
            f"<b>FN</b><br>{cm['fn']:,}<br>{cm['fn']/row_totals[1]*100:.1f}%",
            f"<b>TP</b><br>{cm['tp']:,}<br>{cm['tp']/row_totals[1]*100:.1f}%",
        ],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Stay", "Predicted Churn"],
            y=["Actual Stay", "Actual Churn"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13),
            colorscale=[[0.0, "#EFF5F4"], [0.45, "#9BC5C3"], [1.0, COLORS["teal_dark"]]],
            showscale=False,
            hovertemplate="%{y} / %{x}: %{z:,} customers<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_layout(fig, title=f"Confusion Matrix — {model_name}", height=340, margin=dict(l=24, r=24, t=48, b=28))


def roc_curve_chart(baseline_curves: Dict, tuned_curves: Dict, base_auc: float, tuned_auc: float) -> go.Figure:
    """Interactive ROC curve comparing baseline vs tuned Logistic Regression."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=baseline_curves["roc_fpr"],
            y=baseline_curves["roc_tpr"],
            mode="lines",
            name=f"Baseline LR (AUC {base_auc:.4f})",
            line=dict(color=COLORS["slate"], width=2, dash="dash"),
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>Baseline</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tuned_curves["roc_fpr"],
            y=tuned_curves["roc_tpr"],
            mode="lines",
            name=f"Tuned LR (AUC {tuned_auc:.4f})",
            line=dict(color=COLORS["teal"], width=2.8),
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>Tuned</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC 0.5000)",
            line=dict(color=COLORS["border"], width=1.4, dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title="False Positive Rate (1 − Specificity)", range=[0, 1], gridcolor=COLORS["border"])
    fig.update_yaxes(title="True Positive Rate (Recall)", range=[0, 1.02], gridcolor=COLORS["border"])
    return _apply_layout(
        fig,
        title="ROC Curve — Test Set",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=44, b=64),
    )


def pr_curve_chart(
    baseline_curves: Dict,
    tuned_curves: Dict,
    base_ap: float,
    tuned_ap: float,
    prevalence: float,
) -> go.Figure:
    """Interactive Precision-Recall curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=baseline_curves["pr_recall"],
            y=baseline_curves["pr_precision"],
            mode="lines",
            name=f"Baseline LR (AP {base_ap:.4f})",
            line=dict(color=COLORS["slate"], width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tuned_curves["pr_recall"],
            y=tuned_curves["pr_precision"],
            mode="lines",
            name=f"Tuned LR (AP {tuned_ap:.4f})",
            line=dict(color=COLORS["teal"], width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"Baseline Rate ({prevalence:.1%})",
            line=dict(color=COLORS["amber"], width=1.4, dash="dot"),
        )
    )
    fig.update_xaxes(title="Recall", range=[0, 1], gridcolor=COLORS["border"])
    fig.update_yaxes(title="Precision", range=[0, 1.05], gridcolor=COLORS["border"])
    return _apply_layout(
        fig,
        title="Precision-Recall Curve — Test Set",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=44, b=64),
    )


def model_comparison_chart(baseline_test: Dict, tuned_test: Dict) -> go.Figure:
    """Grouped bar chart comparing Baseline vs Tuned Logistic Regression test metrics."""
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline LR",
            x=labels,
            y=[baseline_test[k] for k in keys],
            marker=dict(color=COLORS["slate"], cornerradius=4),
            text=[f"{baseline_test[k]:.3f}" for k in keys],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Tuned LR",
            x=labels,
            y=[tuned_test[k] for k in keys],
            marker=dict(color=COLORS["teal"], cornerradius=4),
            text=[f"{tuned_test[k]:.3f}" for k in keys],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Score", range=[0, 1.12], gridcolor=COLORS["border"], zeroline=False)
    fig.update_xaxes(showgrid=False)
    return _apply_layout(
        fig,
        title="Baseline vs. Tuned Model — Held-Out Test Set",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )


def threshold_tradeoff_chart(oof_rows: List[Dict]) -> go.Figure:
    """Out-of-fold Precision / Recall / F1 curves across decision thresholds."""
    df = pd.DataFrame(oof_rows)
    fig = go.Figure()
    for col, label, color in [
        ("precision", "Precision", COLORS["amber"]),
        ("recall", "Recall", COLORS["terracotta"]),
        ("f1", "F1-Score", COLORS["teal"]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=df["threshold"],
                y=df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4),
                marker=dict(size=6),
            )
        )
    fig.update_xaxes(title="Decision Threshold", gridcolor=COLORS["border"])
    fig.update_yaxes(title="Score (5-fold OOF)", range=[0, 1.02], gridcolor=COLORS["border"])
    return _apply_layout(
        fig,
        title="Threshold Trade-Off Analysis (Training Set Out-of-Fold)",
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )


def probability_gauge_chart(prob: float) -> go.Figure:
    """Restrained gauge meter for individual customer churn probability."""
    bar_color = (
        COLORS["terracotta"]
        if prob >= 0.60
        else (COLORS["amber"] if prob >= 0.30 else COLORS["sage"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100.0,
            number=dict(suffix="%", font=dict(size=32, color=COLORS["ink"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=COLORS["border"]),
                bar=dict(color=bar_color, thickness=0.28),
                bgcolor=COLORS["surface_alt"],
                borderwidth=0,
                steps=[
                    dict(range=[0, 30], color=COLORS["sage_soft"]),
                    dict(range=[30, 60], color=COLORS["amber_soft"]),
                    dict(range=[60, 100], color=COLORS["terracotta_soft"]),
                ],
                threshold=dict(
                    line=dict(color=COLORS["ink"], width=2),
                    thickness=0.75,
                    value=50,
                ),
            ),
        )
    )
    return _apply_layout(fig, title="Predicted Churn Probability", height=240, margin=dict(l=20, r=20, t=42, b=8))


def driver_contributions_chart(risk_inc: List[Dict], risk_dec: List[Dict]) -> go.Figure:
    """Horizontal diverging bar chart showing exact log-odds feature contributions."""
    items = risk_dec[:4] + risk_inc[:4]
    if not items:
        return go.Figure()
    items = sorted(items, key=lambda d: d["contribution"])
    labels = [d["label"] for d in items]
    vals = [d["contribution"] for d in items]
    colors = [COLORS["terracotta"] if v > 0 else COLORS["teal"] for v in vals]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Log-odds contribution: %{x:+.4f}<extra></extra>",
        )
    )
    max_abs = max(abs(v) for v in vals) * 1.28
    fig.add_vline(x=0, line_color=COLORS["ink_muted"], line_width=1)
    fig.update_xaxes(title="Log-Odds Contribution (← Lower Churn Risk | Higher Churn Risk →)", range=[-max_abs, max_abs], gridcolor=COLORS["border"])
    fig.update_yaxes(showgrid=False)
    return _apply_layout(
        fig,
        title="Model Drivers for This Customer (Logistic Regression Log-Odds)",
        height=max(260, len(items) * 34 + 90),
        margin=dict(l=16, r=24, t=44, b=42),
    )


def global_coefficients_chart(top_inc: List[Dict], top_dec: List[Dict]) -> go.Figure:
    """Global standardized Logistic Regression coefficients chart."""
    items = sorted(top_dec[:8] + top_inc[:8], key=lambda d: d["coefficient"])
    colors = [COLORS["terracotta"] if d["coefficient"] > 0 else COLORS["teal"] for d in items]
    fig = go.Figure(
        go.Bar(
            y=[d["label"] for d in items],
            x=[d["coefficient"] for d in items],
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            hovertemplate="<b>%{y}</b><br>Coefficient: %{x:+.4f}<br>Odds Ratio: %{customdata:.3f}<extra></extra>",
            customdata=[d["odds_ratio"] for d in items],
        )
    )
    fig.add_vline(x=0, line_color=COLORS["ink_muted"], line_width=1)
    fig.update_xaxes(title="Log-Odds Coefficient (← Retained | Churned →)", gridcolor=COLORS["border"])
    fig.update_yaxes(showgrid=False)
    return _apply_layout(fig, title="Top Logistic Regression Coefficients (Global)", height=430, margin=dict(l=16, r=20, t=44, b=42))


def batch_risk_band_chart(risk_counts: Dict[str, int]) -> go.Figure:
    """Bar chart summarizing Low / Moderate / High risk tiers in a scored CSV batch."""
    tiers = ["Low", "Moderate", "High"]
    values = [int(risk_counts.get(t, 0)) for t in tiers]
    colors = [COLORS["sage"], COLORS["amber"], COLORS["terracotta"]]
    fig = go.Figure(
        go.Bar(
            x=tiers,
            y=values,
            marker=dict(color=colors, cornerradius=5),
            text=[f"{v:,}" for v in values],
            textposition="outside",
            hovertemplate="<b>%{x} Risk</b><br>Customers: %{y:,}<extra></extra>",
        )
    )
    max_y = max(values) * 1.24 if max(values, default=0) > 0 else 10
    fig.update_yaxes(title="Customers", range=[0, max_y], gridcolor=COLORS["border"], zeroline=False)
    fig.update_xaxes(title="Risk Tier", showgrid=False)
    return _apply_layout(fig, title="Risk Tier Distribution (Uploaded Batch)", height=290, margin=dict(l=16, r=16, t=44, b=36))


def batch_probability_hist_chart(probs: pd.Series, threshold: float) -> go.Figure:
    """Histogram of predicted churn probabilities for a scored CSV batch."""
    fig = go.Figure(
        go.Histogram(
            x=probs,
            nbinsx=20,
            marker=dict(color=COLORS["teal"], opacity=0.82),
            hovertemplate="Probability: %{x:.2f}<br>Customers: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold,
        line_color=COLORS["terracotta"],
        line_width=2,
        line_dash="dash",
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_position="top right",
    )
    fig.update_xaxes(title="Predicted Churn Probability", range=[0, 1], showgrid=False)
    fig.update_yaxes(title="Customers", gridcolor=COLORS["border"], zeroline=False)
    return _apply_layout(fig, title="Predicted Probability Distribution", height=290, margin=dict(l=16, r=16, t=44, b=36))
