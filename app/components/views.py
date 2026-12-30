"""Five-page ChurnIQ dashboard views using real trained artifacts and data."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from app.components.charts import (
    batch_probability_hist_chart,
    batch_risk_band_chart,
    charges_distribution_chart,
    churn_donut_chart,
    confusion_matrix_chart,
    driver_contributions_chart,
    global_coefficients_chart,
    model_comparison_chart,
    pr_curve_chart,
    probability_gauge_chart,
    roc_curve_chart,
    segment_bar_chart,
    threshold_tradeoff_chart,
)
from app.components.styles import COLORS
from src.config import CATEGORICAL_CHOICES, RAW_FEATURE_COLUMNS, TENURE_LABELS
from src.predict import predict_batch, predict_customer_churn


def _page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-eyebrow">{eyebrow}</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, meta: str, accent: str = "teal") -> None:
    st.markdown(
        f"""
        <div class="kpi-card kpi-accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _segment_summary(df: pd.DataFrame, col: str, order: list[str] | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[col, "customers", "churned", "retained", "churn_rate"])
    grouped = (
        df.assign(_c=(df["Churn"] == "Yes").astype(int))
        .groupby(col, observed=False)
        .agg(
            customers=("_c", "count"),
            churned=("_c", "sum"),
            churn_rate=("_c", lambda s: s.mean() * 100.0),
        )
        .reset_index()
    )
    grouped["retained"] = grouped["customers"] - grouped["churned"]
    if order:
        grouped["_ord"] = grouped[col].astype(str).map({k: i for i, k in enumerate(order)})
        grouped = grouped.sort_values("_ord").drop(columns=["_ord"])
    else:
        grouped = grouped.sort_values("churn_rate", ascending=False)
    return grouped


def _render_chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# 1. Executive Overview
# ---------------------------------------------------------------------------
def render_executive_overview(
    eda: Dict[str, Any],
    df: pd.DataFrame,
    metrics: Dict[str, Any],
) -> None:
    _page_header(
        "Executive Overview",
        "Customer Retention Snapshot",
        f"Portfolio-level churn health, revenue exposure, and highest-risk customer segments derived directly from the active dataset ({eda['total_customers']:,} accounts).",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _kpi_card(
            "Total Customers",
            f"{eda['total_customers']:,}",
            f"Avg tenure: {eda['avg_tenure_months']:.1f} months",
            accent="teal",
        )
    with k2:
        _kpi_card(
            "Overall Churn Rate",
            f"{eda['overall_churn_rate']:.2f}%",
            f"Retention rate: {eda['retention_rate']:.2f}%",
            accent="terracotta",
        )
    with k3:
        _kpi_card(
            "Churned Customers",
            f"{eda['churned_customers']:,}",
            f"Monthly revenue at risk: ${eda['monthly_revenue_at_risk']:,.0f}",
            accent="amber",
        )
    with k4:
        _kpi_card(
            "Retained Customers",
            f"{eda['retained_customers']:,}",
            f"Avg monthly bill: ${eda['avg_monthly_charges']:.2f}",
            accent="sage",
        )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.0, 1.35])
    with c_left:
        with st.container(border=True):
            _render_chart(churn_donut_chart(eda["retained_customers"], eda["churned_customers"]))
    with c_right:
        with st.container(border=True):
            contract_df = pd.DataFrame(eda["segments"]["Contract"]).rename(columns={"segment": "Contract"})
            _render_chart(
                segment_bar_chart(contract_df, "Contract", "Churn Rate by Contract Type", height=320)
            )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1.2, 1.0])
    with col_a:
        with st.container(border=True):
            tenure_df = pd.DataFrame(eda["segments"]["TenureGroup"]).rename(columns={"segment": "TenureGroup"})
            _render_chart(
                segment_bar_chart(tenure_df, "TenureGroup", "Churn Rate by Tenure Cohort (Months)", height=310)
            )
    with col_b:
        st.markdown("#### Key Observed Signals")
        deployed_key = "tuned" if metrics["selected_model"] == "Tuned Logistic Regression" else "baseline"
        deployed_auc = metrics[deployed_key]["test"]["roc_auc"]
        st.markdown(
            f"""
            <div class="insight-card warn">
                <h4>Early-tenure & flexible contracts carry highest risk</h4>
                <p>Month-to-month customers churn at <strong>42.7%</strong> vs <strong>2.8%</strong> on two-year plans, and accounts within months 0–12 show <strong>47.4%</strong> churn.</p>
            </div>
            <div class="insight-card amber">
                <h4>Billing friction & fiber cohorts stand out</h4>
                <p>Electronic check users (<strong>45.3%</strong>) and fiber optic subscribers (<strong>41.9%</strong>) churn at more than twice the rate of autopay and DSL peers.</p>
            </div>
            <div class="insight-card">
                <h4>Predictive readiness ({metrics['selected_model']})</h4>
                <p>The deployed Logistic Regression pipeline achieves <strong>{deployed_auc:.4f} ROC-AUC</strong> on the untouched 20% test set, ready for individual account scoring.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        _render_chart(charges_distribution_chart(df))

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Analytical note:</strong> All segment churn rates reflect historical descriptive associations in this snapshot dataset—they do not establish causal effects.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 2. Customer Analytics
# ---------------------------------------------------------------------------
def render_customer_analytics(df: pd.DataFrame) -> None:
    _page_header(
        "Customer Analytics",
        "Segment Churn Explorer",
        "Slice churn patterns across contract types, tenure, billing methods, internet services, and support add-ons using interactive filters.",
    )

    with st.container(border=True):
        st.markdown("**Filters**")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_contracts = st.multiselect(
                "Contract",
                options=sorted(df["Contract"].unique()),
                default=sorted(df["Contract"].unique()),
            )
        with f2:
            sel_internet = st.multiselect(
                "Internet Service",
                options=sorted(df["InternetService"].unique()),
                default=sorted(df["InternetService"].unique()),
            )
        with f3:
            sel_tenure = st.multiselect(
                "Tenure Cohort (mo)",
                options=TENURE_LABELS,
                default=TENURE_LABELS,
            )
        with f4:
            sel_senior = st.multiselect(
                "Customer Group",
                options=["Non-Senior", "Senior"],
                default=["Non-Senior", "Senior"],
            )

    filtered = df[
        df["Contract"].isin(sel_contracts)
        & df["InternetService"].isin(sel_internet)
        & df["TenureGroup"].isin(sel_tenure)
        & df["SeniorStatus"].isin(sel_senior)
    ]

    if filtered.empty:
        st.warning("No customers match the selected filters. Adjust one or more filter selections above.")
        return

    n_total = len(filtered)
    n_churn = int((filtered["Churn"] == "Yes").sum())
    churn_rate = n_churn / n_total * 100.0
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _kpi_card("Filtered Customers", f"{n_total:,}", f"{n_total / len(df) * 100:.1f}% of base", "teal")
    with m2:
        _kpi_card("Segment Churn Rate", f"{churn_rate:.2f}%", f"{n_churn:,} churned accounts", "terracotta")
    with m3:
        _kpi_card("Avg Monthly Charge", f"${filtered['MonthlyCharges'].mean():.2f}", "Active filtered slice", "amber")
    with m4:
        _kpi_card("Avg Tenure", f"{filtered['tenure'].mean():.1f} mo", "Median: " + f"{filtered['tenure'].median():.0f} mo", "sage")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    r1a, r1b = st.columns(2)
    with r1a:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "Contract", ["Month-to-month", "One year", "Two year"]),
                    "Contract",
                    "Churn by Contract",
                )
            )
    with r1b:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "TenureGroup", TENURE_LABELS),
                    "TenureGroup",
                    "Churn by Tenure Group (Months)",
                )
            )

    r2a, r2b = st.columns(2)
    with r2a:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "PaymentMethod"),
                    "PaymentMethod",
                    "Churn by Payment Method",
                    horizontal=True,
                )
            )
    with r2b:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "InternetService"),
                    "InternetService",
                    "Churn by Internet Service",
                )
            )

    r3a, r3b = st.columns(2)
    with r3a:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "SeniorStatus", ["Non-Senior", "Senior"]),
                    "SeniorStatus",
                    "Churn by Senior Citizen Status",
                )
            )
    with r3b:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "PaperlessBilling"),
                    "PaperlessBilling",
                    "Churn by Paperless Billing",
                )
            )

    r4a, r4b = st.columns(2)
    with r4a:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "OnlineSecurity"),
                    "OnlineSecurity",
                    "Churn by Online Security",
                )
            )
    with r4b:
        with st.container(border=True):
            _render_chart(
                segment_bar_chart(
                    _segment_summary(filtered, "TechSupport"),
                    "TechSupport",
                    "Churn by Tech Support",
                )
            )

    with st.expander("View segment summary table"):
        dim = st.selectbox(
            "Group dimension",
            options=[
                "Contract",
                "TenureGroup",
                "PaymentMethod",
                "InternetService",
                "SeniorStatus",
                "OnlineSecurity",
                "TechSupport",
                "PaperlessBilling",
                "ServiceCount",
            ],
        )
        tbl = _segment_summary(filtered, dim)
        tbl_display = tbl.rename(
            columns={
                dim: "Segment",
                "customers": "Customers",
                "churned": "Churned",
                "retained": "Retained",
                "churn_rate": "Churn Rate (%)",
            }
        )
        tbl_display["Churn Rate (%)"] = tbl_display["Churn Rate (%)"].round(2)
        st.dataframe(tbl_display, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 3. Churn Prediction
# ---------------------------------------------------------------------------
def _build_sample_batch_csv() -> bytes:
    """Create a small valid 3-row CSV template matching the expected Telco schema."""
    sample = pd.DataFrame(
        [
            {
                "customerID": "DEMO-0001",
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0,
                "TotalCharges": 170.0,
            },
            {
                "customerID": "DEMO-0002",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 64,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 64.5,
                "TotalCharges": 4128.0,
            },
            {
                "customerID": "DEMO-0003",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 45.0,
                "TotalCharges": "",
            },
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


def _render_single_prediction_tab(model_pipeline: Any, metrics: Dict[str, Any]) -> None:
    with st.form("churn_prediction_form"):
        st.markdown("#### Customer Profile & Account Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", CATEGORICAL_CHOICES["gender"])
            senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", CATEGORICAL_CHOICES["Partner"])
            dependents = st.selectbox("Dependents", CATEGORICAL_CHOICES["Dependents"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=6, step=1)

        with c2:
            contract = st.selectbox("Contract", CATEGORICAL_CHOICES["Contract"])
            payment_method = st.selectbox("Payment Method", CATEGORICAL_CHOICES["PaymentMethod"])
            paperless = st.selectbox("Paperless Billing", CATEGORICAL_CHOICES["PaperlessBilling"], index=1)
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=82.50, step=1.0
            )
            default_total = round(float(tenure) * float(monthly_charges), 2)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=default_total,
                step=10.0,
                help="If tenure is 0, enter 0.00.",
            )

        with c3:
            phone_service = st.selectbox("Phone Service", CATEGORICAL_CHOICES["PhoneService"], index=1)
            multiple_lines_opts = (
                ["No phone service"] if phone_service == "No" else ["No", "Yes"]
            )
            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_opts,
                help="Automatically constrained to 'No phone service' when Phone Service is 'No'.",
            )
            internet_service = st.selectbox(
                "Internet Service", CATEGORICAL_CHOICES["InternetService"], index=1
            )
            addon_opts = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
            online_security = st.selectbox("Online Security", addon_opts)
            tech_support = st.selectbox("Tech Support", addon_opts)

        with st.expander("Additional Internet Add-ons (optional defaults applied)"):
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                online_backup = st.selectbox("Online Backup", addon_opts, key="ob")
            with a2:
                device_protection = st.selectbox("Device Protection", addon_opts, key="dp")
            with a3:
                streaming_tv = st.selectbox("Streaming TV", addon_opts, key="stv")
            with a4:
                streaming_movies = st.selectbox("Streaming Movies", addon_opts, key="smv")

        default_thresh = float(metrics.get("decision_threshold", 0.50))
        rec_thresh = float(metrics.get("recommended_oof_f1_threshold", {}).get("threshold", 0.50))
        threshold = st.slider(
            "Classification Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=default_thresh,
            step=0.05,
            help=(
                f"Default is {default_thresh:.2f}. Out-of-fold F1 peaks near {rec_thresh:.2f} "
                "on training data—lowering the threshold catches more churners (higher recall) with more false alarms."
            ),
        )

        submitted = st.form_submit_button("Predict Churn Risk")

    if not submitted:
        st.info("Adjust customer details above and click **Predict Churn Risk** to score the account.")
        return

    customer_data = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines if phone_service == "Yes" else "No phone service",
        "InternetService": internet_service,
        "OnlineSecurity": online_security if internet_service != "No" else "No internet service",
        "OnlineBackup": online_backup if internet_service != "No" else "No internet service",
        "DeviceProtection": device_protection if internet_service != "No" else "No internet service",
        "TechSupport": tech_support if internet_service != "No" else "No internet service",
        "StreamingTV": streaming_tv if internet_service != "No" else "No internet service",
        "StreamingMovies": streaming_movies if internet_service != "No" else "No internet service",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    try:
        result = predict_customer_churn(customer_data, model_pipeline=model_pipeline, threshold=threshold)
    except ValueError as exc:
        st.error(f"Input validation failed: {exc}")
        return
    except Exception as exc:  # pragma: no cover - defensive UI fallback
        st.error(f"Prediction could not be completed: {exc}")
        return

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    prob = result["churn_probability"]
    band = result["risk_band"]
    pill_cls = f"pill-{band.lower()}"
    label_color = (
        COLORS["terracotta"]
        if result["prediction"] == 1
        else (COLORS["amber"] if band == "Moderate" else COLORS["sage"])
    )

    res_left, res_right = st.columns([1.15, 1.0])
    with res_left:
        st.markdown(
            f"""
            <div class="result-hero">
                <span class="pill {pill_cls}">{band} Risk Tier</span>
                <div class="result-label" style="color:{label_color};">{result['prediction_label']}</div>
                <div class="result-prob">
                    Estimated churn probability: <strong>{prob*100:.1f}%</strong>
                    &nbsp;|&nbsp; Retention likelihood: <strong>{result['retention_probability']*100:.1f}%</strong><br>
                    Decision threshold: <strong>{threshold:.2f}</strong> &nbsp;·&nbsp; Model: {metrics['selected_model']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Recommended Retention Actions")
        for rec in result["recommendations"]:
            cls = "warn" if rec["priority"] == "High" else ("amber" if rec["priority"] == "Medium" else "")
            st.markdown(
                f"""
                <div class="insight-card {cls}">
                    <h4>[{rec['priority']} Priority] {rec['title']}</h4>
                    <p>{rec['detail']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with res_right:
        with st.container(border=True):
            _render_chart(probability_gauge_chart(prob))

        with st.container(border=True):
            fig_drv = driver_contributions_chart(
                result["drivers"]["risk_increasing"],
                result["drivers"]["risk_reducing"],
            )
            if fig_drv.data:
                _render_chart(fig_drv)
            else:
                st.caption("No strong individual feature deviations found.")

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>How to read this result:</strong> Probabilities represent model-estimated likelihood based on historical patterns in the Telco dataset, not a guarantee. Use predictions alongside customer success context and avoid treating correlated attributes as direct causes.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_batch_prediction_tab(
    model_pipeline: Any,
    metrics: Dict[str, Any],
    sidebar_uploaded_df: pd.DataFrame | None = None,
    sidebar_uploaded_name: str | None = None,
) -> None:
    st.markdown("#### Upload a CSV for Batch Churn Scoring")
    default_thresh = float(metrics.get("decision_threshold", 0.50))
    rec_thresh = float(metrics.get("recommended_oof_f1_threshold", {}).get("threshold", 0.50))

    u_col, t_col = st.columns([2.2, 1.0])
    with u_col:
        uploaded = st.file_uploader(
            "Choose a customer CSV file",
            type=["csv"],
            key="batch_csv_uploader",
            help="Upload a CSV containing the 19 Telco customer feature columns (customerID and Churn are optional).",
        )
    with t_col:
        batch_threshold = st.slider(
            "Batch Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=default_thresh,
            step=0.05,
            key="batch_threshold_slider",
            help=f"Default: {default_thresh:.2f}. Best out-of-fold F1 on training data: {rec_thresh:.2f}.",
        )
        st.download_button(
            "Download Sample CSV Template",
            data=_build_sample_batch_csv(),
            file_name="churniq_sample_customers.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown(
        f"""
        <div class="disclaimer-box" style="margin-top:0.25rem;margin-bottom:1rem;">
            <strong>Supported CSV format &amp; how scoring works:</strong><br>
            • Upload any <strong>.csv</strong> file containing the <strong>19 required feature columns</strong>:
            <code>{', '.join(RAW_FEATURE_COLUMNS)}</code>.<br>
            • Extra columns such as <code>customerID</code> are preserved in the output. If an actual <code>Churn</code> column (<code>Yes</code>/<code>No</code>) is included, ChurnIQ also reports accuracy, precision, and recall on your uploaded file.<br>
            • Blank or missing <code>TotalCharges</code> values for <code>tenure = 0</code> customers are cleaned automatically, matching the training pipeline.<br>
            • <strong>Important:</strong> Uploading a CSV <strong>cleans and scores the file immediately using the saved {metrics['selected_model']}</strong>—it does <strong>not</strong> retrain the model inside the browser. To retrain on a new labeled dataset, run <code>python -m src.train</code> locally.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if uploaded is None and sidebar_uploaded_df is None:
        st.info("Upload a customer CSV above (or from the sidebar)—or download the 3-row sample template to test batch scoring immediately.")
        return

    if uploaded is not None:
        try:
            raw_batch = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV file: {exc}")
            return
    else:
        raw_batch = sidebar_uploaded_df.copy()
        st.info(f"Using **{sidebar_uploaded_name}** uploaded via the sidebar ({len(raw_batch):,} rows). Upload a different file above to override.")

    if raw_batch.empty:
        st.warning("The uploaded CSV contains no rows.")
        return

    missing_cols = [col for col in RAW_FEATURE_COLUMNS if col not in raw_batch.columns]
    if missing_cols:
        st.error(
            "The uploaded CSV is missing required feature columns:\n\n"
            + ", ".join(f"`{c}`" for c in missing_cols)
            + "\n\nDownload the sample CSV template above to inspect the expected format."
        )
        return

    try:
        scored_df = predict_batch(raw_batch, model_pipeline=model_pipeline, threshold=batch_threshold)
    except Exception as exc:
        st.error(f"Batch scoring failed: {exc}")
        return

    total_rows = len(scored_df)
    pred_churn_count = int(scored_df["predicted_churn"].sum())
    high_risk_count = int((scored_df["risk_band"] == "High").sum())
    avg_prob = float(scored_df["churn_probability"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _kpi_card("Customers Scored", f"{total_rows:,}", f"{len(raw_batch.columns)} input columns", "teal")
    with k2:
        _kpi_card(
            "Predicted Churn",
            f"{pred_churn_count:,}",
            f"{pred_churn_count / total_rows * 100:.1f}% at threshold {batch_threshold:.2f}",
            "terracotta",
        )
    with k3:
        _kpi_card(
            "High-Risk Tier",
            f"{high_risk_count:,}",
            "Probability ≥ 60%",
            "amber",
        )
    with k4:
        _kpi_card(
            "Avg Churn Probability",
            f"{avg_prob * 100:.1f}%",
            "Across uploaded batch",
            "sage",
        )

    # Optional quick evaluation if actual Churn labels are present
    if "Churn" in raw_batch.columns:
        actual_clean = raw_batch["Churn"].astype(str).str.strip().str.lower()
        valid_mask = actual_clean.isin(["yes", "no", "1", "0"])
        if valid_mask.any():
            y_true = actual_clean[valid_mask].map({"yes": 1, "1": 1, "no": 0, "0": 0}).astype(int)
            y_pred = scored_df.loc[valid_mask, "predicted_churn"].astype(int)
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            tn = int(((y_true == 0) & (y_pred == 0)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            acc = (tp + tn) / len(y_true)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            st.markdown(
                f"""
                <div class="panel-card" style="margin-top:0.85rem;border-left:4px solid {COLORS['sage']};">
                    <span class="pill pill-low">Actual Labels Detected</span>
                    <div style="margin-top:0.35rem;font-size:0.88rem;color:{COLORS['ink_secondary']};">
                        Evaluated against the uploaded <code>Churn</code> column ({len(y_true):,} labeled rows, threshold <strong>{batch_threshold:.2f}</strong>):
                        &nbsp; Accuracy <strong>{acc*100:.2f}%</strong>
                        &nbsp;|&nbsp; Precision <strong>{prec*100:.2f}%</strong>
                        &nbsp;|&nbsp; Recall <strong>{rec*100:.2f}%</strong>
                        &nbsp;(TP={tp:,}, TN={tn:,}, FP={fp:,}, FN={fn:,})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            risk_counts = scored_df["risk_band"].value_counts().to_dict()
            _render_chart(batch_risk_band_chart(risk_counts))
    with c_right:
        with st.container(border=True):
            _render_chart(batch_probability_hist_chart(scored_df["churn_probability"], batch_threshold))

    st.markdown("#### Scored Results Preview")
    priority_cols = [
        c
        for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "PaymentMethod", "InternetService"]
        if c in scored_df.columns
    ]
    output_cols = priority_cols + ["churn_probability", "predicted_label", "risk_band"]
    if "Churn" in scored_df.columns:
        output_cols.append("Churn")

    st.dataframe(
        scored_df[output_cols].sort_values("churn_probability", ascending=False).head(50),
        hide_index=True,
        width="stretch",
    )
    if total_rows > 50:
        st.caption(f"Showing top 50 highest-risk customers out of {total_rows:,} total scored rows. Download the CSV below for all results.")

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored CSV Results",
        data=csv_bytes,
        file_name="churniq_scored_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_prediction_page(
    model_pipeline: Any,
    metrics: Dict[str, Any],
    sidebar_uploaded_df: pd.DataFrame | None = None,
    sidebar_uploaded_name: str | None = None,
) -> None:
    _page_header(
        "Churn Prediction",
        "Account Risk Scoring",
        "Score an individual customer profile or upload a CSV batch using the persisted Logistic Regression pipeline—with exact log-odds risk drivers and actionable retention plays.",
    )

    tab_single, tab_batch = st.tabs(["Single Customer", "Batch CSV Scoring"])
    with tab_single:
        _render_single_prediction_tab(model_pipeline, metrics)
    with tab_batch:
        _render_batch_prediction_tab(
            model_pipeline,
            metrics,
            sidebar_uploaded_df=sidebar_uploaded_df,
            sidebar_uploaded_name=sidebar_uploaded_name,
        )


# ---------------------------------------------------------------------------
# 4. Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(
    metrics: Dict[str, Any],
    error_analysis: Dict[str, Any],
    coefficients: Dict[str, Any],
) -> None:
    selected_name = metrics["selected_model"]
    deployed_key = "tuned" if selected_name == "Tuned Logistic Regression" else "baseline"
    base = metrics["baseline"]
    tuned = metrics["tuned"]
    deployed = metrics[deployed_key]

    _page_header(
        "Model Performance",
        "Evaluation, Tuning & Error Analysis",
        f"Measured metrics loaded directly from reports/metrics.json. Deployed model: {selected_name} (selected via 5-fold Stratified CV ROC-AUC; test set kept untouched until final evaluation).",
    )

    st.markdown(
        f"""
        <div class="panel-card" style="border-left:4px solid {COLORS['teal']};">
            <span class="pill pill-teal">Deployed Pipeline</span>
            <div style="margin-top:0.4rem;font-size:1.05rem;font-weight:600;color:{COLORS['ink']};">{selected_name}</div>
            <div style="margin-top:0.25rem;font-size:0.84rem;color:{COLORS['ink_secondary']};">
                Features: <strong>{deployed['features']}</strong> &nbsp;|&nbsp;
                Train/Test Split: <strong>{metrics['train_samples']:,} / {metrics['test_samples']:,}</strong> (stratified) &nbsp;|&nbsp;
                Best Params: <code>{metrics['best_params']}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    d_test = deployed["test"]
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        _kpi_card("Accuracy", f"{d_test['accuracy']*100:.2f}%", "Overall correctness", "teal")
    with m2:
        _kpi_card("Precision", f"{d_test['precision']*100:.2f}%", "Flagged who churned", "amber")
    with m3:
        _kpi_card("Churn Recall", f"{d_test['recall']*100:.2f}%", "Actual churners caught", "terracotta")
    with m4:
        _kpi_card("F1-Score", f"{d_test['f1']:.4f}", "Precision/Recall balance", "sage")
    with m5:
        _kpi_card("ROC-AUC", f"{d_test['roc_auc']:.4f}", f"AP: {d_test['average_precision']:.4f}", "teal")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    tab_eval, tab_compare, tab_err, tab_coef = st.tabs(
        ["Diagnostics", "Baseline vs. Tuned", "Error Analysis", "Model Coefficients"]
    )

    with tab_eval:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                _render_chart(confusion_matrix_chart(d_test["confusion_matrix"], selected_name))
        with c2:
            with st.container(border=True):
                _render_chart(
                    roc_curve_chart(
                        base["curves"],
                        tuned["curves"],
                        base["test"]["roc_auc"],
                        tuned["test"]["roc_auc"],
                    )
                )

        c3, c4 = st.columns(2)
        with c3:
            prevalence = d_test["support_positive"] / (d_test["support_positive"] + d_test["support_negative"])
            with st.container(border=True):
                _render_chart(
                    pr_curve_chart(
                        base["curves"],
                        tuned["curves"],
                        base["test"]["average_precision"],
                        tuned["test"]["average_precision"],
                        prevalence,
                    )
                )
        with c4:
            with st.container(border=True):
                _render_chart(threshold_tradeoff_chart(metrics["oof_threshold_tradeoff"]))

        cm = d_test["confusion_matrix"]
        st.markdown("#### Classification Report Summary (Test Set, Threshold = 0.50)")
        rep_df = pd.DataFrame(
            [
                {
                    "Class": "Retained (No)",
                    "Precision": round(cm["tn"] / max(cm["tn"] + cm["fn"], 1), 4),
                    "Recall": round(cm["tn"] / max(cm["tn"] + cm["fp"], 1), 4),
                    "Support": d_test["support_negative"],
                },
                {
                    "Class": "Churned (Yes)",
                    "Precision": d_test["precision"],
                    "Recall": d_test["recall"],
                    "Support": d_test["support_positive"],
                },
            ]
        )
        st.dataframe(rep_df, hide_index=True, width="stretch")

        st.markdown(
            f"""
            <div class="disclaimer-box">
                <strong>Why accuracy alone is misleading:</strong> Because only <strong>{prevalence*100:.2f}%</strong> of customers churn, a naive model predicting "No" for everyone achieves {(1-prevalence)*100:.2f}% accuracy with 0% recall. False negatives represent missed churners (lost recurring revenue), while false positives represent unnecessary retention offers (outreach cost).
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_compare:
        with st.container(border=True):
            _render_chart(model_comparison_chart(base["test"], tuned["test"]))

        comp_rows = [
            {
                "Model": "Baseline LR (raw features)",
                "CV ROC-AUC": f"{base['cv']['roc_auc_mean']:.4f} ± {base['cv']['roc_auc_std']:.4f}",
                "Test Accuracy": f"{base['test']['accuracy']:.4f}",
                "Test Precision": f"{base['test']['precision']:.4f}",
                "Test Recall": f"{base['test']['recall']:.4f}",
                "Test F1": f"{base['test']['f1']:.4f}",
                "Test ROC-AUC": f"{base['test']['roc_auc']:.4f}",
            },
            {
                "Model": "Engineered LR (default params)",
                "CV ROC-AUC": f"{metrics['engineered_default']['cv']['roc_auc_mean']:.4f} ± {metrics['engineered_default']['cv']['roc_auc_std']:.4f}",
                "Test Accuracy": "— (CV only)",
                "Test Precision": "— (CV only)",
                "Test Recall": "— (CV only)",
                "Test F1": "— (CV only)",
                "Test ROC-AUC": "— (CV only)",
            },
            {
                "Model": "Tuned LR (GridSearchCV)",
                "CV ROC-AUC": f"{tuned['cv']['roc_auc_mean']:.4f} ± {tuned['cv']['roc_auc_std']:.4f}",
                "Test Accuracy": f"{tuned['test']['accuracy']:.4f}",
                "Test Precision": f"{tuned['test']['precision']:.4f}",
                "Test Recall": f"{tuned['test']['recall']:.4f}",
                "Test F1": f"{tuned['test']['f1']:.4f}",
                "Test ROC-AUC": f"{tuned['test']['roc_auc']:.4f}",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

        st.markdown("#### Class Weighting Trade-Off (5-Fold CV)")
        cw = metrics.get("class_weight_comparison_cv", {})
        cw_rows = []
        for label, entry in [("Unweighted (None)", cw.get("unweighted_best")), ("Balanced", cw.get("balanced_best"))]:
            if entry:
                cw_rows.append(
                    {
                        "Class Weight": label,
                        "Best Params": str(entry["params"]),
                        "CV ROC-AUC": entry["cv_roc_auc"],
                        "CV Accuracy": entry["cv_accuracy"],
                        "CV Precision": entry["cv_precision"],
                        "CV Recall": entry["cv_recall"],
                        "CV F1": entry["cv_f1"],
                    }
                )
        if cw_rows:
            st.dataframe(pd.DataFrame(cw_rows), hide_index=True, width="stretch")

    with tab_err:
        st.markdown("#### Outcome Profile on Held-Out Test Set")
        out_rows = []
        for grp in ["TP", "TN", "FP", "FN"]:
            s = error_analysis["outcome_summary"].get(grp, {})
            if s.get("count", 0) > 0:
                out_rows.append(
                    {
                        "Outcome": grp,
                        "Count": s["count"],
                        "Share (%)": s["share_pct"],
                        "Mean Tenure (mo)": s["tenure_mean"],
                        "Mean Monthly ($)": s["MonthlyCharges_mean"],
                        "Mean Services": s["ServiceCount_mean"],
                        "Mean Pred Prob": s["churn_prob_mean"],
                    }
                )
        st.dataframe(pd.DataFrame(out_rows), hide_index=True, width="stretch")

        bl = error_analysis["borderline_040_060"]
        st.caption(
            f"Borderline cases (predicted probability 0.40–0.60): {bl['count']} accounts "
            f"({bl['share_pct']:.1f}% of test set), with {bl['error_count']} misclassifications "
            f"({bl['error_rate']:.1f}% error rate)."
        )

        seg_dim = st.selectbox(
            "Inspect segment error breakdown",
            options=list(error_analysis["segment_errors"].keys()),
        )
        seg_df = pd.DataFrame(error_analysis["segment_errors"][seg_dim]).rename(
            columns={
                "segment": "Segment",
                "count": "Count",
                "actual_churn_rate": "Actual Churn (%)",
                "fp": "FP",
                "fn": "FN",
                "error_rate": "Error Rate (%)",
                "fp_rate": "FP Rate (%)",
                "fn_rate": "FN Rate (%)",
            }
        )
        st.dataframe(
            seg_df[["Segment", "Count", "Actual Churn (%)", "FP", "FN", "Error Rate (%)", "FP Rate (%)", "FN Rate (%)"]],
            hide_index=True,
            width="stretch",
        )

    with tab_coef:
        with st.container(border=True):
            _render_chart(
                global_coefficients_chart(
                    coefficients["top_churn_increasing"],
                    coefficients["top_churn_reducing"],
                )
            )
        st.caption(
            "Positive coefficients increase predicted churn log-odds; negative coefficients reduce them, "
            "holding all other model features constant. Coefficients reflect statistical association, not causation."
        )


# ---------------------------------------------------------------------------
# 5. Business Insights
# ---------------------------------------------------------------------------
def render_business_insights(eda: Dict[str, Any], coefficients: Dict[str, Any]) -> None:
    _page_header(
        "Business Insights",
        "Findings & Retention Strategy",
        "Translating exploratory findings and model signals into prioritized, testable retention initiatives—while clearly separating observed correlations from causal claims.",
    )

    st.markdown("#### Priority Customer Segments (Observed Churn Rates)")
    seg_rows = []
    for dim, target_label in [
        ("Contract", "Contract"),
        ("TenureGroup", "Tenure Cohort"),
        ("PaymentMethod", "Payment Method"),
        ("InternetService", "Internet Service"),
        ("SeniorStatus", "Senior Status"),
        ("OnlineSecurity", "Online Security"),
        ("TechSupport", "Tech Support"),
        ("PaperlessBilling", "Paperless Billing"),
    ]:
        items = eda["segments"].get(dim, [])
        if not items:
            continue
        top = max(items, key=lambda x: x["churn_rate"])
        low = min(items, key=lambda x: x["churn_rate"])
        seg_rows.append(
            {
                "Dimension": target_label,
                "Highest-Risk Segment": f"{top['segment']} ({top['churn_rate']:.2f}%)",
                "Lowest-Risk Segment": f"{low['segment']} ({low['churn_rate']:.2f}%)",
                "Gap (pp)": round(top["churn_rate"] - low["churn_rate"], 2),
                "High-Risk Volume": f"{top['customers']:,} accounts",
            }
        )
    st.dataframe(pd.DataFrame(seg_rows), hide_index=True, width="stretch")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.markdown("#### Recommended Retention Initiatives (To Validate via Controlled Experiments)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="insight-card warn">
                <h4>1. Contract Migration Incentives</h4>
                <p>Target month-to-month customers (42.7% churn) after month 3 with a modest annual-plan bill credit or price lock. Measure incremental retention via A/B holdout.</p>
            </div>
            <div class="insight-card warn">
                <h4>2. First-Year Onboarding Program</h4>
                <p>Focus proactive outreach on customers in months 0–12 (47.4% churn). Structured 30-day setup checks and 90-day plan reviews can surface early service dissatisfaction.</p>
            </div>
            <div class="insight-card amber">
                <h4>3. Autopay Conversion Campaign</h4>
                <p>Electronic check users churn at 45.3% vs 15.2%–16.7% on automatic billing. Offer a one-time $5–$10 credit to migrate customers to bank transfer or card autopay.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="insight-card amber">
                <h4>4. Security & Tech Support Bundling</h4>
                <p>Customers without Online Security (41.8%) or Tech Support (41.6%) churn at nearly 3× the rate of subscribers. Test bundled 60-day trials among Fiber optic users.</p>
            </div>
            <div class="insight-card">
                <h4>5. Fiber Optic Value & Reliability Audit</h4>
                <p>Fiber optic subscribers churn at 41.9% vs 19.0% for DSL. Investigate pricing perception, service reliability, and competitor fiber alternatives in this higher-ARPU tier.</p>
            </div>
            <div class="insight-card">
                <h4>6. Senior & Paperless Experience Review</h4>
                <p>Senior citizens (41.7% churn) and paperless billing users (33.6% churn) warrant usability checks—ensure clear billing alerts and accessible human support paths.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### Top Statistical Model Signals")
        inc = coefficients["top_churn_increasing"][:5]
        dec = coefficients["top_churn_reducing"][:5]
        ci, cd = st.columns(2)
        with ci:
            st.markdown("**Associated with Higher Churn Odds**")
            for item in inc:
                st.markdown(f"- **{item['label']}** (`coef={item['coefficient']:+.3f}`, odds ratio `{item['odds_ratio']:.2f}×`)")
        with cd:
            st.markdown("**Associated with Lower Churn Odds**")
            for item in dec:
                st.markdown(f"- **{item['label']}** (`coef={item['coefficient']:+.3f}`, odds ratio `{item['odds_ratio']:.2f}×`)")

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Correlation vs. causation:</strong> Observational churn rates and Logistic Regression coefficients indicate <em>associations</em>, not causal mechanisms. For example, customers on two-year contracts may already be more satisfied or less price-sensitive—so offering discounts does not automatically replicate their 2.8% churn rate. Validate every retention campaign with controlled randomized tests and ROI tracking.
        </div>
        """,
        unsafe_allow_html=True,
    )
