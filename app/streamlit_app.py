"""ChurnIQ — Customer Retention Intelligence Platform (Streamlit App)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.styles import CHURNIQ_CSS
from app.components.views import (
    _build_sample_batch_csv,
    render_business_insights,
    render_customer_analytics,
    render_executive_overview,
    render_model_performance,
    render_prediction_page,
)
from src.config import (
    COEFFICIENTS_PATH,
    EDA_SUMMARY_PATH,
    ERROR_ANALYSIS_PATH,
    METRICS_PATH,
    PROCESSED_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TUNED_MODEL_PATH,
)
from src.evaluate import generate_eda_summary
from src.predict import load_model, predict_batch
from src.preprocessing import add_engineered_features, clean_telco_data

st.set_page_config(
    page_title="ChurnIQ · Customer Retention Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CHURNIQ_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_json(path_str: str) -> dict:
    with open(path_str, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _load_processed_dataset(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    df["SeniorStatus"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    return df


@st.cache_resource(show_spinner=False)
def _load_saved_pipeline(path_str: str):
    return load_model(Path(path_str))


def _artifacts_ready() -> list[str]:
    required = [
        PROCESSED_DATA_PATH,
        TUNED_MODEL_PATH,
        METRICS_PATH,
        EDA_SUMMARY_PATH,
        ERROR_ANALYSIS_PATH,
        COEFFICIENTS_PATH,
    ]
    return [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]


def _prepare_uploaded_dataset(
    raw_df: pd.DataFrame,
    filename: str,
    model_pipeline,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, dict, str, str | None]:
    """Clean, engineer features, score, and summarize an uploaded customer CSV."""
    missing_cols = [col for col in RAW_FEATURE_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        return (
            pd.DataFrame(),
            {},
            "",
            "Missing required columns: " + ", ".join(missing_cols),
        )
    if raw_df.empty:
        return pd.DataFrame(), {}, "", "Uploaded CSV contains no rows."

    cleaned = clean_telco_data(raw_df, drop_duplicates=False)
    engineered = add_engineered_features(cleaned)
    engineered["SeniorStatus"] = engineered["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})

    scored = predict_batch(raw_df, model_pipeline=model_pipeline, threshold=threshold)
    engineered["churn_probability"] = scored["churn_probability"].values
    engineered["predicted_churn"] = scored["predicted_churn"].values
    engineered["predicted_label"] = scored["predicted_label"].values
    engineered["risk_band"] = scored["risk_band"].values

    # Check if valid actual Churn labels exist
    has_actual_labels = False
    if "Churn" in raw_df.columns:
        norm = raw_df["Churn"].astype(str).str.strip().str.lower()
        if norm.isin(["yes", "no", "1", "0"]).all() and len(norm) > 0:
            engineered["Churn"] = norm.map({"yes": "Yes", "1": "Yes", "no": "No", "0": "No"}).values
            has_actual_labels = True

    if has_actual_labels:
        source_mode = "labeled"
    else:
        engineered["Churn"] = engineered["predicted_label"].values
        source_mode = "predicted"

    summary = generate_eda_summary(engineered)
    return engineered, summary, source_mode, None


def main() -> None:
    missing = _artifacts_ready()
    if missing:
        st.error(
            "Required trained artifacts are missing. Please run the training pipeline first:\n\n"
            "`python -m src.train`\n\n"
            f"Missing files: {', '.join(missing)}"
        )
        st.stop()

    processed_df = _load_processed_dataset(str(PROCESSED_DATA_PATH))
    metrics = _load_json(str(METRICS_PATH))
    eda_summary = _load_json(str(EDA_SUMMARY_PATH))
    error_analysis = _load_json(str(ERROR_ANALYSIS_PATH))
    coefficients = _load_json(str(COEFFICIENTS_PATH))
    model_pipeline = _load_saved_pipeline(str(TUNED_MODEL_PATH))

    deployed_key = "tuned" if metrics["selected_model"] == "Tuned Logistic Regression" else "baseline"
    deployed_test = metrics[deployed_key]["test"]

    active_df = processed_df
    active_eda = eda_summary
    uploaded_raw_df: pd.DataFrame | None = None
    uploaded_name: str | None = None
    source_mode = "default"

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-wrap">
                <div class="brand-mark"><span class="brand-dot"></span>ChurnIQ</div>
                <div class="brand-sub">Customer Retention Intelligence Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Executive Overview",
                "Customer Analytics",
                "Churn Prediction",
                "Model Performance",
                "Business Insights",
            ],
            label_visibility="collapsed",
        )

        st.markdown(
            "<div style='margin-top:1.1rem;border-top:1px solid #E4E0D8;padding-top:0.85rem;'>"
            "<div style='font-size:0.74rem;font-weight:600;text-transform:uppercase;"
            "letter-spacing:0.08em;color:#555E59;margin-bottom:0.35rem;'>Data Source</div></div>",
            unsafe_allow_html=True,
        )
        sidebar_upload = st.file_uploader(
            "Upload CSV dataset",
            type=["csv"],
            key="sidebar_csv_uploader",
            help="Upload a CSV with the 19 required customer feature columns. Scores with the saved model; does not retrain.",
        )

        if sidebar_upload is not None:
            try:
                raw_up = pd.read_csv(sidebar_upload)
                up_df, up_eda, up_mode, up_err = _prepare_uploaded_dataset(
                    raw_up,
                    sidebar_upload.name,
                    model_pipeline=model_pipeline,
                    threshold=float(metrics.get("decision_threshold", 0.50)),
                )
                if up_err:
                    st.error(up_err)
                else:
                    active_df = up_df
                    active_eda = up_eda
                    uploaded_raw_df = raw_up
                    uploaded_name = sidebar_upload.name
                    source_mode = up_mode
                    mode_label = "actual labels" if up_mode == "labeled" else "predicted churn"
                    st.success(f"Active: **{uploaded_name}** ({len(active_df):,} rows · {mode_label})")
            except Exception as exc:
                st.error(f"Could not load CSV: {exc}")

        with st.expander("CSV format & notes"):
            st.caption(
                "Upload any `.csv` with the 19 Telco feature columns (`customerID` and `Churn` optional). "
                "Blank `TotalCharges` for `tenure = 0` are cleaned automatically. "
                "**Scoring uses the saved model — it does not retrain.**"
            )
            st.download_button(
                "Sample CSV",
                data=_build_sample_batch_csv(),
                file_name="churniq_sample_customers.csv",
                mime="text/csv",
                width="stretch",
                key="sidebar_sample_csv_dl",
            )

        data_source_label = uploaded_name if uploaded_name else "Telco default dataset"
        st.markdown(
            f"""
            <div class="sidebar-status">
                <strong>Deployed Model</strong><br>
                {metrics['selected_model']}<br>
                Test ROC-AUC: <strong>{deployed_test['roc_auc']:.4f}</strong><br>
                Churn Recall: <strong>{deployed_test['recall']*100:.1f}%</strong><br>
                Records: <strong>{active_eda['total_customers']:,}</strong><br>
                <span style="color:#7A827D;">Source: {data_source_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Informative banner when exploring a custom uploaded CSV
    if uploaded_name and page in ("Executive Overview", "Customer Analytics", "Business Insights"):
        if source_mode == "predicted":
            st.info(
                f"Viewing **{uploaded_name}** ({len(active_df):,} rows). Because no `Churn` column was found, "
                "charts display **model-predicted churn labels** from the saved Logistic Regression pipeline."
            )
        else:
            st.success(
                f"Viewing uploaded labeled dataset **{uploaded_name}** ({len(active_df):,} rows). "
                "Analytics reflect actual `Churn` labels from your file."
            )

    if page == "Executive Overview":
        render_executive_overview(active_eda, active_df, metrics)
    elif page == "Customer Analytics":
        render_customer_analytics(active_df)
    elif page == "Churn Prediction":
        render_prediction_page(
            model_pipeline,
            metrics,
            sidebar_uploaded_df=uploaded_raw_df,
            sidebar_uploaded_name=uploaded_name,
        )
    elif page == "Model Performance":
        render_model_performance(metrics, error_analysis, coefficients)
    elif page == "Business Insights":
        render_business_insights(active_eda, coefficients)


if __name__ == "__main__":
    main()
