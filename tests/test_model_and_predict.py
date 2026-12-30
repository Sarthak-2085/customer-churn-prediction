"""Tests for persisted model loading, validation, and prediction interface."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import (
    BASELINE_MODEL_PATH,
    METRICS_PATH,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TUNED_MODEL_PATH,
)
from src.predict import (
    get_risk_band,
    load_model,
    predict_batch,
    predict_customer_churn,
    validate_customer_input,
)
from src.preprocessing import load_raw_data, prepare_features_and_target


def _sample_high_risk_customer() -> dict:
    return {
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
    }


def _sample_low_risk_customer() -> dict:
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 68,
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
        "MonthlyCharges": 64.0,
        "TotalCharges": 4352.0,
    }


def test_saved_model_artifacts_and_reports_exist():
    assert TUNED_MODEL_PATH.exists()
    assert BASELINE_MODEL_PATH.exists()
    assert METRICS_PATH.exists()
    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    assert metrics["selected_model"] in {
        "Baseline Logistic Regression",
        "Tuned Logistic Regression",
    }
    assert 0.5 < metrics["tuned"]["test"]["roc_auc"] < 1.0


def test_model_loads_and_predicts_sensibly():
    pipeline = load_model(TUNED_MODEL_PATH)
    high_res = predict_customer_churn(_sample_high_risk_customer(), model_pipeline=pipeline)
    low_res = predict_customer_churn(_sample_low_risk_customer(), model_pipeline=pipeline)

    for res in (high_res, low_res):
        assert res["prediction"] in (0, 1)
        assert 0.0 <= res["churn_probability"] <= 1.0
        assert abs(res["churn_probability"] + res["retention_probability"] - 1.0) < 1e-3
        assert res["risk_band"] in {"Low", "Moderate", "High"}
        assert isinstance(res["recommendations"], list) and len(res["recommendations"]) >= 1
        assert "risk_increasing" in res["drivers"] and "risk_reducing" in res["drivers"]

    assert high_res["churn_probability"] > low_res["churn_probability"]
    assert high_res["risk_band"] in {"Moderate", "High"}
    assert low_res["risk_band"] == "Low"


def test_validation_rejects_missing_and_inconsistent_fields():
    incomplete = _sample_low_risk_customer()
    del incomplete["Contract"]
    _, errs = validate_customer_input(incomplete)
    assert any("Missing required fields" in e for e in errs)

    inconsistent = _sample_low_risk_customer()
    inconsistent["InternetService"] = "No"
    inconsistent["OnlineSecurity"] = "Yes"
    _, errs = validate_customer_input(inconsistent)
    assert any("No internet service" in e for e in errs)

    with pytest.raises(ValueError):
        predict_customer_churn(inconsistent)


def test_risk_bands_cover_unit_interval():
    assert get_risk_band(0.05) == "Low"
    assert get_risk_band(0.45) == "Moderate"
    assert get_risk_band(0.75) == "High"


def test_batch_prediction_on_raw_sample():
    raw_df = load_raw_data(RAW_DATA_PATH)
    X, _ = prepare_features_and_target(raw_df.head(20))
    assert list(X.columns) == RAW_FEATURE_COLUMNS

    pipeline = load_model(TUNED_MODEL_PATH)
    preds = predict_batch(X, model_pipeline=pipeline)
    assert len(preds) == 20
    assert {"churn_probability", "predicted_churn", "predicted_label", "risk_band"}.issubset(
        preds.columns
    )
    assert preds["churn_probability"].between(0.0, 1.0).all()


def test_batch_prediction_handles_raw_csv_with_id_churn_and_blank_total_charges():
    raw_df = load_raw_data(RAW_DATA_PATH)
    blank_rows = raw_df[raw_df["TotalCharges"].astype(str).str.strip() == ""].head(3).copy()
    assert len(blank_rows) == 3

    pipeline = load_model(TUNED_MODEL_PATH)
    preds = predict_batch(blank_rows, model_pipeline=pipeline)
    assert len(preds) == 3
    assert "customerID" in preds.columns
    assert "Churn" in preds.columns
    assert preds["churn_probability"].between(0.0, 1.0).all()
    assert not preds["churn_probability"].isna().any()
