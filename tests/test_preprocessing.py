"""Tests for data cleaning, feature engineering, and preprocessing helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    ID_COLUMN,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.preprocessing import (
    ChurnFeatureEngineer,
    add_engineered_features,
    build_preprocessor,
    clean_telco_data,
    load_raw_data,
    prepare_features_and_target,
    stratified_split,
)


def test_raw_dataset_loads_with_expected_shape_and_blanks():
    df = load_raw_data(RAW_DATA_PATH)
    assert df.shape == (7043, 21)
    assert ID_COLUMN in df.columns
    assert TARGET_COLUMN in df.columns
    blanks = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    assert blanks == 11


def test_clean_telco_data_handles_blank_total_charges():
    raw_df = load_raw_data(RAW_DATA_PATH)
    blank_mask = raw_df["TotalCharges"].astype(str).str.strip() == ""
    assert (raw_df.loc[blank_mask, "tenure"] == 0).all()
    assert (raw_df.loc[blank_mask, "Churn"] == "No").all()

    cleaned = clean_telco_data(raw_df)
    assert cleaned.shape == (7043, 21)
    assert cleaned["TotalCharges"].dtype == np.float64
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert (cleaned.loc[blank_mask.values, "TotalCharges"] == 0.0).all()


def test_add_engineered_features_no_inf_or_nan_for_zero_tenure():
    sample = pd.DataFrame(
        [
            {
                "tenure": 0,
                "MonthlyCharges": 55.25,
                "TotalCharges": 0.0,
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
            },
            {
                "tenure": 24,
                "MonthlyCharges": 80.0,
                "TotalCharges": 1800.0,
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
            },
        ]
    )
    eng = add_engineered_features(sample)
    assert eng.loc[0, "AvgMonthlyCharge"] == pytest.approx(55.25)
    assert eng.loc[0, "ChargeDelta"] == pytest.approx(0.0)
    assert eng.loc[0, "TenureGroup"] == "0-12"
    assert eng.loc[0, "ServiceCount"] == 2

    assert eng.loc[1, "AvgMonthlyCharge"] == pytest.approx(75.0)
    assert eng.loc[1, "ChargeDelta"] == pytest.approx(5.0)
    assert eng.loc[1, "TenureGroup"] == "13-24"
    assert eng.loc[1, "ServiceCount"] == 2
    assert not eng[["AvgMonthlyCharge", "ChargeDelta", "ServiceCount"]].isna().any().any()


def test_prepare_features_drops_id_and_target_and_stratifies():
    raw_df = load_raw_data(RAW_DATA_PATH)
    X, y = prepare_features_and_target(raw_df)
    assert ID_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert list(X.columns) == RAW_FEATURE_COLUMNS
    assert set(y.unique()) == {0, 1}

    X_train, X_test, y_train, y_test = stratified_split(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_feature_engineer_transformer_preserves_duplicate_rows():
    raw_df = load_raw_data(RAW_DATA_PATH)
    X, _ = prepare_features_and_target(raw_df)
    dup_sample = pd.concat([X.iloc[[0]], X.iloc[[0]], X.iloc[[1]]], ignore_index=True)

    transformer = ChurnFeatureEngineer()
    out = transformer.fit_transform(dup_sample)
    assert len(out) == 3
    expected_cols = RAW_FEATURE_COLUMNS + ENGINEERED_NUMERIC_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS
    assert list(out.columns) == expected_cols


def test_preprocessor_handles_unseen_categories_without_error():
    raw_df = load_raw_data(RAW_DATA_PATH)
    X, _ = prepare_features_and_target(raw_df)
    eng = ChurnFeatureEngineer().fit_transform(X.head(100))

    pre = build_preprocessor(use_engineered=True)
    pre.fit(eng)

    unseen = eng.head(1).copy()
    unseen["PaymentMethod"] = "Crypto wallet"
    transformed = pre.transform(unseen)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()
