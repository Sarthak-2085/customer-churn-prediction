"""Data loading, cleaning, feature engineering, and preprocessing builders."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ADDON_SERVICE_COLUMNS,
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    ID_COLUMN,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_CATEGORICAL_COLUMNS,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TARGET_COLUMN,
    TENURE_BINS,
    TENURE_LABELS,
    TEST_SIZE,
)


def clean_telco_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean raw Telco Customer Churn data without modifying the input frame.

    Cleaning rules (consistent with notebooks/01_data_exploration.ipynb):
    - Trim whitespace in ``TotalCharges``.
    - Convert blank strings in ``TotalCharges`` to ``0`` (verified in EDA: all 11
      blank records have ``tenure == 0`` and ``Churn == 'No'``).
    - Cast ``TotalCharges`` to float64.
    - Cast ``SeniorCitizen`` to int64.
    - Drop exact duplicate rows if any are present in future data drops.
    """
    cleaned = df.copy()

    # Handle TotalCharges safely whether loaded as string/object or numeric
    if "TotalCharges" in cleaned.columns:
        tc_str = cleaned["TotalCharges"].astype(str).str.strip()
        tc_str = tc_str.replace({"": "0", "nan": np.nan, "None": np.nan})
        cleaned["TotalCharges"] = pd.to_numeric(tc_str, errors="coerce")
        # For zero-tenure customers with missing TotalCharges, 0 is domain-accurate
        if "tenure" in cleaned.columns:
            zero_tenure_mask = cleaned["TotalCharges"].isna() & (
                pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0) == 0
            )
            cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0
        # Any remaining unexpected NaN falls back to 0.0 only if MonthlyCharges==0, else leave for imputation
        if "MonthlyCharges" in cleaned.columns:
            remaining_na = cleaned["TotalCharges"].isna()
            if remaining_na.any():
                tenure_vals = pd.to_numeric(cleaned.loc[remaining_na, "tenure"], errors="coerce").fillna(0)
                monthly_vals = pd.to_numeric(
                    cleaned.loc[remaining_na, "MonthlyCharges"], errors="coerce"
                ).fillna(0)
                cleaned.loc[remaining_na, "TotalCharges"] = tenure_vals * monthly_vals
        cleaned["TotalCharges"] = cleaned["TotalCharges"].astype(float)

    if "tenure" in cleaned.columns:
        cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0).astype(int)

    if "MonthlyCharges" in cleaned.columns:
        cleaned["MonthlyCharges"] = pd.to_numeric(
            cleaned["MonthlyCharges"], errors="coerce"
        ).astype(float)

    if "SeniorCitizen" in cleaned.columns:
        # Normalize Yes/No strings if ever passed, else numeric 0/1
        sc = cleaned["SeniorCitizen"]
        if sc.dtype == object or str(sc.dtype).startswith("str"):
            sc = sc.astype(str).str.strip().replace({"Yes": "1", "No": "0"})
        cleaned["SeniorCitizen"] = pd.to_numeric(sc, errors="coerce").fillna(0).astype(int)

    # Trim whitespace from remaining string/object columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)
    return cleaned


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-justified engineered features for churn modeling & analytics.

    Features added:
    - ``AvgMonthlyCharge``: ``TotalCharges / tenure`` when ``tenure > 0``, else
      ``MonthlyCharges``. Measures historical average monthly spend.
    - ``ChargeDelta``: ``MonthlyCharges - AvgMonthlyCharge``. Captures whether
      current billing is above or below a customer's historical average.
    - ``TenureGroup``: EDA-aligned tenure cohort (``0-12``, ``13-24``, ``25-48``,
      ``49-60``, ``61-72``). Helps a linear model represent non-linear early-tenure risk.
    - ``ServiceCount``: Count of active internet add-on subscriptions (0-6) across
      OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, and
      StreamingMovies. Measures engagement/bundle depth.
    """
    out = df.copy()

    tenure = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).clip(lower=0)
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
    total = pd.to_numeric(out["TotalCharges"], errors="coerce").fillna(0.0)

    out["AvgMonthlyCharge"] = np.where(tenure > 0, total / tenure, monthly).astype(float)
    out["ChargeDelta"] = (monthly - out["AvgMonthlyCharge"]).astype(float)

    # Clip tenure into [0, 72] for bin assignment so unseen tenure > 72 maps to "61-72"
    tenure_clipped = tenure.clip(lower=0, upper=72)
    out["TenureGroup"] = pd.cut(
        tenure_clipped,
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
    ).astype(str)

    addon_cols_present = [c for c in ADDON_SERVICE_COLUMNS if c in out.columns]
    out["ServiceCount"] = (
        out[addon_cols_present].apply(lambda s: s.astype(str).str.strip() == "Yes").sum(axis=1).astype(int)
    )

    return out


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping ``clean_telco_data`` and ``add_engineered_features``.

    Placing this inside the fitted Pipeline ensures that both training and inference
    apply identical transformations with zero leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        cleaned = clean_telco_data(X, drop_duplicates=False)
        engineered = add_engineered_features(cleaned)
        return engineered[
            RAW_FEATURE_COLUMNS + ENGINEERED_NUMERIC_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS
        ]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original raw Telco Customer Churn CSV."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def save_processed_data(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Clean raw CSV, append engineered features and binary target, and save to disk."""
    raw_df = load_raw_data(raw_path)
    clean_df = clean_telco_data(raw_df)
    processed_df = add_engineered_features(clean_df)
    processed_df["ChurnBinary"] = (processed_df[TARGET_COLUMN] == "Yes").astype(int)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_path, index=False)
    return processed_df


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract raw model input features (dropping customerID and target) and binary y."""
    cleaned = clean_telco_data(df, drop_duplicates=ID_COLUMN in df.columns)
    if TARGET_COLUMN not in cleaned.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from dataset.")

    X = cleaned.drop(columns=[col for col in (ID_COLUMN, TARGET_COLUMN, "ChurnBinary") if col in cleaned.columns])
    X = X[RAW_FEATURE_COLUMNS]
    y = (cleaned[TARGET_COLUMN].astype(str).str.strip() == "Yes").astype(int)
    return X, y


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(use_engineered: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numeric features and one-hot encodes categoricals."""
    numeric_cols = list(RAW_NUMERIC_COLUMNS)
    categorical_cols = list(RAW_CATEGORICAL_COLUMNS)

    if use_engineered:
        numeric_cols.extend(ENGINEERED_NUMERIC_COLUMNS)
        categorical_cols.extend(ENGINEERED_CATEGORICAL_COLUMNS)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline_steps(use_engineered: bool = True) -> list:
    """Return preprocessing pipeline steps prior to the estimator."""
    if use_engineered:
        return [
            ("feature_engineering", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor(use_engineered=True)),
        ]
    return [
        ("preprocessor", build_preprocessor(use_engineered=False)),
    ]
