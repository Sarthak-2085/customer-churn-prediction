"""Model loading, input validation, prediction, and interpretable driver analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_CHOICES,
    RAW_FEATURE_COLUMNS,
    RISK_BANDS,
    TUNED_MODEL_PATH,
)
from src.preprocessing import clean_telco_data

_NUMERIC_BOUNDS = {
    "tenure": (0, 120),
    "MonthlyCharges": (0.0, 500.0),
    "TotalCharges": (0.0, 20000.0),
}


def load_model(model_path: Path = TUNED_MODEL_PATH):
    """Load the persisted fitted churn prediction Pipeline via joblib."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model pipeline not found at {model_path}. "
            "Run `python -m src.train` to train and persist the model."
        )
    return joblib.load(model_path)


def validate_customer_input(customer_data: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    """Validate a single customer record against expected schema and value domains.

    Returns a cleaned 1-row DataFrame in canonical column order and a list of
    validation error messages (empty when valid).
    """
    errors: List[str] = []

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in customer_data]
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
        return pd.DataFrame(), errors

    # Validate numeric fields
    for col, (low, high) in _NUMERIC_BOUNDS.items():
        val = customer_data.get(col)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            if col == "TotalCharges" and customer_data.get("tenure", 0) == 0:
                continue
            errors.append(f"{col} is required.")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"{col} must be a valid number.")
            continue
        if np.isnan(num) or num < low or num > high:
            errors.append(f"{col} must be between {low} and {high}.")

    # Validate categorical domains
    for col, allowed in CATEGORICAL_CHOICES.items():
        val = customer_data.get(col)
        if col == "SeniorCitizen":
            try:
                norm_val = int(val)
            except (TypeError, ValueError):
                norm_val = str(val).strip()
                if norm_val in ("Yes", "No"):
                    norm_val = 1 if norm_val == "Yes" else 0
            if norm_val not in allowed:
                errors.append(f"{col} must be one of {allowed}.")
        else:
            if val not in allowed:
                errors.append(f"{col} must be one of {allowed}.")

    # Cross-field domain consistency checks
    if customer_data.get("PhoneService") == "No" and customer_data.get("MultipleLines") != "No phone service":
        errors.append("MultipleLines must be 'No phone service' when PhoneService is 'No'.")

    if customer_data.get("InternetService") == "No":
        for svc in (
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ):
            if customer_data.get(svc) != "No internet service":
                errors.append(f"{svc} must be 'No internet service' when InternetService is 'No'.")

    if errors:
        return pd.DataFrame(), errors

    row_df = pd.DataFrame([{col: customer_data[col] for col in RAW_FEATURE_COLUMNS}])
    cleaned_df = clean_telco_data(row_df, drop_duplicates=False)
    return cleaned_df[RAW_FEATURE_COLUMNS], []


def get_risk_band(probability: float) -> str:
    """Map churn probability to a human-readable risk tier."""
    for low, high, label in RISK_BANDS:
        if low <= probability < high:
            return label
    return "High"


def _humanize_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into clean display labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    replacements = {
        "AvgMonthlyCharge": "Average Monthly Charge",
        "MonthlyCharges": "Monthly Charges",
        "TotalCharges": "Total Charges",
        "ChargeDelta": "Billing Delta vs Historical Avg",
        "ServiceCount": "Add-on Service Count",
        "SeniorCitizen_1": "Senior Citizen: Yes",
        "SeniorCitizen_0": "Senior Citizen: No",
        "PaperlessBilling_Yes": "Paperless Billing: Yes",
        "PaperlessBilling_No": "Paperless Billing: No",
        "TenureGroup_": "Tenure Cohort: ",
        "PaymentMethod_": "Payment: ",
        "InternetService_": "Internet: ",
        "OnlineSecurity_": "Online Security: ",
        "OnlineBackup_": "Online Backup: ",
        "DeviceProtection_": "Device Protection: ",
        "TechSupport_": "Tech Support: ",
        "StreamingTV_": "Streaming TV: ",
        "StreamingMovies_": "Streaming Movies: ",
        "MultipleLines_": "Multiple Lines: ",
        "PhoneService_": "Phone Service: ",
        "Contract_": "Contract: ",
        "Partner_": "Partner: ",
        "Dependents_": "Dependents: ",
        "gender_": "Gender: ",
        "tenure": "Tenure (months)",
    }
    for prefix, label in replacements.items():
        if clean == prefix:
            return label
        if clean.startswith(prefix) and prefix.endswith("_"):
            return f"{label}{clean[len(prefix):]}"
    return clean.replace("_", " ")


def extract_top_contributors(
    model_pipeline,
    input_df: pd.DataFrame,
    top_n: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute exact Logistic Regression log-odds contributions for one customer.

    Because Logistic Regression is linear in log-odds space, ``coef_i * x_i`` gives
    the exact additive contribution of each transformed feature relative to a
    reference customer with zeroed standardized numerics and omitted categories.
    """
    try:
        classifier = model_pipeline.named_steps["classifier"]
        preprocessor = model_pipeline.named_steps["preprocessor"]
    except KeyError:
        return {"risk_increasing": [], "risk_reducing": []}

    if not hasattr(classifier, "coef_"):
        return {"risk_increasing": [], "risk_reducing": []}

    transformed = input_df.copy()
    if "feature_engineering" in model_pipeline.named_steps:
        transformed = model_pipeline.named_steps["feature_engineering"].transform(transformed)

    X_enc = preprocessor.transform(transformed)
    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_.ravel()
    contributions = (X_enc[0] * coefs)

    items = []
    for name, val, contrib in zip(feature_names, X_enc[0], contributions):
        # Skip inactive one-hot indicators to avoid confusing zero entries
        if name.startswith("cat__") and val == 0:
            continue
        if abs(contrib) < 1e-4:
            continue
        items.append(
            {
                "feature": name,
                "label": _humanize_feature_name(name),
                "contribution": round(float(contrib), 4),
            }
        )

    risk_increasing = sorted(
        [i for i in items if i["contribution"] > 0],
        key=lambda d: d["contribution"],
        reverse=True,
    )[:top_n]
    risk_reducing = sorted(
        [i for i in items if i["contribution"] < 0],
        key=lambda d: d["contribution"],
    )[:top_n]

    return {
        "risk_increasing": risk_increasing,
        "risk_reducing": risk_reducing,
    }


def generate_retention_recommendations(
    customer_data: Dict[str, Any],
    probability: float,
) -> List[Dict[str, str]]:
    """Return rule-based, attribute-grounded retention suggestions.

    These recommendations reflect observed segment associations in the dataset and
    standard retention practice rather than proven causal interventions.
    """
    recs: List[Dict[str, str]] = []

    if customer_data.get("Contract") == "Month-to-month":
        recs.append(
            {
                "priority": "High",
                "title": "Offer a contract upgrade incentive",
                "detail": (
                    "Month-to-month customers show a 42.7% historical churn rate versus "
                    "11.3% on one-year and 2.8% on two-year plans. Present a modest loyalty "
                    "discount or bill credit to encourage an annual commitment."
                ),
            }
        )

    if float(customer_data.get("tenure", 0)) <= 12:
        recs.append(
            {
                "priority": "High",
                "title": "Enroll in early-tenure onboarding check-in",
                "detail": (
                    "Customers in their first 12 months account for the highest churn rate "
                    "(47.4%). Schedule a proactive 30/90-day check-in to resolve setup friction "
                    "and confirm plan fit."
                ),
            }
        )

    if customer_data.get("PaymentMethod") == "Electronic check":
        recs.append(
            {
                "priority": "Medium",
                "title": "Promote automatic payment migration",
                "detail": (
                    "Electronic check users churn at 45.3% historically, compared with 15.2%–16.7% "
                    "for automatic bank transfer or credit card billing. Offer a small one-time "
                    "credit for enabling autopay."
                ),
            }
        )

    if customer_data.get("InternetService") == "Fiber optic":
        if customer_data.get("OnlineSecurity") == "No" or customer_data.get("TechSupport") == "No":
            recs.append(
                {
                    "priority": "High",
                    "title": "Bundle Online Security & Tech Support",
                    "detail": (
                        "Fiber optic subscribers without security or tech support sit in the highest-"
                        "risk cohorts. Trialing a discounted support/security add-on can improve "
                        "perceived reliability and stickiness."
                    ),
                }
            )
    elif customer_data.get("InternetService") != "No":
        if customer_data.get("OnlineSecurity") == "No":
            recs.append(
                {
                    "priority": "Medium",
                    "title": "Introduce Online Security add-on trial",
                    "detail": (
                        "Internet customers without Online Security churn at 41.8% vs 14.6% "
                        "with it. A 60-day trial can increase product engagement."
                    ),
                }
            )
        if customer_data.get("TechSupport") == "No":
            recs.append(
                {
                    "priority": "Medium",
                    "title": "Offer priority Tech Support access",
                    "detail": (
                        "Customers lacking Tech Support churn at 41.6% vs 15.2% with Tech Support. "
                        "Consider a bundled support upgrade or dedicated troubleshooting line."
                    ),
                }
            )

    if float(customer_data.get("MonthlyCharges", 0)) >= 80 and probability >= 0.35:
        recs.append(
            {
                "priority": "Medium",
                "title": "Conduct a plan-value and pricing review",
                "detail": (
                    "Monthly charges of $80+ combined with elevated churn risk warrant a proactive "
                    "plan review to confirm the customer is capturing value from their tier."
                ),
            }
        )

    if customer_data.get("SeniorCitizen") in (1, "1", "Yes") and probability >= 0.35:
        recs.append(
            {
                "priority": "Medium",
                "title": "Provide simplified billing & concierge support",
                "detail": (
                    "Senior customers show a 41.7% observed churn rate vs 23.6% for non-seniors. "
                    "Clear billing statements and easy phone-based support can reduce friction."
                ),
            }
        )

    if not recs:
        if probability < 0.30:
            recs.append(
                {
                    "priority": "Low",
                    "title": "Maintain standard loyalty engagement",
                    "detail": (
                        "This customer sits in a low-risk tier with stable contract/tenure signals. "
                        "Focus on periodic satisfaction surveys and referral or cross-sell offers."
                    ),
                }
            )
        else:
            recs.append(
                {
                    "priority": "Medium",
                    "title": "Run a proactive satisfaction outreach",
                    "detail": (
                        "Although no single high-risk flag triggered a targeted play, the model "
                        "estimates elevated churn risk. Trigger a brief NPS/feedback check-in."
                    ),
                }
            )

    return recs


def predict_customer_churn(
    customer_data: Dict[str, Any],
    model_pipeline: Optional[Any] = None,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Predict churn class, probability, risk tier, drivers, and recommendations."""
    input_df, errors = validate_customer_input(customer_data)
    if errors:
        raise ValueError("Invalid customer input: " + " | ".join(errors))

    if model_pipeline is None:
        model_pipeline = load_model()

    if not (0.0 < threshold < 1.0):
        raise ValueError("Decision threshold must be strictly between 0 and 1.")

    probability = float(model_pipeline.predict_proba(input_df)[0, 1])
    predicted_label = int(probability >= threshold)
    risk_band = get_risk_band(probability)
    drivers = extract_top_contributors(model_pipeline, input_df)
    recommendations = generate_retention_recommendations(customer_data, probability)

    return {
        "prediction": predicted_label,
        "prediction_label": "Likely to Churn" if predicted_label == 1 else "Likely to Stay",
        "churn_probability": round(probability, 4),
        "retention_probability": round(1.0 - probability, 4),
        "risk_band": risk_band,
        "threshold": threshold,
        "drivers": drivers,
        "recommendations": recommendations,
    }


def predict_batch(
    df: pd.DataFrame,
    model_pipeline: Optional[Any] = None,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Run churn predictions on a batch DataFrame containing raw feature columns."""
    if model_pipeline is None:
        model_pipeline = load_model()

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Batch DataFrame missing required columns: {', '.join(missing)}")

    cleaned = clean_telco_data(df[RAW_FEATURE_COLUMNS], drop_duplicates=False)
    probs = model_pipeline.predict_proba(cleaned)[:, 1]
    result = df.copy()
    result["churn_probability"] = np.round(probs, 4)
    result["predicted_churn"] = (probs >= threshold).astype(int)
    result["predicted_label"] = np.where(result["predicted_churn"] == 1, "Yes", "No")
    result["risk_band"] = [get_risk_band(p) for p in probs]
    return result
