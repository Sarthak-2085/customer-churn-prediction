"""Central configuration, paths, and schema definitions for the churn pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_clean.csv"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
TUNED_MODEL_PATH = MODELS_DIR / "churn_model_pipeline.joblib"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_pipeline.joblib"

# Reports paths
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.json"
COEFFICIENTS_PATH = REPORTS_DIR / "feature_coefficients.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PLOT = REPORTS_DIR / "confusion_matrix.png"
ROC_CURVE_PLOT = REPORTS_DIR / "roc_curve.png"
PR_CURVE_PLOT = REPORTS_DIR / "precision_recall_curve.png"
MODEL_COMPARISON_PLOT = REPORTS_DIR / "model_comparison.png"
ERROR_ANALYSIS_PLOT = REPORTS_DIR / "error_analysis_segments.png"

# Reproducibility & splitting
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Schema definitions
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

RAW_NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

RAW_CATEGORICAL_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURE_COLUMNS = RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS

ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_NUMERIC_COLUMNS = [
    "AvgMonthlyCharge",
    "ChargeDelta",
    "ServiceCount",
]

ENGINEERED_CATEGORICAL_COLUMNS = [
    "TenureGroup",
]

TENURE_BINS = [-1, 12, 24, 48, 60, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61-72"]

# Allowed categorical values (validated from the Telco Customer Churn dataset)
CATEGORICAL_CHOICES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Business-facing risk bands based on predicted churn probability
RISK_BANDS = [
    (0.0, 0.30, "Low"),
    (0.30, 0.60, "Moderate"),
    (0.60, 1.01, "High"),
]
