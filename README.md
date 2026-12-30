# ChurnIQ — Customer Churn Prediction & Retention Intelligence

[![Live App](https://img.shields.io/badge/Live%20Demo-ChurnIQ%20App-1F6E6C?style=for-the-badge&logo=streamlit&logoColor=white)](https://customer-churniq-sarthak.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

> **Live Dashboard:** [https://customer-churniq-sarthak.streamlit.app/](https://customer-churniq-sarthak.streamlit.app/)
> *(Hosted on Streamlit Community Cloud — if the app was sleeping due to inactivity, allow ~15–20 seconds for it to wake up.)*

An end-to-end, production-ready Customer Churn Prediction system built with **Python**, **scikit-learn (Logistic Regression)**, **Plotly**, and **Streamlit**.

The project transforms the IBM Telco Customer Churn dataset into a reproducible, leak-free ML pipeline, generates quantitative evaluation and error-analysis reports, and serves predictions and insights through **ChurnIQ** — an interactive retention analytics dashboard.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset Description](#dataset-description)
- [Tech Stack](#tech-stack)
- [Project Architecture](#project-architecture)
- [Data Cleaning](#data-cleaning)
- [Exploratory Data Analysis Findings](#exploratory-data-analysis-findings)
- [Feature Engineering](#feature-engineering)
- [Model Training & Hyperparameter Tuning](#model-training--hyperparameter-tuning)
- [Evaluation Results](#evaluation-results)
- [Error Analysis](#error-analysis)
- [Running Locally](#running-locally)
- [Screenshots](#screenshots)
- [Testing](#testing)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

ChurnIQ covers the full machine learning lifecycle:

- **EDA & Cleaning:** Preserved exploration notebook (`notebooks/01_data_exploration.ipynb`) plus automated, deterministic preprocessing (`src/preprocessing.py`).
- **Reproducible ML Pipeline:** Stratified 80/20 split, leak-free `ColumnTransformer` + `Pipeline`, engineered feature ablation, and 5-fold stratified `GridSearchCV` tuning for Logistic Regression.
- **Honest Model Selection:** The held-out test set (1,409 records) remains completely untouched until final evaluation. Model and feature-set selection use cross-validation ROC-AUC only.
- **Interpretability & Error Analysis:** Exact log-odds risk driver contributions per customer, global standardized coefficients, out-of-fold threshold trade-off analysis, and segment-level FP/FN diagnostics.
- **Interactive Dashboard:** A 5-page Streamlit application (`ChurnIQ`) featuring a warm-neutral, minimal SaaS interface powered by Plotly, **global sidebar CSV upload & batch scoring**, and live JSON/joblib artifacts — zero hardcoded metrics.
- **Automated Tests:** 13 `pytest` tests covering cleaning, missing values, feature engineering, model persistence, prediction validation, raw CSV batch scoring, and Streamlit smoke rendering.

---

## Problem Statement

Acquiring a new telecom subscriber costs significantly more than retaining an existing one. With **26.54%** of customers churning in the snapshot dataset (**1,869** of **7,043** accounts; **\$139,130.85/month** in recurring charges at risk), predicting who is likely to leave allows retention teams to prioritize proactive outreach before cancellation occurs.

Because churn is the **minority class**, optimizing accuracy alone can mask poor churn detection. This project tracks **ROC-AUC**, **Precision**, **Churn Recall**, **F1-score**, and **Average Precision**, and quantifies the cost trade-off between **false negatives** (missed churners) and **false positives** (unnecessary retention offers).

---

## Dataset Description

- **Source:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (IBM Telco Customer Churn dataset)
- **Records:** `7,043` unique customers (`0` duplicate rows, `0` duplicate `customerID` values)
- **Original Columns:** `21` (1 identifier `customerID`, 1 target `Churn`, 3 numeric features `tenure`, `MonthlyCharges`, `TotalCharges`, and 16 categorical/binary account & service attributes)
- **Target Distribution:** `5,174` Retained (`73.46%`) | `1,869` Churned (`26.54%`)
- **Monthly Revenue Snapshot:** `\$456,116.60` total (`\$139,130.85` from churned accounts)

---

## Tech Stack

- **Data & Modeling:** Python 3.12, `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`
- **Visualization & Dashboard:** `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **Exploration:** `jupyter`
- **Testing:** `pytest`

All dependencies are free and open-source, with no paid APIs or heavy local compute required.

---

## Project Architecture

```text
Customer-Churn-Prediction/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Original raw dataset (untouched)
│   └── processed/
│       └── telco_churn_clean.csv                  # Cleaned dataset + engineered columns
├── notebooks/
│   └── 01_data_exploration.ipynb                  # Original EDA notebook (preserved)
├── src/
│   ├── __init__.py
│   ├── config.py                                  # Paths, schema, constants, random seed
│   ├── preprocessing.py                           # Cleaning, feature engineering, ColumnTransformer
│   ├── train.py                                   # CV ablation, GridSearchCV tuning, model selection
│   ├── evaluate.py                                # Metrics, error analysis, EDA summary, static plots
│   └── predict.py                                 # Validation, joblib inference, log-odds drivers, plays
├── models/
│   ├── baseline_pipeline.joblib                   # Fitted baseline Logistic Regression pipeline
│   └── churn_model_pipeline.joblib                # Deployed selected pipeline
├── reports/
│   ├── metrics.json                               # Real CV/test metrics, curves, OOF thresholds
│   ├── eda_summary.json                           # Segment churn rates & KPI aggregates
│   ├── error_analysis.json                        # FP/FN stats & segment error breakdowns
│   ├── feature_coefficients.json                  # Global Logistic Regression weights & odds ratios
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── model_comparison.png
│   └── error_analysis_segments.png
├── app/
│   ├── streamlit_app.py                           # ChurnIQ entrypoint & sidebar navigation
│   └── components/
│       ├── styles.py                              # Warm off-white / charcoal / muted-teal theme
│       ├── charts.py                              # Reusable Plotly chart builders
│       └── views.py                               # 5 dashboard pages
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model_and_predict.py
│   └── test_app_smoke.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Data Cleaning

Verified both in `notebooks/01_data_exploration.ipynb` and programmatically in `src/preprocessing.py`:

- `TotalCharges` was stored as an `object`/string column.
- Exactly **11** blank string values were found in `TotalCharges`.
- All **11** blank rows belonged to newly onboarded customers with `tenure = 0` and `Churn = No`.
- Whitespace was stripped, blank `TotalCharges` values were converted to `0.0`, and the column was cast to `float64`.
- `customerID` is excluded from model features; `Churn` is mapped to binary (`Yes -> 1`, `No -> 0`).
- Deduplication runs strictly on raw data (while `customerID` is present), never inside sklearn `transform()`.
- No duplicate rows or duplicate customer IDs were present in the source file.

---

## Exploratory Data Analysis Findings

Descriptive churn rates computed directly from `data/processed/telco_churn_clean.csv` (matching the existing notebook findings):

| Dimension | Segment | Customers | Churned | Churn Rate |
|---|---|---:|---:|---:|
| **Overall** | All customers | 7,043 | 1,869 | **26.54%** |
| **Contract** | Month-to-month | 3,875 | 1,655 | **42.71%** |
| | One year | 1,473 | 166 | 11.27% |
| | Two year | 1,695 | 48 | 2.83% |
| **Tenure (months)** | 0–12 | 2,186 | 1,037 | **47.44%** |
| | 13–24 | 1,024 | 294 | 28.71% |
| | 25–48 | 1,594 | 325 | 20.39% |
| | 49–60 | 832 | 120 | 14.42% |
| | 61–72 | 1,407 | 93 | 6.61% |
| **Payment Method** | Electronic check | 2,365 | 1,071 | **45.29%** |
| | Mailed check | 1,612 | 308 | 19.11% |
| | Bank transfer (automatic) | 1,544 | 258 | 16.71% |
| | Credit card (automatic) | 1,522 | 232 | 15.24% |
| **Internet Service** | Fiber optic | 3,096 | 1,297 | **41.89%** |
| | DSL | 2,421 | 459 | 18.96% |
| | No internet service | 1,526 | 113 | 7.40% |
| **Senior Citizen** | Non-Senior | 5,901 | 1,393 | 23.61% |
| | Senior | 1,142 | 476 | **41.68%** |
| **Online Security** | No | 3,498 | 1,461 | **41.77%** |
| | Yes | 2,019 | 295 | 14.61% |
| | No internet service | 1,526 | 113 | 7.40% |
| **Tech Support** | No | 3,473 | 1,446 | **41.64%** |
| | Yes | 2,044 | 310 | 15.17% |
| | No internet service | 1,526 | 113 | 7.40% |
| **Paperless Billing** | Yes | 4,171 | 1,400 | **33.57%** |
| | No | 2,872 | 469 | 16.33% |

> **Note:** These figures represent **observed descriptive associations**, not causal relationships.

---

## Feature Engineering

Four domain-motivated engineered features were evaluated and saved to `data/processed/telco_churn_clean.csv` for analytics and ablation testing:

1. **`AvgMonthlyCharge`** — `TotalCharges / tenure` when `tenure > 0`, otherwise `MonthlyCharges` (historical average monthly spend).
2. **`ChargeDelta`** — `MonthlyCharges - AvgMonthlyCharge` (signals current billing changes vs. historical average).
3. **`TenureGroup`** — EDA-aligned tenure cohorts (`0-12`, `13-24`, `25-48`, `49-60`, `61-72` months) to capture non-linear early-tenure risk.
4. **`ServiceCount`** — count of active internet add-on subscriptions (`0–6`: `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).

**Empirical CV Ablation Result (Training Set Only):**

| Feature Set | 5-Fold CV ROC-AUC | CV F1 | CV Recall | CV Precision |
|---|---:|---:|---:|---:|
| Raw cleaned features (19 cols) | **0.8461 ± 0.0126** | 0.5924 | 0.5438 | 0.6521 |
| Raw + 4 engineered features (23 cols) | 0.8459 ± 0.0114 | 0.5926 | 0.5358 | 0.6647 |

Because adding the 4 engineered features slightly lowered CV ROC-AUC (`-0.0002`) — likely due to collinearity with existing numeric and one-hot columns in a linear model — **the pipeline automatically kept the 19 cleaned raw features for final tuning** while retaining the engineered columns in `telco_churn_clean.csv` for dashboard analytics and error analysis.

---

## Model Training & Hyperparameter Tuning

- **Algorithm:** Logistic Regression (`scikit-learn 1.9.1`, using `l1_ratio` for L2/L1/ElasticNet regularization without deprecated `penalty` arguments).
- **Split:** Stratified 80/20 (`5,634` train / `1,409` test, `26.54%` churn in both sets, `random_state=42`).
- **Preprocessing:** `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown="ignore")` on categorical features inside `ColumnTransformer` + `Pipeline` (fit strictly on training folds).
- **Cross-Validation:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)`.
- **Tuning Grid:** `C` ∈ `[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]`, `class_weight` ∈ `[None, "balanced"]`, across L2 (`lbfgs`), L1 (`liblinear`), and ElasticNet (`saga`, `l1_ratio=0.5`).
- **Selection Rule:** Best **CV ROC-AUC** strictly on training folds (test set untouched).

**Best Hyperparameters Selected:**

```python
{"C": 5.0, "class_weight": None, "l1_ratio": 0.0, "solver": "lbfgs"}
```

**Class Weighting Trade-Off (5-Fold CV):**

| Class Weight | Best Params | CV ROC-AUC | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---|---:|---:|---:|---:|---:|
| `None` (deployed) | `C=5.0, L2, lbfgs` | **0.8464** | **0.8035** | **0.6548** | 0.5492 | 0.5968 |
| `balanced` | `C=10.0, L2, lbfgs` | 0.8462 | 0.7480 | 0.5162 | **0.8000** | **0.6274** |

---

## Evaluation Results

Measured on the untouched **held-out test set** (`1,409` customers: `1,035` Retained, `374` Churned) at default threshold `0.50`:

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Logistic Regression** | 0.8461 ± 0.0126 | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8420 | 0.6337 |
| **Tuned Logistic Regression (Deployed)** | **0.8464 ± 0.0128** | **0.8055** | **0.6572** | **0.5588** | **0.6040** | **0.8415** | **0.6293** |

**Confusion Matrix (Deployed Model, Test Set, Threshold = 0.50):**

| | Predicted Stay | Predicted Churn |
|---|---:|---:|
| **Actual Stay (1,035)** | **TN = 926** (89.5%) | FP = 109 (10.5%) |
| **Actual Churn (374)** | FN = 165 (44.1%) | **TP = 209** (55.9%) |

**Out-of-Fold Threshold Trade-Off (Training Set Only):**

Lowering the decision threshold trades precision for substantially higher churn recall without retraining:

| Threshold | Accuracy | Precision | Recall | F1-Score | Predicted Churn Rate |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.7425 | 0.5092 | **0.8167** | 0.6273 | 42.56% |
| 0.30 | 0.7652 | 0.5404 | 0.7692 | 0.6348 | 37.77% |
| **0.35 (Best OOF F1)** | 0.7813 | 0.5700 | 0.7164 | **0.6349** | 33.35% |
| 0.40 | 0.7900 | 0.5933 | 0.6635 | 0.6265 | 29.68% |
| 0.50 (Default) | 0.8035 | 0.6547 | 0.5492 | 0.5973 | 22.26% |
| 0.60 | 0.7978 | 0.7124 | 0.3993 | 0.5118 | 14.87% |

---

## Error Analysis

Examining the `274` misclassifications (`109` FP, `165` FN) on the `1,409`-customer test set (`reports/error_analysis.json`):

| Outcome | Count | Share | Mean Tenure (mo) | Mean Monthly (\$) | Mean Add-ons | Mean Pred Prob |
|---|---:|---:|---:|---:|---:|---:|
| **TP** | 209 | 14.83% | 9.8 | 78.69 | 1.40 | 0.65 |
| **TN** | 926 | 65.72% | 40.4 | 58.64 | 2.14 | 0.14 |
| **FP** | 109 | 7.74% | 12.9 | 80.64 | 1.46 | 0.63 |
| **FN** | 165 | 11.71% | 24.9 | 65.27 | 1.98 | 0.28 |

Key observed error patterns:

- **All 109 False Positives occurred in `Month-to-month` contracts** (`24.55%` FP rate in that segment), typically short-tenure (`12.9` mo mean) and higher-bill (`\$80.64` mean) accounts that stayed despite matching high-risk historical profiles.
- **Borderline uncertainty accounts for nearly a third of errors:** `234` test customers (`16.6%`) had predicted probabilities between `0.40` and `0.60`, producing `89` errors (`38.0%` error rate).
- **Contract-length blind spot at threshold 0.50:** The model predicted zero churners among `One year` (`36` actual churners, `100%` FN rate) and `Two year` (`9` actual churners, `100%` FN rate) contracts because their baseline churn rates are very low (`12.0%` and `2.7%` in the test split).
- **DSL & longer-tenure churners are harder to flag:** `DSL` had a `73.2%` FN rate (`71/97`), and customers in `61-72` months had a `100%` FN rate (`16/16`). These accounts lack strong static risk signals — likely reflecting unobserved triggers (service outages, life events, competitor promotions).

---

## Live Deployment

- **App URL:** [https://customer-churniq-sarthak.streamlit.app/](https://customer-churniq-sarthak.streamlit.app/)
- **Repository:** [https://github.com/Sarthak-2085/customer-churn-prediction](https://github.com/Sarthak-2085/customer-churn-prediction)
- **Platform:** Streamlit Community Cloud (Python `3.12`, entrypoint `app/streamlit_app.py`)
- **CSV Upload Support:** Upload any `.csv` with the 19 required customer feature columns from the sidebar (`Data Source`) or under **Churn Prediction → Batch CSV Scoring** to clean and score rows instantly using the saved model (does not retrain in the browser).

## Running Locally

From the project root on Windows PowerShell:

```powershell
# 1. Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Install dependencies if setting up fresh
pip install -r requirements.txt

# 3. Run the end-to-end training, tuning, and evaluation pipeline
python -m src.train

# 4. Run automated tests
.\.venv\Scripts\pytest.exe -v

# 5. Launch the ChurnIQ Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

The dashboard opens in your browser at `http://localhost:8501` and loads the saved artifacts from `models/`, `reports/`, and `data/processed/`.

---

## Screenshots

Static evaluation charts generated by `src/train.py` are available in `reports/`:

- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/precision_recall_curve.png`
- `reports/model_comparison.png`
- `reports/error_analysis_segments.png`

*Dashboard UI screenshots — placeholders (capture after launching locally):*

- `docs/screenshots/01_executive_overview.png` — *Executive Overview*
- `docs/screenshots/02_customer_analytics.png` — *Customer Analytics*
- `docs/screenshots/03_churn_prediction.png` — *Churn Prediction*
- `docs/screenshots/04_model_performance.png` — *Model Performance*
- `docs/screenshots/05_business_insights.png` — *Business Insights*

---

## Testing

Run the test suite with:

```powershell
.\.venv\Scripts\pytest.exe -v
```

Test coverage includes:
- `tests/test_preprocessing.py`: raw dataset schema, exact handling of the 11 blank `TotalCharges` values, zero-tenure feature engineering safety, `customerID` removal, stratified split integrity, duplicate-row preservation inside `ChurnFeatureEngineer`, and unseen category handling.
- `tests/test_model_and_predict.py`: saved joblib pipeline loading, prediction output schema and ordering, risk-tier assignment, input/consistency validation errors, and batch scoring.
- `tests/test_app_smoke.py`: headless Streamlit `AppTest` verifying all 5 ChurnIQ pages render cleanly with no exceptions.

---

## Limitations & Future Improvements

- **Static snapshot data:** The dataset lacks temporal usage trends, customer support ticket counts, outage logs, and billing-history changes. Those behavioral features would likely improve detection of mid- and long-tenure churners.
- **Collinearity in Logistic Regression coefficients:** Because `OneHotEncoder(drop=None)` retains every category and `MonthlyCharges` correlates strongly with `Fiber optic` and streaming add-ons, individual standardized weights split shared variance (e.g., all seven `"No internet service"` indicators share the same L2 weight `-0.5084`). Interpret coefficients as joint statistical associations, not isolated causal effects.
- **Observational vs. causal:** Retention recommendations should be validated through randomized A/B holdout tests before broad rollout.
- **Future enhancements:**
  - Benchmark tree-based models (e.g., LightGBM / Gradient Boosting / Random Forest) alongside Logistic Regression to capture non-linear feature interactions.
  - Add cost-sensitive threshold selection tied to actual customer lifetime value (CLV) and retention offer cost.
  - Add probability calibration checks (reliability diagram / Brier score).
