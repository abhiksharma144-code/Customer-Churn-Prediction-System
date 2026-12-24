# ChurnSense — Customer Retention Intelligence

> *Understand churn. Identify risk. Make better retention decisions.*

**ChurnSense** is an end-to-end Data Science & Machine Learning web application built with **Python, Pandas, Scikit-learn, Plotly, and Streamlit**. It analyzes historical telecom customer churn, compares classification models without data leakage, and provides single-customer and batch CSV churn-risk predictions.

> **Educational & Portfolio Use Only:** ChurnSense uses the public historical **IBM Telco Customer Churn** sample dataset. Predictions are probabilistic estimates (not guarantees), and observed correlations do not prove causation.

---

## Problem Statement & Business Use Case

Acquiring new customers typically costs more than keeping existing ones. A customer-retention team needs a clear, practical tool to:
- Monitor observed churn rates across customer segments.
- Explore which contracts, tenure ranges, services, and billing methods show higher historical churn.
- Estimate churn risk for individual customers or uploaded customer lists.
- Prioritize friendly, transparent retention outreach based on data rather than guesswork.

---

## Dataset Source & License

- **Dataset:** Public IBM Telco Customer Churn CSV (`7,043` rows × `21` columns)
- **Official Repository:** https://github.com/IBM/telco-customer-churn-on-icp4d
- **Direct CSV URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Repository License:** Apache License 2.0
- **Note:** `data/*.csv` is excluded via `.gitignore`. Download it locally using the command below (also documented in [data/README.md](data/README.md)).

**Observed dataset facts (verified by `src/inspect_data.py`):**
- `7,043` rows, `21` columns, `0` duplicate rows, `0` duplicate `customerID`s.
- Target (`Churn`): `No` = **5,174 (73.46%)**, `Yes` = **1,869 (26.54%)**.
- `TotalCharges` contained **11 blank string rows** (all with `tenure = 0`), converted cleanly to `NaN` and imputed inside the ML pipeline using the training-set median.

---

## Features

- **Home (`app.py`)** — Live dataset/model status badges, key metrics, and navigation guide.
- **1. Overview** — Dynamic KPI cards (Total Customers, Churned, Churn Rate, Retained, Avg Monthly Charges) + auto-generated plain-language summary responding to sidebar filters.
- **2. Exploratory Data Analysis (EDA)** — 9 interactive Plotly charts:
  - Churn vs. retained counts
  - Churn rate by contract type, tenure group, internet service, and payment method
  - Monthly charges & tenure distributions
  - Monthly charges vs. churn box plot
  - Numeric feature correlation heatmap
- **3. Customer Explorer** — Search by `customerID`, filter by contract/tenure/service/churn, and export the filtered table as CSV.
- **4. Model Performance** — Side-by-side comparison of **Logistic Regression** and **Random Forest** with Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, ROC Curves, Classification Report, and Top Feature Drivers.
- **5. Predict Churn** — Single-customer form with gauge chart, configurable Low/Medium/High risk thresholds, model switcher, plain-language factor explanations, plus **Batch CSV upload**, validation, scoring, template download, and downloadable predictions CSV.
- **6. Insights & Retention Ideas** — Data-supported observations paired with general, clearly labeled retention suggestions.

---

## Technology Stack

- **Python 3.11**
- **Streamlit** — Web dashboard & multipage UI
- **Pandas & NumPy** — Data loading, cleaning, and calculations
- **Plotly** — Interactive visualizations
- **Scikit-learn** — `Pipeline`, `ColumnTransformer`, imputation, scaling, encoding, models, and metrics
- **Joblib** — Saving and loading fitted pipelines
- **Pytest** — Unit testing

---

## Project Structure

```text
Customer Churn Prediction System/
├── .streamlit/
│   └── config.toml            # Dark navy theme & 10 MB upload limit
├── app.py                     # Home page entry point
├── pages/
│   ├── 1_Overview.py
│   ├── 2_EDA.py
│   ├── 3_Customer_Explorer.py
│   ├── 4_Model_Performance.py
│   ├── 5_Predict_Churn.py
│   └── 6_Insights.py
├── src/
│   ├── data_loader.py         # Loading, cleaning & upload validation
│   ├── eda.py                 # KPI, insight & Plotly chart helpers
│   ├── evaluate.py            # Metrics, ROC, confusion matrix & drivers
│   ├── inspect_data.py        # Raw CSV quality inspection script
│   ├── predict.py             # Single & batch prediction helpers
│   ├── preprocessing.py       # ColumnTransformer & stratified split
│   ├── train.py               # Model training, comparison & Joblib export
│   ├── ui.py                  # Shared CSS, sidebar filters & KPI cards
│   └── utils.py               # Paths, schema, colors & risk thresholds
├── data/
│   └── README.md              # Dataset source & download instructions
├── models/
│   └── .gitkeep               # Trained .joblib & metadata saved here
├── assets/
│   └── styles.css             # Custom dark-navy SaaS dashboard styling
├── tests/
│   ├── test_preprocessing.py
│   └── test_predictions.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Windows Setup & Run Instructions

Open **PowerShell** inside the project folder:

```powershell
# 1. Create and activate the virtual environment
py -3.11 -m venv .venv
.venv\Scripts\activate

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Download the IBM Telco Customer Churn dataset
curl.exe -fsSL -o data/Telco-Customer-Churn.csv "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

# 4. (Optional) Inspect the raw dataset
python src/inspect_data.py

# 5. Train and evaluate the ML models
python -m src.train

# 6. Run unit tests
pytest

# 7. Launch ChurnSense
streamlit run app.py
```

---

## Data Preprocessing & Model Training Approach

- `customerID` is excluded from model features.
- `TotalCharges` is converted safely via `pd.to_numeric(..., errors="coerce")` so blank strings become `NaN`.
- Stratified **80/20** train/test split (`5,634` train / `1,409` test, `random_state=42`).
- Preprocessing runs inside a Scikit-learn `ColumnTransformer` + `Pipeline` fitted **only on training data** (prevents data leakage):
  - Numeric features (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()` (for Logistic Regression only).
  - Categorical features (15 columns): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- **Selection criterion:** Highest held-out **ROC-AUC** (tie-breaker: **F1-score**), because the dataset is imbalanced (~26.5% churn).

---

## Measured Model Evaluation Results (Held-Out Test Set)

Actual output from running `python -m src.train` (`5,634` train / `1,409` test, `random_state=42`):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (baseline) | 0.8055 | 0.6572 | **0.5588** | **0.6040** | 0.8419 |
| **Random Forest** *(Selected)* | 0.8041 | **0.6690** | 0.5187 | 0.5843 | **0.8428** |

**Key trade-off:** Random Forest achieved slightly higher **ROC-AUC** (`0.8428` vs. `0.8419`) and **Precision** (`0.6690` vs. `0.6572`), while Logistic Regression achieved higher **Recall** (`0.5588` vs. `0.5187`) and **F1-score** (`0.6040` vs. `0.5843`). Users can switch between both models on the **Predict Churn** page.

---

## Screenshots

*Screenshots of the running dashboard will be added here after capturing them from your local browser.*

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (excluding `.venv/` and `data/*.csv`).
2. Note: On Streamlit Community Cloud, make sure the app either downloads the public dataset on startup or includes a permitted copy and runs `python -m src.train` during setup (or commits small trained `.joblib` artifacts if preferred).
3. In Streamlit Community Cloud, select your repository, set main file path to `app.py`, and deploy.

---

## Limitations & Responsible Use

- Historical sample data only; not live company data.
- Correlations and feature importances do **not** prove causation.
- Model outputs are probabilistic estimates and should support—never replace—human judgment.
- Do not use this educational demo to make automated high-stakes decisions affecting real customers.

## Future Improvements

- Add threshold-tuning analysis (Precision–Recall curve) using cross-validation on the training set only.
- Add SHAP explanations for tree-based models.
- Support saving and comparing multiple uploaded dataset snapshots.
- Add GitHub Actions CI to run `pytest` automatically on every push.

---

## Resume-Ready Description

**Customer Churn Prediction System (ChurnSense) | Python, Pandas, Scikit-learn, Streamlit, Plotly**
- Developed an interactive multipage dashboard to analyze telecom customer churn patterns across 7,043 records with dynamic KPIs, filters, and 9 Plotly visualizations.
- Built a reproducible, leakage-free Scikit-learn preprocessing pipeline and compared Logistic Regression (ROC-AUC 0.8419, F1 0.6040) against Random Forest (ROC-AUC 0.8428, Precision 0.6690) on a stratified held-out test set.
- Implemented single-customer and batch CSV churn-prediction workflows with schema validation, configurable risk thresholds, factor explanations, and downloadable CSV results, verified with Pytest unit tests.
