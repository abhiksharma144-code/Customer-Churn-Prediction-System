# ChurnSense — Customer Retention Intelligence

> **Understand churn. Identify risk. Make better retention decisions.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-6.9-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-1E3A8A.svg)](LICENSE)
[![Deploy on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=abhiksharma144-code/Customer-Churn-Prediction-System&branch=main&mainModule=app.py)

**ChurnSense** is an end-to-end **Data Science & Machine Learning web application** that analyzes historical telecom customer churn, compares classification models using a leakage-free Scikit-learn pipeline, and delivers single-customer and batch CSV churn-risk predictions through a clean, Stripe/Tremor-inspired light executive analytics dashboard.

> **Disclaimer:** Built for **educational and portfolio demonstration** using the public **IBM Telco Customer Churn** sample dataset. Predictions are probabilistic estimates (not guarantees), and observed correlations do **not** prove causation.

---

## Launch on Streamlit Community Cloud

> **Live App Status:** Ready for one-click deployment on Streamlit Community Cloud (**not yet publicly deployed** — once deployed, paste your `https://<your-app>.streamlit.app` URL here).

- **One-Click Deploy Link:** [Deploy ChurnSense on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=abhiksharma144-code/Customer-Churn-Prediction-System&branch=main&mainModule=app.py)
- **Streamlit Cloud Console:** [https://share.streamlit.io](https://share.streamlit.io)

Quick 3-step launch:
1. Click the **Deploy ChurnSense on Streamlit Community Cloud** link above and sign in with GitHub.
2. Confirm **Repository:** `abhiksharma144-code/Customer-Churn-Prediction-System`, **Branch:** `main`, **Main file path:** `app.py` (select **Python 3.11** under *Advanced settings*).
3. Click **Deploy!** — on first load, `src/bootstrap.py` automatically downloads the public IBM CSV and trains both models once (~3.4s).

*(See the full [Deployment Guide](#deployment-guide--streamlit-community-cloud) below for verification steps and troubleshooting.)*

---

## Dashboard Screenshots

*All screenshots below are captured directly from the locally running ChurnSense application.*

| Home Dashboard | Overview & Dynamic KPIs |
| :---: | :---: |
| ![ChurnSense Home](assets/screenshots/home.png) | ![ChurnSense Overview](assets/screenshots/overview.png) |

| Exploratory Data Analysis (EDA) | Model Performance & Diagnostics |
| :---: | :---: |
| ![ChurnSense EDA](assets/screenshots/eda.png) | ![ChurnSense Model Performance](assets/screenshots/model_performance.png) |

**Predict Churn (Single Customer & Batch CSV Scoring)**

![ChurnSense Predict Churn](assets/screenshots/predict_churn.png)

---

## Problem Statement & Business Impact

Acquiring a new subscription customer typically costs more than retaining an existing one. Retention teams need a clear, data-backed workflow to:
1. Measure observed churn rates across contracts, tenure groups, services, and payment methods.
2. Identify segments with higher historical churn without relying on guesswork.
3. Score individual accounts or uploaded customer lists with estimated churn probabilities.
4. Translate model metrics (Precision vs. Recall) into practical outreach decisions.

---

## Core Features

| Page | Highlights |
|---|---|
| **Home (`app.py`)** | Live dataset/model readiness badges, headline KPIs, and navigation guide |
| **1. Overview** | 5 dynamic KPI cards + auto-generated plain-language summary responding live to sidebar filters |
| **2. EDA** | 9 interactive Plotly charts (churn balance, contract, tenure group, internet service, payment method, monthly charges & tenure histograms, charges box plot, correlation heatmap) with correlation ≠ causation guidance |
| **3. Customer Explorer** | Filterable customer table, `customerID` search, column toggle, and CSV export |
| **4. Model Performance** | Logistic Regression vs. Random Forest comparison, plain-English metric glossary, exact confusion-matrix trade-off cards, overlaid ROC curves, classification reports, and Top-10 feature importance table & chart |
| **5. Predict Churn** | Single-customer form + probability gauge + factor breakdown + model switcher + configurable Low/Medium/High risk thresholds + Batch CSV upload (10 MB limit, schema validation, missing-value warnings, sample template & downloadable results) |
| **6. Insights** | Data-supported observations paired with general, clearly labeled retention suggestions |

---

## Machine Learning Methodology & Evaluation

### Data Preparation (Zero Data Leakage)
- **Dataset:** Public IBM Telco Customer Churn (`7,043` rows × `21` columns, `0` duplicate rows/IDs).
- **Target (`Churn`):** `No` = **5,174 (73.46%)**, `Yes` = **1,869 (26.54%)** — moderately imbalanced.
- **Data cleaning:** Excluded `customerID` from features; converted `TotalCharges` safely with `pd.to_numeric(..., errors="coerce")`, turning **11 blank string rows** (all with `tenure = 0`) into `NaN`.
- **Train/Test split:** Stratified **80 / 20** split (`5,634` train / `1,409` test, `random_state=42`) so both splits preserve the **26.54%** churn rate.
- **Pipeline:** All transformations live inside a Scikit-learn `ColumnTransformer` + `Pipeline` fitted **only on the training split**:
  - Numeric (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()` (for Logistic Regression only).
  - Categorical (15 features): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.

### Actual Held-Out Test Results (`1,409` customers, `random_state=42`)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** *(linear baseline)* | 0.8055 | 0.6572 | **0.5588** | **0.6040** | 0.8419 |
| **Random Forest** *(selected)* | 0.8041 | **0.6690** | 0.5187 | 0.5843 | **0.8428** |

**Exact Confusion Matrix Breakdown (out of `1,035` retained and `374` churned test customers):**

| Model | True Negatives (Retained ✓) | False Positives (False Alarms) | False Negatives (Missed Churners) | True Positives (Churners Caught ✓) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | 926 | 109 | 165 | **209** |
| **Random Forest** *(Selected)* | **939** | **96** | 180 | 194 |

### Logistic Regression vs. Random Forest (Simple English)
- **Logistic Regression** learns one weighted score per feature (after scaling) and maps it to a probability. It is fast, transparent, and lets ChurnSense show exact **per-customer directional contributions** (positive pushes toward churn; negative pushes toward staying).
- **Random Forest** averages **200 decision trees** (`max_depth=10`, `min_samples_leaf=5`). It naturally captures **non-linear interactions** (for example, short tenure combined with a month-to-month contract and no tech support) without requiring feature scaling.

### Why ROC-AUC Was Used for Model Selection
Because **73.46%** of customers did *not* churn, a lazy model that predicts "No" for everyone would still score **73.46% accuracy** while catching zero churners. Therefore, accuracy alone is misleading. **ROC-AUC** measures how reliably a model ranks actual churners higher than retained customers across *all* probability thresholds (`0.50` = random guessing, `1.00` = perfect ranking), making it a fair threshold-independent criterion (with **F1-score** as the tie-breaker).

### The Precision–Recall Trade-off
- **Random Forest** achieves higher **Precision** (`0.6690` vs. `0.6572`) and fewer false alarms (`96` vs. `109`), which helps when retention offers are **expensive** (e.g., large bill credits).
- **Logistic Regression** achieves higher **Recall** (`0.5588` vs. `0.5187`) and catches **15 more actual churners** (`209` vs. `194`), which is preferable when outreach is **low-cost** (e.g., a friendly check-in email).
- On the **Predict Churn** page, users can switch between both models and adjust the Low / Medium / High risk thresholds live.

### Top Predictive Features (Importance & Drivers)
Both models consistently highlight tenure, billing totals/charges, contract flexibility, and internet/support services:

| Rank | Random Forest (Gini Importance) | Logistic Regression (Largest `\|Coefficient\|`) |
|---:|---|---|
| 1 | `tenure` (`0.1543`) | `tenure` (`-1.2413`, lowers risk) |
| 2 | `TotalCharges` (`0.1146`) | `Contract = Two year` (`-0.7723`, lowers risk) |
| 3 | `Contract = Month-to-month` (`0.1067`) | `InternetService = DSL` (`-0.6524`, lowers risk) |
| 4 | `MonthlyCharges` (`0.0711`) | `InternetService = Fiber optic` (`+0.6400`, raises risk) |
| 5 | `OnlineSecurity = No` (`0.0629`) | `MonthlyCharges` (`-0.5964`, lowers risk) |
| 6 | `InternetService = Fiber optic` (`0.0579`) | `Contract = Month-to-month` (`+0.5793`, raises risk) |
| 7 | `TechSupport = No` (`0.0488`) | `TotalCharges` (`+0.5167`, raises risk) |
| 8 | `PaymentMethod = Electronic check` (`0.0432`) | `PaperlessBilling = No` (`-0.3433`, lowers risk) |

*Note: Feature importance reflects predictive usefulness inside each model—it does not prove that changing a feature causes a customer to stay.*

---

## Technology Stack

- **Language:** Python 3.11
- **Web App & UI:** Streamlit (`st.navigation`), custom light executive CSS (`.streamlit/config.toml` + `assets/styles.css`)
- **Data & Math:** Pandas, NumPy
- **Visualization:** Plotly Express & Plotly Graph Objects
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`, `RandomForestClassifier`), Joblib
- **Quality & Testing:** Pytest (`13` automated unit tests), Git

---

## Project Structure

```text
Customer Churn Prediction System/
├── .streamlit/config.toml        # Light executive theme & 10 MB upload limit
├── app.py                        # Home dashboard entry point
├── pages/
│   ├── 1_Overview.py
│   ├── 2_EDA.py
│   ├── 3_Customer_Explorer.py
│   ├── 4_Model_Performance.py
│   ├── 5_Predict_Churn.py
│   └── 6_Insights.py
├── src/
│   ├── bootstrap.py            # First-start dataset download & model training setup
│   ├── data_loader.py            # CSV loading, cleaning & upload validation
│   ├── eda.py                    # KPIs, insights & 9 Plotly chart builders
│   ├── evaluate.py               # Metrics, ROC, confusion matrix & feature drivers
│   ├── inspect_data.py           # Raw dataset schema & quality checker
│   ├── predict.py                # Single & batch scoring + explanations
│   ├── preprocessing.py          # ColumnTransformer & stratified split
│   ├── train.py                  # Training, comparison & Joblib artifact export
│   ├── ui.py                     # Shared styling, cached loaders & filters
│   └── utils.py                  # Paths, schema, colors & risk helpers
├── assets/
│   ├── styles.css                # Custom SaaS styling
│   └── screenshots/              # Real screenshots from the running app
├── data/README.md                # IBM dataset source & download instructions
├── models/.gitkeep               # Trained .joblib & metadata generated here
├── tests/
│   ├── test_bootstrap.py
│   ├── test_preprocessing.py
│   └── test_predictions.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Local Setup & Quick Start (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the folder
git clone https://github.com/abhiksharma144-code/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System

# 2. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.venv\Scripts\activate
# (If PowerShell blocks Activate.ps1, run executables directly via .\.venv\Scripts\...)

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run automated tests
pytest -v

# 5. Launch ChurnSense (downloads dataset & trains models automatically on first start)
streamlit run app.py
# (Or without activation: .\.venv\Scripts\streamlit.exe run app.py)
```

*(You can also run `python src/inspect_data.py` or `python -m src.train` manually at any time.)*

---

## Dataset Source & License

- **Repository:** https://github.com/IBM/telco-customer-churn-on-icp4d
- **Direct CSV URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **License:** Apache License 2.0
- Local CSVs (`data/*.csv`) and generated model artifacts (`models/*.joblib`, `models/*.json`) are excluded from Git via `.gitignore`.

---

## Deployment Guide — Streamlit Community Cloud

> **Deployment status:** Prepared and verified locally for deployment (**not yet publicly deployed**).

ChurnSense includes a built-in **first-start setup (`src/bootstrap.py`)** designed for clean cloud containers:
- On first startup, if `data/Telco-Customer-Churn.csv` is missing, the app downloads and validates it atomically from the official IBM Apache-2.0 URL.
- If any trained model file in `models/` is missing, the app trains Logistic Regression and Random Forest automatically using `src/train.py` (~3.4 seconds end-to-end).
- Setup runs through `@st.cache_resource` with a thread lock, so normal reruns never re-download or retrain.
- Both `data/*.csv` and generated `models/*.joblib` / `models/*.json` remain excluded from Git via `.gitignore`.

### Step-by-step deployment
1. Open the 1-click deploy link: [Deploy ChurnSense on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=abhiksharma144-code/Customer-Churn-Prediction-System&branch=main&mainModule=app.py) — or go to [https://share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app → Deploy a public app from GitHub**.
2. Confirm these exact settings:

   | Setting | Value |
   |---|---|
   | **Repository** | `abhiksharma144-code/Customer-Churn-Prediction-System` |
   | **Branch** | `main` |
   | **Main file path** | `app.py` |
   | **Python version** *(Advanced settings)* | `3.11` |

3. Click **Deploy!**
4. On the very first load, wait a few seconds while ChurnSense downloads the public IBM CSV and trains the models once.
5. Verify all pages (`Home`, `Overview`, `Exploratory Analysis`, `Customer Explorer`, `Model Performance`, `Predict Churn`, `Insights & Actions`) including single-customer and batch CSV predictions.
6. Replace the placeholder note at the top of this `README.md` with your live `https://<your-app>.streamlit.app` URL.

### Quick Troubleshooting
- **First load takes a few seconds:** Normal — dataset download and model training happen once per cold container startup.
- **Transient download error:** Refresh the page; failed attempts are not cached and will retry cleanly.
- **Dependency issues on Cloud:** Confirm Python version is set to **3.11** under *Advanced settings*.

---

## Limitations & Responsible Use

- Uses a single historical sample dataset (`7,043` rows), not live production telecom data.
- Correlations and feature importances describe **associations**, not causation.
- Missing behavioral signals (support ticket text, network outages, competitor pricing) limit how far accuracy can climb.
- Model outputs are probabilistic estimates and must not replace human judgment for decisions affecting real customers.

## Future Improvements

- Tune decision thresholds using training-set cross-validation and Precision–Recall curves.
- Add SHAP explanations for per-customer tree-model attribution.
- Add a lightweight third model (e.g., Gradient Boosting) to test whether ROC-AUC improves further.
- Add GitHub Actions CI to automatically run `pytest` on every push.

---

## Resume-Ready Bullet Points

**Customer Churn Prediction System (ChurnSense) | Python, Pandas, Scikit-learn, Streamlit, Plotly**
- Built an end-to-end multipage churn analytics dashboard over **7,043** IBM Telco records featuring dynamic KPIs, filterable customer exploration, and **9** interactive Plotly visualizations.
- Engineered a leakage-free Scikit-learn `ColumnTransformer` pipeline and evaluated **Logistic Regression** (ROC-AUC `0.8419`, F1 `0.6040`, Recall `0.5588`) vs. **Random Forest** (ROC-AUC `0.8428`, Precision `0.6690`) on a stratified 80/20 test set.
- Implemented single-customer and batch CSV prediction workflows with schema validation, configurable risk thresholds, factor-level explanations, and downloadable CSV outputs, backed by **13** passing Pytest unit tests.
