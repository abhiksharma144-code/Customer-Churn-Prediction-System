# ChurnSense — Complete Project Handoff

**Product Name:** ChurnSense — Customer Retention Intelligence  
**Tagline:** *Understand churn. Identify risk. Make better retention decisions.*  
**Project Type:** End-to-end Data Science, Machine Learning & Interactive Analytics Web App  
**Original Specification:** `ChurnSense_Antigravity_Handoff.md`  
**Local Project Path:** `c:\Users\ayush\OneDrive\Desktop\projects\Customer Churn Prediction System`  
**GitHub Repository:** https://github.com/abhiksharma144-code/Customer-Churn-Prediction-System  
**Branch:** `main` (tracking `origin/main`)  
**Current Status:** Complete, tested, redesigned, pushed to GitHub (`14` commits prior to this handoff file), and prepared for Streamlit Community Cloud (**not yet deployed publicly**).

> **Important integrity note:** Every number, dataset fact, model score, confusion matrix count, package version, test result, and commit hash in this handoff was verified directly from command outputs during development. Nothing is fabricated or estimated.

---

## 1. Project Purpose & Responsible-Use Scope

ChurnSense helps a business analyst or customer-retention team:
- Explore historical customer churn patterns interactively across contracts, tenure, internet services, payment methods, and billing charges.
- Compare two classification models (**Logistic Regression** and **Random Forest**) honestly on a held-out test set without data leakage.
- Predict churn probability for a single customer or upload a CSV for batch scoring with configurable risk tiers and downloadable results.
- Review careful, data-supported observations paired with general retention suggestions.

**Scope & Ethics:**
- Built for **educational and portfolio demonstration only** (BCA Data Science & AI portfolio project).
- Uses the public historical **IBM Telco Customer Churn** sample dataset — **not** live company data.
- Predictions are **probabilistic estimates**, never guarantees of customer behavior.
- Observed correlations and feature importances do **not** prove causation.

---

## 2. Development Environment & Verified Dependencies

During initial inspection, neither Python nor Git was installed on the Windows laptop (only the 0-byte Windows Store `python.exe` stub existed). Both were installed via `winget`, and an isolated `.venv` virtual environment was created inside the project folder.

| Tool / Package | Status | Verified Version |
|---|---|---|
| **OS** | Windows (PowerShell 5.1) | — |
| **Python** | Installed via `winget` (`user` scope) + `.venv` | `3.11.9` |
| **Git** | Installed via `winget` | `2.56.1.windows.2` |
| **Streamlit** | In `.venv` / `requirements.txt` | `1.69.0` |
| **Pandas** | In `.venv` / `requirements.txt` | `2.3.3` |
| **NumPy** | In `.venv` / `requirements.txt` | `2.4.6` |
| **Plotly** | In `.venv` / `requirements.txt` | `6.9.0` |
| **Scikit-learn** | In `.venv` / `requirements.txt` | `1.9.1` |
| **Joblib** | In `.venv` / `requirements.txt` | `1.6.0` |
| **Pytest** | In `.venv` / `requirements.txt` | `8.4.2` |

- `pip check` verified: **`No broken requirements found.`**
- Lightweight CPU-only stack (no GPU, no heavy deep-learning packages, no extra package needed for first-start CSV downloads — uses Python's standard library `urllib.request`).

---

## 3. Dataset Source, License & Inspection Findings

- **Dataset:** IBM Telco Customer Churn
- **Official Repository:** https://github.com/IBM/telco-customer-churn-on-icp4d
- **Direct CSV URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Repository License:** **Apache License 2.0**
- **Local File:** `data/Telco-Customer-Churn.csv` (`947.7 KB`) — **ignored by Git** via `.gitignore`
- **Inspection Script:** `src/inspect_data.py`

### Verified Raw Data Facts
- **Dimensions:** `7,043` rows × `21` columns
- **Duplicate full rows:** `0`
- **Duplicate `customerID`s:** `0`
- **Target column (`Churn`):**
  - `No` (Retained): **`5,174`** (`73.46%`)
  - `Yes` (Churned): **`1,869`** (`26.54%`)
  - *(Moderately imbalanced — accuracy alone is misleading.)*
- **Hidden missing values:** `TotalCharges` loaded as `object` (text) because **`11` rows contain blank/whitespace strings** (all with `tenure = 0`, brand-new customers not yet billed a full cycle). Converted cleanly with `pd.to_numeric(..., errors="coerce")` so the ML pipeline imputes them using the **training-set median**.
- **Identifier excluded from ML:** `customerID`
- **Model feature columns (`19` total):**
  - Numeric (`4`): `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
  - Categorical (`15`): `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

---

## 4. Complete Project Structure

```text
Customer Churn Prediction System/
├── .streamlit/
│   └── config.toml                    # Light theme (#F8F9FB, #1E3A8A) & 10 MB upload limit
├── app.py                             # Main entry: page config, bootstrap setup, st.navigation
├── pages/
│   ├── 0_Home.py                      # Status pills, 4 KPIs, module guide, model snapshot
│   ├── 1_Overview.py                  # 5 dynamic KPIs, auto summary, 3 snapshot charts
│   ├── 2_EDA.py                       # 9 interactive Plotly charts + correlation!=causation notes
│   ├── 3_Customer_Explorer.py         # Searchable, filterable table + CSV export
│   ├── 4_Model_Performance.py         # Metrics, ROC, Confusion Matrix, Trade-off, Top-10 drivers
│   ├── 5_Predict_Churn.py             # Single form, gauge, factors, batch CSV upload & download
│   └── 6_Insights.py                  # Data-supported observations + labeled retention ideas
├── src/
│   ├── __init__.py
│   ├── bootstrap.py                   # First-start atomic CSV download & model training (thread-safe)
│   ├── data_loader.py                 # CSV loading, cleaning, EDA helper columns & upload validation
│   ├── eda.py                         # Dynamic KPIs, summaries, insights & 9 Plotly chart builders
│   ├── evaluate.py                    # Metrics, confusion matrix, ROC curve & feature importance
│   ├── inspect_data.py                # Standalone raw CSV quality checker
│   ├── predict.py                     # Saved pipeline loader, single & batch scoring, explanations
│   ├── preprocessing.py               # ColumnTransformer, Pipeline & stratified train/test split
│   ├── train.py                       # Trains & compares LogReg vs RF, saves .joblib & metadata
│   ├── ui.py                          # Theme injection, sidebar brand, KPI cards, cached loaders, filters
│   └── utils.py                       # Paths, dataset URL, schema, light color palette, risk tiers
├── assets/
│   ├── styles.css                     # Custom Stripe/Tremor-inspired light executive CSS
│   └── screenshots/                   # 5 real 1440x960 captures from the redesigned live app
│       ├── home.png
│       ├── overview.png
│       ├── eda.png
│       ├── model_performance.png
│       └── predict_churn.png
├── data/
│   ├── README.md                      # Dataset source, license & download command
│   └── Telco-Customer-Churn.csv       # [IGNORED BY GIT] Auto-downloaded on first start if missing
├── models/
│   ├── .gitkeep
│   ├── churnsense_best_pipeline.joblib      # [IGNORED BY GIT] Selected best model (RF)
│   ├── logistic_regression_pipeline.joblib  # [IGNORED BY GIT] LogReg baseline
│   ├── random_forest_pipeline.joblib        # [IGNORED BY GIT] Random Forest
│   └── model_metadata.json                  # [IGNORED BY GIT] Metrics, ROC, CM, drivers
├── tests/
│   ├── test_bootstrap.py              # 4 unit tests for first-start setup & failure safety
│   ├── test_preprocessing.py          # 5 unit tests for cleaning, schema & unseen categories
│   └── test_predictions.py            # 4 unit tests for thresholds, single & batch scoring
├── .gitignore                         # Excludes .venv, CSVs, models, secrets, caches, temp files
├── LICENSE                            # MIT License
├── requirements.txt                   # Minimal pinned-range dependencies for local & Cloud
├── README.md                          # Recruiter-ready documentation with screenshots & deploy guide
├── ChurnSense_Antigravity_Handoff.md  # Original specification document
└── ChurnSense_Complete_Handoff.md     # This complete end-to-end handoff document
```

---

## 5. System Architecture & Data Flow

```mermaid
flowchart LR
    Start["app.py startup"] --> Boot["src/bootstrap.py\n(@st.cache_resource + Lock)"]
    Boot -->|"CSV missing"| DL["Download IBM CSV\n(atomic temp + validate)"]
    DL --> CSV["data/Telco-Customer-Churn.csv"]
    Boot -->|"Models missing"| Train["src/train.py\nLogReg + Random Forest"]
    CSV --> Train
    Train --> Art["models/*.joblib +\nmodel_metadata.json"]
    CSV --> Loader["src/data_loader.py\nClean & Add EDA Helpers"]
    Loader --> EDA["src/eda.py\nKPIs, Insights & 9 Charts"]
    Art --> Eval["src/evaluate.py\nMetrics, ROC, CM, Drivers"]
    Art --> Pred["src/predict.py\nSingle & Batch Scoring"]
    EDA --> UI["pages/0_Home to 6_Insights\n(Stripe/Tremor Light UI)"]
    Eval --> UI
    Pred --> UI
```

---

## 6. Machine Learning Pipeline & Verified Results

### Preprocessing (Zero Data Leakage)
- **Split:** `5,634` train / `1,409` test (`80/20` stratified, `random_state=42`, preserving `26.54%` churn in both splits).
- **Scikit-learn `ColumnTransformer` + `Pipeline`** (fitted **only** on training data):
  - Numeric pipeline: `SimpleImputer(strategy="median")` + `StandardScaler()` (scaling enabled for Logistic Regression only; skipped for Random Forest).
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Model selection criterion:** Highest held-out **ROC-AUC** (tie-breaker: **F1-score**), never accuracy alone.

### Held-Out Test Set Metrics (`1,409` customers)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (linear baseline) | 0.8055 | 0.6572 | **0.5588** | **0.6040** | 0.8419 |
| **Random Forest** *(Selected, 200 trees, `max_depth=10`, `min_samples_leaf=5`)* | 0.8041 | **0.6690** | 0.5187 | 0.5843 | **0.8428** |

### Exact Confusion Matrix Counts (`1,035` retained / `374` churned)

| Model | TN (Retained ✓) | FP (False Alarms) | FN (Missed Churners) | TP (Caught ✓) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | 926 | 109 | 165 | **209** |
| **Random Forest** *(Selected)* | **939** | **96** | 180 | 194 |

### Precision–Recall Trade-off (Interview Talking Point)
- **Random Forest** has slightly higher **ROC-AUC (`0.8428` vs. `0.8419`)** and **Precision (`0.6690` vs. `0.6572`)**, raising **13 fewer false alarms** (`96` vs. `109`) — ideal when retention incentives are costly.
- **Logistic Regression** has higher **Recall (`0.5588` vs. `0.5187`)** and **F1 (`0.6040` vs. `0.5843`)**, catching **15 more actual churners** (`209` vs. `194`) — ideal when outreach is low-cost (e.g., email check-in).
- Users can switch between both models live on the **Predict Churn** page, and Logistic Regression additionally computes exact per-customer directional log-odds contributions (`transformed_value × coefficient`).

### Top Predictive Feature Drivers
- **Random Forest (Gini Importance):** `tenure` (`0.1543`), `TotalCharges` (`0.1146`), `Contract = Month-to-month` (`0.1067`), `MonthlyCharges` (`0.0711`), `OnlineSecurity = No` (`0.0629`), `InternetService = Fiber optic` (`0.0579`), `TechSupport = No` (`0.0488`), `PaymentMethod = Electronic check` (`0.0432`).
- **Logistic Regression (`|Coefficient|`):** `tenure` (`-1.2413`), `Contract = Two year` (`-0.7723`), `InternetService = DSL` (`-0.6524`), `InternetService = Fiber optic` (`+0.6400`), `MonthlyCharges` (`-0.5964`), `Contract = Month-to-month` (`+0.5793`), `TotalCharges` (`+0.5167`), `PaperlessBilling = No` (`-0.3433`).

### Single & Batch Prediction Configuration
- Default risk thresholds (user-configurable via sidebar sliders):
  - **Low Risk:** `< 35%`
  - **Medium Risk:** `35% – 64%`
  - **High Risk:** `>= 65%`
- Batch CSV upload limit: **`10 MB`**, validates all 19 required feature columns, reports missing-value imputation warnings, offers a downloadable sample template CSV, and exports scored results (`PredictedChurn`, `ChurnProbability`, `RiskLevel`).

---

## 7. Frontend Design System (Stripe / Tremor Light Executive)

After researching real-world B2B SaaS products (**Stripe, Tremor, Baremetrics, PostHog, Linear**), the initial dark-navy + glowing-teal theme was redesigned so the dashboard looks calm, credible, and human-crafted rather than like an AI-generated template:

- **Canvas & Surfaces:** Off-white `#F8F9FB` background, pure white `#FFFFFF` cards with hairline `1px` `#E5E7EB` borders.
- **Typography:** Dark ink `#111827`, muted secondary `#6B7280`, `font-variant-numeric: tabular-nums` on KPIs so figures align cleanly.
- **Headers:** Quiet typographic headers (uppercase eyebrow + title + 1-line subtitle) — no boxed glowing hero banners.
- **Color Restraint:** Primary action deep slate-blue `#1E3A8A`, neutral slate `#334155` / `#64748B`, muted brick-red `#B91C1C` strictly for churn risk, muted emerald `#047857` / amber `#B45309` strictly for semantic subtext/status pills.
- **Navigation:** Streamlit `st.navigation` with grouped sections (`Analytics` & `Machine Learning`), explicit URL paths (`/overview`, `/eda`, `/explorer`, `/model-performance`, `/predict`, `/insights`), Material icons, and **ChurnSense** wordmark at the top of the sidebar.
- **Screenshots:** All 5 PNGs in `assets/screenshots/` were captured from the live redesigned app via headless Chrome CDP (`1440×960`, `ready=True`) and visually inspected.

---

## 8. First-Start Bootstrap & Verification Summary

### First-Start Setup (`src/bootstrap.py`)
Designed specifically for fresh local clones and ephemeral **Streamlit Community Cloud** containers:
1. Checks if `data/Telco-Customer-Churn.csv` exists and is non-empty; if absent, downloads from IBM's official URL into a temp file, validates via `load_telco_data()`, and swaps atomically via `os.replace()` (failed downloads never leave corrupted files behind).
2. Checks if all 4 required artifacts in `models/` exist and are non-empty; if absent, calls `train_and_save_models()`.
3. Protected by a `threading.Lock()` and cached via `@st.cache_resource` in `app.py` so reruns **never** re-download or retrain.
4. Clear `st.error(...)` + `st.info(...)` fallback if network or training fails (exceptions are not cached, so refreshing retries cleanly).

### All Verified Checks Passed
- **Pytest (`.\.venv\Scripts\python.exe -m pytest -v`):** **`13 passed in 17.31s`**
  - `tests/test_bootstrap.py` (4 tests): skip when present, download+train when missing, failed download leaves no partial/temp file, wraps training error
  - `tests/test_preprocessing.py` (5 tests): blank `TotalCharges` coercion, missing column error, invalid target error, `customerID` excluded, missing values & unseen categories handled
  - `tests/test_predictions.py` (4 tests): risk threshold mapping, single prediction schema/bounds, batch CSV upload with blank `TotalCharges`, LogReg directional factors
- **Dependency check (`pip check`):** **`No broken requirements found.`**
- **Clean-start end-to-end simulation** (with local CSV & all 4 model artifacts temporarily removed):
  - First start downloaded IBM CSV (`7,043` rows) and trained both models in **`3.40s`**.
  - Second call skipped both (`dataset_downloaded=False`, `models_trained=False`, file mtimes unchanged).
  - Single & batch predictions both returned **`Yes`, `0.7363`, `High Risk`**.
  - All 7 pages loaded in headless Chrome with **`ready=True, exception=False`**.
- **Git hygiene audit:** Zero `.venv/`, `.csv`, `.joblib`, `model_metadata.json`, `.env`, secrets, `__pycache__/`, or `.tmp` files tracked in Git.

---

## 9. Complete Git Commit History (`main`)

All 14 commits below are already pushed to `origin/main` (`https://github.com/abhiksharma144-code/Customer-Churn-Prediction-System`):

| # | Hash | Commit Message |
|---:|---|---|
| 1 | `4ffac1b` | `chore: initialize project structure` |
| 2 | `0babf87` | `chore: add dependencies and requirements file` |
| 3 | `d240cbb` | `feat: add dataset documentation and inspection script` |
| 4 | `48c044c` | `feat: add data loading, cleaning, and EDA chart helpers` |
| 5 | `24c6cd1` | `feat: build preprocessing pipeline, train and evaluate models` |
| 6 | `b7dddbd` | `feat: build interactive ChurnSense dashboard and core pages` |
| 7 | `b71bf9b` | `feat: add single and batch churn prediction page` |
| 8 | `c649395` | `test: add unit tests and complete README documentation` |
| 9 | `c812bbb` | `feat: add interview-ready ML trade-off and feature importance table` |
| 10 | `52bdd93` | `docs: add real dashboard screenshots from running app` |
| 11 | `04f5859` | `docs: polish recruiter-ready README with ML explanation and deployment guide` |
| 12 | `4e83b23` | `feat: redesign UI with clean Stripe/Tremor light executive theme` |
| 13 | `611521a` | `feat: add reliable first-start dataset download and model training setup` |
| 14 | `81706f4` | `docs: update Streamlit Community Cloud deployment guide and test count` |

---

## 10. Exact Windows PowerShell Commands

> **Note:** Windows PowerShell blocks `.venv\Scripts\activate` (`Activate.ps1`) by default due to Execution Policy. Calling executables directly from `.\.venv\Scripts\` avoids the error completely.

```powershell
# Enter project directory
cd "c:\Users\ayush\OneDrive\Desktop\projects\Customer Churn Prediction System"

# Launch the ChurnSense dashboard (opens at http://localhost:8501)
.\.venv\Scripts\streamlit.exe run app.py

# Run all 13 automated unit tests
.\.venv\Scripts\python.exe -m pytest -v

# Manually inspect the raw dataset
.\.venv\Scripts\python.exe src\inspect_data.py

# Manually retrain and re-evaluate models
.\.venv\Scripts\python.exe -m src.train

# Check installed dependency consistency
.\.venv\Scripts\python.exe -m pip check

# Push any future local commits to GitHub
& "C:\Program Files\Git\cmd\git.exe" push origin main
```

---

## 11. Step-by-Step Streamlit Community Cloud Deployment

> **Status:** Fully prepared and tested locally (**not yet deployed**).

1. Open **https://share.streamlit.io** and sign in with your GitHub account.
2. Click **Create app** (or **New app**) → **Deploy a public app from GitHub**.
3. Set these exact values:
   - **Repository:** `abhiksharma144-code/Customer-Churn-Prediction-System`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.11`
4. Click **Deploy**.
5. Wait a few seconds on the very first load while `src/bootstrap.py` downloads the public IBM CSV and trains both models once.
6. Test every page (`Home`, `Overview`, `Exploratory Analysis`, `Customer Explorer`, `Model Performance`, `Predict Churn`, `Insights & Actions`), including single-customer and batch CSV predictions.
7. *(Optional)* Once live, copy the public `https://<your-app>.streamlit.app` URL into `README.md` as a live demo link.

---

## 12. Known Operational Notes & Optional Polish

1. **Git author identity:** Local repo commits used temporary placeholder `ChurnSense Developer` / `churnsense@local`. Set your real identity for future commits:
   ```powershell
   & "C:\Program Files\Git\cmd\git.exe" config --global user.name "Your Name"
   & "C:\Program Files\Git\cmd\git.exe" config --global user.email "you@example.com"
   ```
2. **PowerShell `git` PATH:** In terminals opened before Git was installed, call `& "C:\Program Files\Git\cmd\git.exe"`. New terminals recognize `git` automatically.
3. **`LICENSE` copyright:** Currently says `Copyright (c) 2026 ChurnSense`; update to your personal name if preferred.
4. **Placeholder clone URL in `README.md`:** Update `<your-repo-url>` to `https://github.com/abhiksharma144-code/Customer-Churn-Prediction-System.git`.
5. **Local live server:** Currently running at `http://localhost:8501` while this session is active. After closing or rebooting, relaunch with `.\.venv\Scripts\streamlit.exe run app.py`.

---

## 13. Limitations & Future Improvements

- **Historical sample data only:** `7,043` rows from IBM's public sample, lacking real-time signals (support tickets, outages, billing disputes, competitor pricing).
- **No causation claimed:** EDA associations and model feature importances show predictive correlations only.
- **No threshold optimization on test set:** Future work can tune probability thresholds using cross-validation on the training set (Precision–Recall curves).
- **Future upgrades:** Add SHAP per-customer explanations for Random Forest, benchmark a lightweight third model (e.g., Gradient Boosting), and add a GitHub Actions CI workflow to run `pytest` on every push.

---

## 14. Resume-Ready Project Summary

**Customer Churn Prediction System (ChurnSense) | Python, Pandas, Scikit-learn, Streamlit, Plotly**
- Built an end-to-end multipage churn analytics web application over **7,043** IBM Telco records featuring dynamic KPIs, filterable customer exploration, and **9** interactive Plotly visualizations inside a clean, light-executive dashboard.
- Engineered a leakage-free Scikit-learn `ColumnTransformer` pipeline and evaluated **Logistic Regression** (ROC-AUC `0.8419`, F1 `0.6040`, Recall `0.5588`) vs. **Random Forest** (ROC-AUC `0.8428`, Precision `0.6690`) on a stratified 80/20 test set.
- Implemented single-customer and batch CSV prediction workflows with schema validation, configurable risk thresholds, factor-level explanations, downloadable CSV outputs, and an automatic cloud-ready first-start bootstrap, verified by **13** passing Pytest unit tests.
