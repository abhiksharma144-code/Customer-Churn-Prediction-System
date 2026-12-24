# Customer Churn Prediction System --- Project Handoff

## 1. Project overview

**Project name:** Customer Churn Prediction System\
**Suggested product name:** ChurnSense\
**Project type:** End-to-end Data Science + Machine Learning web
application\
**Primary goal:** Predict whether a customer is likely to stop using a
company's service and explain the factors that influence the prediction.

Build this as a polished, beginner-friendly, portfolio-quality project
suitable for a BCA Data Science & AI student applying for entry-level
Data Analyst or Data Scientist roles.

The application must be a real, working project---not just a static
mockup. Prioritize correctness, clear explanations, reproducibility, and
a professional user interface.

## 2. Target user and use case

A business analyst or customer-retention team uploads customer data,
explores churn patterns, receives churn-risk predictions, and identifies
customers who may need attention.

The system is for **educational and portfolio demonstration only**. It
must not claim that predictions guarantee customer behavior or that the
model proves causation.

## 3. Recommended technology stack

Keep the stack lightweight and suitable for a beginner's Windows laptop
with limited RAM.

-   **Python 3.10 or 3.11**
-   **Streamlit** --- web application and dashboard
-   **Pandas** --- data loading and manipulation
-   **NumPy** --- numerical operations
-   **Plotly Express / Plotly Graph Objects** --- interactive charts
-   **Scikit-learn** --- preprocessing, model training, evaluation, and
    prediction
-   **Joblib** --- saving and loading the trained pipeline
-   **Matplotlib / Seaborn** --- optional EDA plots if useful
-   **Git and GitHub** --- version control and portfolio publishing

Avoid heavyweight frameworks and unnecessary dependencies. Do not
require a GPU.

## 4. Dataset

Use the public **IBM Telco Customer Churn** dataset as the default
dataset.

Suggested source: - IBM sample dataset repository:
https://github.com/IBM/ telco-customer-churn-on-icp4d - If that URL is
unavailable, find a reputable public mirror of the IBM Telco Customer
Churn CSV and document the exact source in the README.

Expected columns commonly include: - `customerID` - `gender` -
`SeniorCitizen` - `Partner` - `Dependents` - `tenure` - `PhoneService` -
`MultipleLines` - `InternetService` - `OnlineSecurity` -
`OnlineBackup` - `DeviceProtection` - `TechSupport` - `StreamingTV` -
`StreamingMovies` - `Contract` - `PaperlessBilling` - `PaymentMethod` -
`MonthlyCharges` - `TotalCharges` - `Churn`

Important: - Inspect the actual downloaded file before assuming its
schema. - Treat `Churn` as the target column. - Remove or exclude
`customerID` from model features because it is an identifier, not a
useful predictive feature. - Convert `TotalCharges` to numeric
carefully; blank strings may exist. - Handle missing values explicitly
and document the approach. - Do not fabricate rows or claim the dataset
is live company data. - Include a small clearly labeled demo/sample CSV
only if the public dataset cannot be downloaded automatically.

## 5. Core features and pages

Create a clean sidebar navigation with these pages:

### A. Overview

Show KPI cards: - Total customers - Customers who churned - Churn rate
(%) - Customers retained - Average monthly charges

Show a short, automatically generated summary such as: - "The dataset
contains X customers." - "The observed churn rate is Y%." - "The highest
churn segment in the current filters is Z."

All figures must be calculated from the loaded data and current filters.
Do not hardcode example metrics.

### B. Exploratory Data Analysis (EDA)

Provide interactive visualizations: - Churn vs. non-churn count - Churn
rate by contract type - Churn rate by tenure group - Churn rate by
internet service - Churn rate by payment method - Monthly charges
distribution - Tenure distribution - Monthly charges vs. churn -
Correlation heatmap for suitable numeric features

Use appropriate chart types and clear labels. Add filters where useful.
Explain in simple language what each chart shows. Avoid implying
correlation is causation.

### C. Customer Explorer

-   Show a searchable, filterable customer table.
-   Allow filtering by contract, tenure range, internet service, and
    churn status.
-   Do not expose unnecessary personal information; this dataset
    contains a customer identifier, but use it only as a reference.
-   Allow users to download the filtered table as CSV.

### D. Model Performance

Train and compare at least: 1. Logistic Regression (baseline) 2. Random
Forest Classifier

Optional third model only if it adds value and remains lightweight.

Use a reproducible train/test split with `random_state=42` and stratify
by target when possible. Fit all preprocessing only on training data by
using a Scikit-learn Pipeline / ColumnTransformer to prevent data
leakage.

Show: - Accuracy - Precision - Recall - F1-score - ROC-AUC (when
supported) - Confusion matrix - ROC curve - Classification report

Because churn datasets can be imbalanced, do not use accuracy alone to
select the best model. Explain precision and recall in simple terms.
Make the selected model and selection criterion explicit.

### E. Predict Churn

Provide a form for entering a single customer's attributes, then: -
Predict churn / no churn - Show predicted churn probability, if the
model supports `predict_proba` - Display a clear risk label (for
example, Low / Medium / High) with thresholds documented and
configurable - Show a plain-language explanation of important factors
where feasible

Also support batch prediction: - Upload a CSV with the required feature
columns - Validate columns and data types - Run predictions - Display
results with predicted class and probability - Download predictions as
CSV

Do not present model probability as certainty. Add a note that
predictions are estimates.

### F. Insights & Retention Ideas

Generate careful, data-supported observations from the dataset, for
example: - Contract groups with higher observed churn - Tenure groups
with higher observed churn - Payment methods associated with higher
observed churn

Offer general, non-deceptive retention ideas such as clearer plan
comparisons or proactive customer support. Label these as suggestions,
not proven interventions. Do not claim the model has established causal
reasons.

## 6. Machine Learning implementation requirements

Build a robust preprocessing and training workflow.

1.  Load and inspect the dataset.
2.  Validate the target column and required fields.
3.  Clean column names and data types without silently changing meaning.
4.  Handle missing values:
    -   Numeric columns: median imputation
    -   Categorical columns: most-frequent imputation
5.  Encode categorical features using OneHotEncoder with
    `handle_unknown="ignore"`.
6.  Scale numeric features for Logistic Regression using StandardScaler
    where appropriate.
7.  Use a ColumnTransformer and Pipeline so preprocessing is fitted only
    on training data.
8.  Split train/test data with stratification.
9.  Train Logistic Regression and Random Forest.
10. Evaluate both models on the held-out test set.
11. Save the complete fitted preprocessing + model pipeline using
    Joblib.
12. Load the saved pipeline for prediction.
13. Ensure the prediction form and batch upload use the exact same
    feature schema and preprocessing.

If using class weights or threshold tuning, explain why and evaluate the
effect on precision and recall. Do not tune on the test set.

## 7. UI / visual design direction

Create a modern, polished SaaS-style analytics dashboard.

Suggested visual direction: - Dark navy / charcoal background - Subtle
blue or teal accent color - High-contrast readable text - Consistent
spacing and typography - Clean sidebar navigation - KPI cards with
restrained styling - Interactive Plotly charts - Responsive layout that
works on laptop screens - Helpful empty states, loading states, and
error messages

The interface should look professional but remain easy to navigate.
Avoid excessive gradients, animations, decorative clutter, and tiny
text.

Suggested dashboard title: **ChurnSense --- Customer Retention
Intelligence**

Suggested tagline: "Understand churn. Identify risk. Make better
retention decisions."

Do not sacrifice readability or accessibility for visual effects. Ensure
chart labels, legends, and tooltips are clear.

## 8. Suggested project structure

Create a clean and maintainable structure similar to:

``` text
churnsense/
├── app.py
├── pages/
│   ├── 1_Overview.py
│   ├── 2_EDA.py
│   ├── 3_Customer_Explorer.py
│   ├── 4_Model_Performance.py
│   ├── 5_Predict_Churn.py
│   └── 6_Insights.py
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── assets/
├── tests/
│   ├── test_preprocessing.py
│   └── test_predictions.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

You may adjust the structure if needed, but keep data processing, model
training, prediction, and UI code separated.

## 9. Reliability, validation, and security

-   Handle missing files, invalid CSVs, missing columns, unexpected
    categories, and incorrect data types gracefully.
-   Never crash with an unexplained traceback for normal user errors.
-   Do not use `eval`, unsafe deserialization, or shell commands on
    uploaded data.
-   Limit upload size to a sensible value and validate file type.
-   Do not commit private data, secrets, credentials, or large generated
    files.
-   Do not commit the dataset if its license or source terms do not
    permit redistribution; document how to obtain it.
-   Include a `.gitignore` for virtual environments, caches, local data
    where appropriate, and model artifacts if they are large.
-   Add basic tests for preprocessing and prediction.
-   Keep random seeds fixed for reproducibility.
-   Use clear error messages and logging where useful.

## 10. Beginner-friendly learning requirements

The developer/agent should not merely generate code without explanation.

For each major stage: - Explain what the code does in simple English. -
Explain important Python and Data Science terms. - Provide exact Windows
terminal commands. - Tell the user which folder to open and which file
to run. - Explain how to verify that each stage worked. - Keep code
readable and add useful comments. - Avoid unnecessary abstractions and
overly complex patterns.

The user is a beginner. Prefer a working, understandable solution over
clever or overly advanced code.

## 11. Setup and run instructions

Create a `requirements.txt` with only the dependencies actually used.

Document Windows setup commands in the README, for example:

``` bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If Python 3.11 is not installed, explain how to use the installed
compatible Python version.

The app should start with one clear command:

``` bash
streamlit run app.py
```

## 12. README requirements

Write a professional GitHub README containing: - Project title and
overview - Problem statement - Business use case - Dataset source and
license notes - Features - Technology stack - Project structure -
Installation instructions - How to run locally - Data cleaning and
preprocessing steps - Model training approach - Evaluation metrics and
actual results - Screenshots section with placeholders until screenshots
exist - Limitations and responsible-use note - Future improvements

Never invent model scores, screenshots, deployment URLs, or results. Add
actual results only after running the project.

## 13. Deployment and portfolio delivery

After local testing: - Prepare the app for deployment on Streamlit
Community Cloud or another suitable free/low-cost hosting platform. -
Include clear deployment instructions. - Add screenshots of the real
working app to the README. - Create a clean GitHub repository. - Provide
a short resume-ready project description based on features that are
actually implemented.

Suggested resume description (update it to match the finished work):

**Customer Churn Prediction System \| Python, Pandas, Scikit-learn,
Streamlit, Plotly** - Developed an interactive application to explore
customer churn patterns and visualize key business metrics. - Built and
evaluated classification models to estimate customer churn risk using a
reproducible preprocessing pipeline. - Implemented single-customer and
batch prediction workflows with downloadable results and model
evaluation visualizations.

Do not claim a particular accuracy or business impact unless it has been
measured and verified.

## 14. Definition of done

The project is complete only when:

-   [ ] The app launches locally without errors.
-   [ ] The dataset loads and is validated.
-   [ ] Data cleaning and preprocessing work.
-   [ ] EDA charts show real dataset values.
-   [ ] KPI cards respond to filters.
-   [ ] At least two ML models are trained and compared.
-   [ ] Evaluation metrics and confusion matrix are displayed.
-   [ ] Single-customer prediction works.
-   [ ] Batch CSV prediction works.
-   [ ] Prediction results can be downloaded.
-   [ ] Invalid input produces helpful messages.
-   [ ] Basic tests pass.
-   [ ] README has accurate setup and project information.
-   [ ] Screenshots are captured from the working application.
-   [ ] No fabricated results or claims are present.

## 15. Build order --- follow this sequence

Do not try to build everything at once. Work in small milestones:

**Milestone 1:** Inspect the environment, create the project folder,
install dependencies, obtain and inspect the dataset.

**Milestone 2:** Implement data cleaning and exploratory analysis.
Verify all charts and metrics.

**Milestone 3:** Build the preprocessing pipeline, train Logistic
Regression and Random Forest, and evaluate them.

**Milestone 4:** Build the Streamlit interface and connect it to the
real analysis and model code.

**Milestone 5:** Add single and batch prediction, CSV downloads, input
validation, and error handling.

**Milestone 6:** Test the full app, write documentation, capture
screenshots, and prepare GitHub/deployment.

At the end of each milestone: 1. List the files created or changed. 2.
Explain what was implemented in beginner-friendly language. 3. Give
exact commands to run and test it on Windows. 4. Report any known issue
or remaining work. 5. Wait for the user to confirm before moving to the
next milestone if the user is working interactively.

## Final instruction

Build a complete, attractive, functional, and understandable Customer
Churn Prediction System named **ChurnSense**. The priority is a reliable
end-to-end Data Science project that the student can run, understand,
demonstrate, and confidently explain in an interview.

Start with **Milestone 1 only**. First inspect the available development
environment and explain the setup. Do not generate the entire
application in one untested code dump.
