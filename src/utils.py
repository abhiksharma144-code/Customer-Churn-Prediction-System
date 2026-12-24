"""Shared constants, schema definitions, styling helpers, and risk utilities for ChurnSense."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Saved model artifact paths
MODEL_PIPELINE_PATH = MODELS_DIR / "churnsense_best_pipeline.joblib"
LOGREG_PIPELINE_PATH = MODELS_DIR / "logistic_regression_pipeline.joblib"
RF_PIPELINE_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Column definitions matching the IBM Telco Customer Churn schema
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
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

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_RAW_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Reproducibility constant
RANDOM_STATE = 42

# Upload safety limits
MAX_UPLOAD_SIZE_MB = 10

# Default probability thresholds for risk labels (user-configurable in UI)
DEFAULT_LOW_RISK_MAX = 0.35
DEFAULT_MEDIUM_RISK_MAX = 0.65

# Visual design palette (dark navy / charcoal + restrained teal/blue accent)
COLORS = {
    "bg_primary": "#0B1220",
    "bg_card": "#111A2E",
    "bg_sidebar": "#0D1526",
    "border": "#22314E",
    "text_primary": "#E6EDF7",
    "text_muted": "#93A4BE",
    "accent": "#2DD4BF",       # Teal
    "accent_blue": "#38BDF8",  # Sky blue
    "churn_yes": "#F87171",    # Soft coral-red for churn risk
    "churn_no": "#34D399",     # Soft emerald for retained
    "warning": "#FBBF24",      # Amber for medium risk
}

# Allowed categories for the single-customer form and schema validation
FEATURE_CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]


def classify_risk(
    probability: float,
    low_max: float = DEFAULT_LOW_RISK_MAX,
    medium_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> str:
    """Convert a churn probability (0.0 to 1.0) into a plain-language risk tier."""
    if probability < low_max:
        return "Low Risk"
    if probability < medium_max:
        return "Medium Risk"
    return "High Risk"


def risk_color(risk_label: str) -> str:
    """Return a consistent hex color for a risk label."""
    mapping = {
        "Low Risk": COLORS["churn_no"],
        "Medium Risk": COLORS["warning"],
        "High Risk": COLORS["churn_yes"],
    }
    return mapping.get(risk_label, COLORS["text_muted"])


def apply_plotly_theme(fig, title: str | None = None, height: int = 380):
    """Apply the ChurnSense dark-navy visual style to any Plotly figure."""
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,26,46,0.65)",
        font=dict(color=COLORS["text_primary"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=40, r=24, t=52 if title else 28, b=44),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text_muted"]),
        ),
        hoverlabel=dict(
            bgcolor="#16213A",
            bordercolor=COLORS["border"],
            font=dict(color=COLORS["text_primary"]),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=15, color=COLORS["text_primary"]),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="rgba(147,164,190,0.12)", zerolinecolor="rgba(147,164,190,0.2)")
    fig.update_yaxes(gridcolor="rgba(147,164,190,0.12)", zerolinecolor="rgba(147,164,190,0.2)")
    return fig
