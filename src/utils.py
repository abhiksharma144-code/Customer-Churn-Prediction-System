"""Shared constants, schema definitions, styling helpers, and risk utilities for ChurnSense."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
DEFAULT_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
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

# Visual design palette (Stripe / Tremor-inspired light executive analytics)
COLORS = {
    "bg_primary": "#F8F9FB",
    "bg_card": "#FFFFFF",
    "bg_sidebar": "#FFFFFF",
    "border": "#E5E7EB",
    "text_primary": "#111827",
    "text_muted": "#6B7280",
    "accent": "#1E3A8A",       # Restrained deep slate-blue
    "accent_blue": "#3B82F6",  # Muted steel blue (secondary series)
    "churn_yes": "#B91C1C",    # Muted brick red (alert / churn only)
    "churn_no": "#047857",     # Muted forest green (retained)
    "warning": "#B45309",      # Muted amber (medium risk)
    "neutral_bar": "#64748B",  # Slate neutral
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


def apply_plotly_theme(fig, title: str | None = None, height: int = 360):
    """Apply the clean light executive Plotly theme matching Stripe / Tremor styling."""
    layout_kwargs = dict(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(
            color=COLORS["text_primary"],
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            size=12,
        ),
        height=height,
        margin=dict(l=38, r=20, t=48 if title else 24, b=40),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text_muted"], size=11),
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="#111827",
            font=dict(color="#F9FAFB", size=12),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color=COLORS["text_primary"], weight=600),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["text_muted"], size=11),
        title_font=dict(color=COLORS["text_muted"], size=11),
    )
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        zerolinecolor=COLORS["border"],
        tickfont=dict(color=COLORS["text_muted"], size=11),
        title_font=dict(color=COLORS["text_muted"], size=11),
    )
    return fig
