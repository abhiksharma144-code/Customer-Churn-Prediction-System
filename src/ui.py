"""Shared Streamlit UI helpers: Stripe/Tremor light styling, loaders, sidebar, KPI cards."""

import json
import joblib
import pandas as pd
import streamlit as st

from src.data_loader import load_telco_data
from src.utils import (
    ASSETS_DIR,
    DEFAULT_DATA_PATH,
    LOGREG_PIPELINE_PATH,
    METADATA_PATH,
    MODEL_PIPELINE_PATH,
    RF_PIPELINE_PATH,
)


def inject_theme() -> None:
    """Load the shared light executive stylesheet."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def setup_page(title: str, icon: str = "") -> None:
    """Apply CSS and sidebar header cleanly (safe under st.navigation)."""
    # Only call set_page_config if not already called by app.py router
    if not st.session_state.get("_cs_page_config_done", False):
        try:
            st.set_page_config(
                page_title=f"{title} | ChurnSense",
                page_icon=":material/analytics:",
                layout="wide",
                initial_sidebar_state="expanded",
            )
        except st.errors.StreamlitAPIException:
            pass
    inject_theme()


def render_sidebar_brand() -> None:
    """Render the clean ChurnSense wordmark at the top of the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="cs-brand">
                <div class="cs-brand-name">ChurnSense</div>
                <div class="cs-brand-sub">Customer Retention Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero(title: str, subtitle: str, eyebrow: str = "ChurnSense") -> None:
    """Render a quiet, typographic Stripe/Tremor-style page header."""
    st.markdown(
        f"""
        <div class="cs-header">
            <div class="cs-eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    value_color: str = "#111827",
    tone: str = "neutral",
) -> None:
    """Render a clean hairline KPI card with tabular numerals.

    Colors are restrained to dark ink on values, with semantic tint strictly
    applied to subtext when helpful (alert / good / warn).
    """
    # Map legacy bright dark-mode hex colors gracefully to restrained light tones
    tone_class = ""
    if tone == "alert" or value_color in ("#F87171", "#B91C1C"):
        tone_class = "cs-kpi-sub-alert"
    elif tone == "good" or value_color in ("#34D399", "#047857"):
        tone_class = "cs-kpi-sub-good"
    elif tone == "warn" or value_color in ("#FBBF24", "#B45309"):
        tone_class = "cs-kpi-sub-warn"

    st.markdown(
        f"""
        <div class="cs-kpi">
            <div class="cs-kpi-label">{label}</div>
            <div class="cs-kpi-value">{value}</div>
            <div class="cs-kpi-sub {tone_class}">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_note(text: str) -> None:
    """Render a calm editorial callout box."""
    st.markdown(f'<div class="cs-note">{text}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_cached_data() -> pd.DataFrame:
    """Load and cache the cleaned IBM Telco Customer Churn dataset."""
    return load_telco_data(DEFAULT_DATA_PATH, add_helpers=True)


@st.cache_resource(show_spinner=False)
def get_cached_metadata() -> dict:
    """Load and cache trained model metadata JSON."""
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_cached_pipeline(model_choice: str = "Best"):
    """Load and cache a saved Scikit-learn pipeline by choice."""
    path_map = {
        "Best": MODEL_PIPELINE_PATH,
        "Random Forest": RF_PIPELINE_PATH,
        "Logistic Regression": LOGREG_PIPELINE_PATH,
    }
    target_path = path_map.get(model_choice, MODEL_PIPELINE_PATH)
    if not target_path.exists():
        return None
    return joblib.load(target_path)


def safe_load_data() -> pd.DataFrame | None:
    """Load data with a friendly Streamlit error instead of a raw traceback."""
    try:
        return get_cached_data()
    except FileNotFoundError as exc:
        st.error(f"Dataset missing: {exc}")
        st.info("See `data/README.md` for the Windows command to download `Telco-Customer-Churn.csv`.")
        return None
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return None


def safe_load_metadata_and_models() -> tuple[dict, bool]:
    """Check whether trained models exist and return (metadata, ready_flag)."""
    meta = get_cached_metadata()
    if not meta or not MODEL_PIPELINE_PATH.exists():
        st.warning(
            "Trained models were not found yet. Run `python -m src.train` in your terminal "
            "from the project root folder, then refresh this page."
        )
        return {}, False
    return meta, True


def render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Display interactive sidebar filters and return the filtered DataFrame."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Filters**")

    contracts = sorted(df["Contract"].dropna().unique().tolist())
    sel_contracts = st.sidebar.multiselect("Contract Type", contracts, default=contracts)

    services = sorted(df["InternetService"].dropna().unique().tolist())
    sel_services = st.sidebar.multiselect("Internet Service", services, default=services)

    tenure_min = int(df["tenure"].min())
    tenure_max = int(df["tenure"].max())
    sel_tenure = st.sidebar.slider("Tenure Range (months)", tenure_min, tenure_max, (tenure_min, tenure_max))

    churn_opts = ["All", "Yes", "No"]
    sel_churn = st.sidebar.selectbox("Churn Status", churn_opts, index=0)

    filtered = df[
        df["Contract"].isin(sel_contracts)
        & df["InternetService"].isin(sel_services)
        & df["tenure"].between(sel_tenure[0], sel_tenure[1])
    ]
    if sel_churn != "All":
        filtered = filtered[filtered["Churn"] == sel_churn]

    st.sidebar.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** customers.")
    return filtered


def render_footer_disclaimer() -> None:
    """Show responsible-use disclaimer at the bottom of dashboard pages."""
    st.divider()
    st.caption(
        "Educational & portfolio demonstration using the public IBM Telco Customer Churn dataset. "
        "Predictions are probabilistic estimates, not guarantees, and observed associations do not prove causation."
    )
