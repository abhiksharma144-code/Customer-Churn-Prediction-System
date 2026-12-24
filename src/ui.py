"""Shared Streamlit UI helpers: styling, cached loaders, sidebar, and KPI cards."""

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


def setup_page(title: str, icon: str = "📊") -> None:
    """Apply consistent page config, CSS theme, and sidebar header."""
    st.set_page_config(
        page_title=f"{title} | ChurnSense",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.25rem 0 0.75rem 0;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #E6EDF7;">
                    Churn<span style="color:#2DD4BF;">Sense</span>
                </div>
                <div style="font-size: 0.78rem; color: #93A4BE;">
                    Customer Retention Intelligence
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent header block across all pages."""
    st.markdown(
        f"""
        <div class="cs-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", value_color: str = "#E6EDF7") -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="cs-kpi">
            <div class="cs-kpi-label">{label}</div>
            <div class="cs-kpi-value" style="color: {value_color};">{value}</div>
            <div class="cs-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_note(text: str) -> None:
    """Render a subtle educational note box."""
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
    st.sidebar.markdown("### Filters")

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
        "Educational & portfolio demonstration only (IBM Telco Customer Churn sample dataset). "
        "Predictions are probabilistic estimates, not guarantees, and observed patterns do not prove causation."
    )
