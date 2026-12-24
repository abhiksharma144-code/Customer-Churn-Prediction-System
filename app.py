"""ChurnSense — Customer Retention Intelligence (Streamlit entry point)."""

import streamlit as st

from src.eda import compute_kpis
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    safe_load_data,
    safe_load_metadata_and_models,
    setup_page,
)

setup_page("Home", icon="🎯")

render_hero(
    "ChurnSense — Customer Retention Intelligence",
    "Understand churn. Identify risk. Make better retention decisions.",
)

df = safe_load_data()
meta, models_ready = safe_load_metadata_and_models()

# Status badges
badges_html = '<div style="margin-bottom: 1.2rem;">'
if df is not None:
    badges_html += f'<span class="cs-badge cs-badge-teal">Dataset Ready • {len(df):,} customers</span>'
else:
    badges_html += '<span class="cs-badge cs-badge-red">Dataset Missing</span>'

if models_ready:
    sel_name = meta.get("selected_model", "Unknown")
    sel_auc = meta["models"][sel_name]["metrics"].get("roc_auc", 0.0)
    badges_html += f'<span class="cs-badge cs-badge-blue">Selected Model • {sel_name} (ROC-AUC {sel_auc:.3f})</span>'
else:
    badges_html += '<span class="cs-badge cs-badge-amber">Models Not Trained Yet</span>'

badges_html += '<span class="cs-badge cs-badge-green">Educational Demo</span></div>'
st.markdown(badges_html, unsafe_allow_html=True)

if df is not None:
    kpis = compute_kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", "IBM Telco sample")
    with c2:
        render_kpi_card("Observed Churn Rate", f"{kpis['churn_rate']:.1f}%", f"{kpis['churned']:,} churned", "#F87171")
    with c3:
        render_kpi_card("Customers Retained", f"{kpis['retained']:,}", f"{100 - kpis['churn_rate']:.1f}% retained", "#34D399")
    with c4:
        render_kpi_card("Avg Monthly Charges", f"${kpis['avg_monthly_charges']:.2f}", "Per customer", "#38BDF8")

st.markdown("### Explore the Application")
st.write("Use the sidebar on the left to move through the full Data Science workflow:")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        """
        <div class="cs-card">
            <h3>1. Overview &amp; 2. EDA</h3>
            <p>Track dynamic KPIs with interactive filters and explore 9 charts covering contracts, tenure, internet services, payment methods, charges, and correlations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """
        <div class="cs-card">
            <h3>3. Explorer &amp; 4. Model Performance</h3>
            <p>Search and export filtered customer records, then compare Logistic Regression and Random Forest using ROC-AUC, Precision, Recall, F1, Confusion Matrix, and ROC curves.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        """
        <div class="cs-card">
            <h3>5. Predict Churn &amp; 6. Insights</h3>
            <p>Score a single customer or upload a CSV for batch predictions with configurable risk thresholds, downloadable results, and careful retention suggestions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_footer_disclaimer()
