"""Home page — executive summary and workspace navigation for ChurnSense."""

import streamlit as st

from src.eda import compute_kpis
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    safe_load_data,
    safe_load_metadata_and_models,
)

render_hero(
    "Customer Retention Intelligence",
    "Explore churn patterns, evaluate classification models, and score customer risk from a single workspace.",
    eyebrow="ChurnSense Workspace",
)

df = safe_load_data()
meta, models_ready = safe_load_metadata_and_models()

# Subtle status pills
badges_html = '<div style="margin-bottom: 1.25rem;">'
if df is not None:
    badges_html += f'<span class="cs-badge cs-badge-green">Dataset loaded · {len(df):,} customers</span>'
else:
    badges_html += '<span class="cs-badge cs-badge-red">Dataset missing</span>'

if models_ready:
    sel_name = meta.get("selected_model", "Unknown")
    sel_auc = meta["models"][sel_name]["metrics"].get("roc_auc", 0.0)
    badges_html += f'<span class="cs-badge cs-badge-blue">Selected model · {sel_name} (ROC-AUC {sel_auc:.3f})</span>'
else:
    badges_html += '<span class="cs-badge cs-badge-amber">Models not trained</span>'

badges_html += '<span class="cs-badge">IBM Telco sample</span></div>'
st.markdown(badges_html, unsafe_allow_html=True)

if df is not None:
    kpis = compute_kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total customers", f"{kpis['total_customers']:,}", "Active & churned records")
    with c2:
        render_kpi_card("Observed churn rate", f"{kpis['churn_rate']:.1f}%", f"{kpis['churned']:,} churned", tone="alert")
    with c3:
        render_kpi_card("Customers retained", f"{kpis['retained']:,}", f"{100 - kpis['churn_rate']:.1f}% of base", tone="good")
    with c4:
        render_kpi_card("Avg. monthly charges", f"${kpis['avg_monthly_charges']:.2f}", "Per subscription")

st.markdown("### Workspace Modules")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        """
        <div class="cs-card">
            <h3>Overview &amp; EDA</h3>
            <p>Monitor live KPIs with sidebar filters and inspect 9 interactive charts across contracts, tenure, internet services, payment methods, charges, and correlations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """
        <div class="cs-card">
            <h3>Explorer &amp; Model Performance</h3>
            <p>Search and export customer records, then compare Logistic Regression and Random Forest using ROC-AUC, Precision, Recall, Confusion Matrices, and Feature Importance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        """
        <div class="cs-card">
            <h3>Predict Churn &amp; Insights</h3>
            <p>Score individual customers or upload CSVs for batch predictions with adjustable risk thresholds, downloadable outputs, and careful retention suggestions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if models_ready:
    st.markdown("### Model Snapshot")
    lr = meta["models"]["Logistic Regression"]["metrics"]
    rf = meta["models"]["Random Forest"]["metrics"]
    st.markdown(
        f"""
        <div class="cs-card">
            <div class="cs-summary-row"><strong>Train / Test split:</strong> {meta['train_rows']:,} train · {meta['test_rows']:,} test (80/20 stratified, seed {meta['random_state']})</div>
            <div class="cs-summary-row"><strong>Logistic Regression:</strong> ROC-AUC {lr['roc_auc']:.4f} · F1 {lr['f1']:.4f} · Recall {lr['recall']:.4f} · Precision {lr['precision']:.4f}</div>
            <div class="cs-summary-row"><strong>Random Forest (Selected):</strong> ROC-AUC {rf['roc_auc']:.4f} · F1 {rf['f1']:.4f} · Recall {rf['recall']:.4f} · Precision {rf['precision']:.4f}</div>
            <div class="cs-summary-row"><strong>Selection criterion:</strong> {meta['selection_criterion']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_footer_disclaimer()
