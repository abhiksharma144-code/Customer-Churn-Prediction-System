"""Page 2: Exploratory Data Analysis (EDA) — 9 interactive Plotly charts."""

import streamlit as st

from src.eda import (
    chart_churn_count,
    chart_churn_rate_bar,
    chart_correlation_heatmap,
    chart_distribution,
    chart_monthly_charges_box,
)
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_note,
    render_sidebar_filters,
    safe_load_data,
    setup_page,
)
from src.utils import TENURE_LABELS

setup_page("Exploratory Data Analysis", icon="🔍")
render_hero(
    "Exploratory Data Analysis (EDA)",
    "Explore how customer attributes, contracts, tenure, and charges relate to observed churn.",
)

df = safe_load_data()
if df is None:
    st.stop()

filtered = render_sidebar_filters(df)
if filtered.empty:
    st.warning("No customers match the current filters. Widen the sidebar filters to see charts.")
    st.stop()

render_note(
    "<strong>Reminder:</strong> These charts show <em>observed associations</em> in the historical IBM Telco dataset. "
    "Correlation does <strong>not</strong> prove causation."
)

# Section 1: Overall Balance & Key Segments
st.markdown("### 1. Target Balance & Contract Patterns")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(chart_churn_count(filtered), use_container_width=True)
    st.caption(
        "Shows how many customers stayed vs. churned. Because fewer customers churned (~26.5% overall), "
        "the dataset is imbalanced—accuracy alone can be misleading when evaluating models."
    )
with c2:
    st.plotly_chart(
        chart_churn_rate_bar(filtered, "Contract", "Churn Rate by Contract Type", "Contract Type"),
        use_container_width=True,
    )
    st.caption("Compares the percentage of customers who churned within each contract length.")

# Section 2: Tenure, Internet & Payment
st.markdown("### 2. Tenure, Service Type & Payment Method")
c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(
        chart_churn_rate_bar(
            filtered,
            "TenureGroup",
            "Churn Rate by Tenure Group",
            "Tenure Group",
            category_order=TENURE_LABELS,
        ),
        use_container_width=True,
    )
    st.caption("Groups customers by how long they have been subscribed (in months).")
with c4:
    st.plotly_chart(
        chart_churn_rate_bar(filtered, "InternetService", "Churn Rate by Internet Service", "Internet Service"),
        use_container_width=True,
    )
    st.caption("Compares observed churn rates across DSL, Fiber optic, and no internet service.")

st.plotly_chart(
    chart_churn_rate_bar(
        filtered,
        "PaymentMethod",
        "Churn Rate by Payment Method",
        "Payment Method",
        horizontal=True,
    ),
    use_container_width=True,
)
st.caption("Displays observed churn rate for each billing payment method. Hover over a bar for exact counts.")

# Section 3: Numeric Distributions
st.markdown("### 3. Distributions & Monthly Charges Comparison")
c5, c6 = st.columns(2)
with c5:
    st.plotly_chart(
        chart_distribution(filtered, "MonthlyCharges", "Monthly Charges Distribution", "Monthly Charges ($)"),
        use_container_width=True,
    )
    st.caption("Overlapping histogram showing the spread of monthly bills for retained vs. churned customers.")
with c6:
    st.plotly_chart(
        chart_distribution(filtered, "tenure", "Tenure Distribution", "Tenure (months)", nbins=24),
        use_container_width=True,
    )
    st.caption("Shows how customer counts are distributed across months subscribed, split by churn status.")

c7, c8 = st.columns(2)
with c7:
    st.plotly_chart(chart_monthly_charges_box(filtered), use_container_width=True)
    st.caption("Box plot comparing median and interquartile range (middle 50%) of monthly charges by churn status.")
with c8:
    st.plotly_chart(chart_correlation_heatmap(filtered), use_container_width=True)
    st.caption(
        "Pearson correlation (-1 to +1) among numeric columns and churn (1 = Yes, 0 = No). "
        "Values near 0 indicate weak linear association."
    )

render_footer_disclaimer()
