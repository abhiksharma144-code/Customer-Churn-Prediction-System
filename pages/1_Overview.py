"""Page 1: Overview — dynamic KPIs and auto-generated executive summary."""

import streamlit as st

from src.eda import (
    chart_churn_count,
    chart_churn_rate_bar,
    compute_kpis,
    generate_overview_summary,
)
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    render_sidebar_filters,
    safe_load_data,
    setup_page,
)
from src.utils import TENURE_LABELS

setup_page("Overview", icon="📈")
render_hero(
    "Overview",
    "Key churn metrics and high-level patterns calculated live from your current filters.",
)

df = safe_load_data()
if df is None:
    st.stop()

filtered = render_sidebar_filters(df)

if filtered.empty:
    st.warning("No customers match your current filter selection. Adjust the sidebar filters to view metrics.")
    st.stop()

kpis = compute_kpis(filtered)

# Five KPI cards required by specification
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", "Filtered view")
with c2:
    render_kpi_card("Customers Churned", f"{kpis['churned']:,}", "Churn = Yes", "#F87171")
with c3:
    render_kpi_card("Churn Rate", f"{kpis['churn_rate']:.1f}%", "Observed share", "#FBBF24")
with c4:
    render_kpi_card("Customers Retained", f"{kpis['retained']:,}", "Churn = No", "#34D399")
with c5:
    render_kpi_card("Avg Monthly Charges", f"${kpis['avg_monthly_charges']:.2f}", "Per month", "#38BDF8")

st.markdown("### Automatic Summary")
summary_lines = generate_overview_summary(filtered)
st.markdown(
    '<div class="cs-card">'
    + "".join(
        f'<div class="cs-summary-row">{line.replace("**", "").replace(chr(92) + "$", "$")}</div>'
        for line in summary_lines
    )
    + "</div>",
    unsafe_allow_html=True,
)

# High-level visual snapshot
left, right = st.columns(2)
with left:
    st.plotly_chart(chart_churn_count(filtered), use_container_width=True)
with right:
    st.plotly_chart(
        chart_churn_rate_bar(filtered, "Contract", "Churn Rate by Contract Type", "Contract Type"),
        use_container_width=True,
    )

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

render_footer_disclaimer()
