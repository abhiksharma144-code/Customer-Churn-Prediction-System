"""Page 6: Insights & Retention Ideas — data-supported observations and suggestions."""

import streamlit as st

from src.eda import generate_insights
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_note,
    render_sidebar_filters,
    safe_load_data,
    setup_page,
)

setup_page("Insights & Retention Ideas", icon="💡")
render_hero(
    "Insights & Retention Ideas",
    "Careful, data-supported observations paired with general customer-retention ideas.",
)

df = safe_load_data()
if df is None:
    st.stop()

filtered = render_sidebar_filters(df)
if filtered.empty:
    st.warning("No customers match the current filters. Adjust the sidebar filters to generate insights.")
    st.stop()

render_note(
    "<strong>Important context:</strong> These observations summarize <em>historical churn patterns</em> "
    "in the IBM Telco sample dataset. They do <strong>not</strong> prove causation, and the retention ideas "
    "below are general suggestions—not guaranteed or experimentally proven interventions."
)

insights = generate_insights(filtered)
cols = st.columns(2)
for idx, item in enumerate(insights):
    with cols[idx % 2]:
        st.markdown(
            f"""
            <div class="cs-card">
                <span class="cs-badge cs-badge-blue">{item['category']}</span>
                <h3 style="margin-top: 0.55rem;">{item['headline']}</h3>
                <p>{item['detail']}</p>
                <div class="cs-suggestion">{item['suggestion']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("### Responsible Next Steps for a Retention Team")
st.markdown(
    """
    <div class="cs-card">
        <p><strong>1. Validate before acting:</strong> Run small, fair A/B tests before rolling out any retention offer broadly.</p>
        <p><strong>2. Pair model scores with human context:</strong> Use churn probabilities to prioritize friendly outreach—never treat a score as a certainty.</p>
        <p><strong>3. Collect better data over time:</strong> Service outage logs, support ticket sentiment, and billing history can meaningfully improve future models.</p>
        <p><strong>4. Monitor fairness &amp; drift:</strong> Regularly review whether prediction quality changes as customer behavior evolves.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer_disclaimer()
