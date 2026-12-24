"""ChurnSense — Customer Retention Analytics (Streamlit navigation entry point)."""

import streamlit as st

from src.ui import inject_theme, render_sidebar_brand

st.set_page_config(
    page_title="ChurnSense — Customer Retention Analytics",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_cs_page_config_done"] = True

inject_theme()
render_sidebar_brand()

pages = {
    "Analytics": [
        st.Page("pages/0_Home.py", title="Home", icon=":material/home:", default=True),
        st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", url_path="overview"),
        st.Page("pages/2_EDA.py", title="Exploratory Analysis", icon=":material/bar_chart:", url_path="eda"),
        st.Page("pages/3_Customer_Explorer.py", title="Customer Explorer", icon=":material/table_chart:", url_path="explorer"),
    ],
    "Machine Learning": [
        st.Page("pages/4_Model_Performance.py", title="Model Performance", icon=":material/assessment:", url_path="model-performance"),
        st.Page("pages/5_Predict_Churn.py", title="Predict Churn", icon=":material/online_prediction:", url_path="predict"),
        st.Page("pages/6_Insights.py", title="Insights & Actions", icon=":material/lightbulb:", url_path="insights"),
    ],
}

nav = st.navigation(pages)
nav.run()
