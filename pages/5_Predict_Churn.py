"""Page 5: Predict Churn — single-customer scoring and batch CSV predictions."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import DatasetValidationError, load_and_validate_upload
from src.predict import predict_batch, predict_single
from src.ui import (
    get_cached_pipeline,
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    render_note,
    safe_load_metadata_and_models,
    setup_page,
)
from src.utils import (
    COLORS,
    DEFAULT_LOW_RISK_MAX,
    DEFAULT_MEDIUM_RISK_MAX,
    FEATURE_CATEGORIES,
    FEATURE_COLUMNS,
    MAX_UPLOAD_SIZE_MB,
    apply_plotly_theme,
    risk_color,
)

setup_page("Predict Churn", icon="🔮")
render_hero(
    "Predict Churn",
    "Estimate churn probability for a single customer or upload a CSV file for batch scoring.",
)

meta, ready = safe_load_metadata_and_models()
if not ready:
    st.stop()

# Sidebar controls for model & risk thresholds
with st.sidebar:
    st.markdown("### Prediction Settings")
    selected_default = meta.get("selected_model", "Random Forest")
    model_options = ["Best (Selected)", "Logistic Regression", "Random Forest"]
    model_choice = st.selectbox(
        "Model to use",
        model_options,
        index=0,
        help="Logistic Regression also shows exact per-customer directional log-odds factors.",
    )
    key_map = {
        "Best (Selected)": "Best",
        "Logistic Regression": "Logistic Regression",
        "Random Forest": "Random Forest",
    }
    active_model_name = selected_default if model_choice == "Best (Selected)" else model_choice

    st.markdown("**Risk Thresholds**")
    low_max = st.slider(
        "Low Risk below",
        min_value=0.10,
        max_value=0.50,
        value=DEFAULT_LOW_RISK_MAX,
        step=0.05,
    )
    medium_max = st.slider(
        "High Risk at or above",
        min_value=round(low_max + 0.10, 2),
        max_value=0.95,
        value=max(DEFAULT_MEDIUM_RISK_MAX, round(low_max + 0.15, 2)),
        step=0.05,
    )
    st.caption(
        f"Low: < {low_max:.0%} · Medium: {low_max:.0%}–{medium_max - 0.01:.0%} · High: ≥ {medium_max:.0%}"
    )

pipeline = get_cached_pipeline(key_map[model_choice])
if pipeline is None:
    st.error("Could not load the selected model file. Run `python -m src.train` to regenerate models.")
    st.stop()

render_note(
    f"<strong>Active model:</strong> {active_model_name} · "
    "Predictions are <strong>probabilistic estimates</strong> based on historical patterns—never a guarantee "
    "that a specific customer will stay or leave."
)

tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Prediction"])

# ------------------------------------------------------------------
# TAB 1: Single Customer Form
# ------------------------------------------------------------------
with tab_single:
    with st.form("single_customer_form"):
        st.markdown("#### Customer Profile")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            gender = st.selectbox("Gender", FEATURE_CATEGORIES["gender"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
            partner = st.selectbox("Partner", FEATURE_CATEGORIES["Partner"])
            dependents = st.selectbox("Dependents", FEATURE_CATEGORIES["Dependents"])
        with c2:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=6, step=1)
            monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=79.85, step=1.0)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=480.00, step=10.0)
            contract = st.selectbox("Contract", FEATURE_CATEGORIES["Contract"])
        with c3:
            phone = st.selectbox("Phone Service", FEATURE_CATEGORIES["PhoneService"])
            multiple = st.selectbox("Multiple Lines", FEATURE_CATEGORIES["MultipleLines"])
            internet = st.selectbox("Internet Service", FEATURE_CATEGORIES["InternetService"], index=1)
            paperless = st.selectbox("Paperless Billing", FEATURE_CATEGORIES["PaperlessBilling"])
        with c4:
            online_sec = st.selectbox("Online Security", FEATURE_CATEGORIES["OnlineSecurity"])
            online_bkp = st.selectbox("Online Backup", FEATURE_CATEGORIES["OnlineBackup"])
            device_prot = st.selectbox("Device Protection", FEATURE_CATEGORIES["DeviceProtection"])
            tech_sup = st.selectbox("Tech Support", FEATURE_CATEGORIES["TechSupport"])

        c5, c6, c7 = st.columns(3)
        with c5:
            stream_tv = st.selectbox("Streaming TV", FEATURE_CATEGORIES["StreamingTV"])
        with c6:
            stream_mov = st.selectbox("Streaming Movies", FEATURE_CATEGORIES["StreamingMovies"])
        with c7:
            payment = st.selectbox("Payment Method", FEATURE_CATEGORIES["PaymentMethod"])

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bkp,
            "DeviceProtection": device_prot,
            "TechSupport": tech_sup,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mov,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        try:
            result = predict_single(pipeline, customer, low_max=low_max, medium_max=medium_max)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        prob = result["churn_probability"]
        r_color = risk_color(result["risk_level"])

        st.markdown("### Prediction Result")
        r1, r2, r3 = st.columns(3)
        with r1:
            render_kpi_card("Predicted Outcome", result["prediction_label"], f"Class: {result['prediction']}", r_color)
        with r2:
            render_kpi_card("Estimated Churn Probability", f"{prob * 100:.1f}%", f"Model: {active_model_name}", r_color)
        with r3:
            render_kpi_card("Risk Tier", result["risk_level"], f"Cutoffs: {low_max:.0%} / {medium_max:.0%}", r_color)

        # Clean horizontal probability gauge bar
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"color": "#111827", "size": 34}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": COLORS["text_muted"]},
                    "bar": {"color": r_color},
                    "bgcolor": "#F1F5F9",
                    "borderwidth": 1,
                    "bordercolor": "#E5E7EB",
                    "steps": [
                        {"range": [0, low_max * 100], "color": "rgba(4,120,87,0.12)"},
                        {"range": [low_max * 100, medium_max * 100], "color": "rgba(180,83,9,0.12)"},
                        {"range": [medium_max * 100, 100], "color": "rgba(185,28,28,0.14)"},
                    ],
                },
            )
        )
        st.plotly_chart(apply_plotly_theme(fig, title="Estimated Churn Probability", height=260), use_container_width=True)

        # Plain-language factor breakdown
        if result["top_factors"]:
            st.markdown("#### Key Factors Influencing This Estimate")
            if active_model_name == "Logistic Regression":
                st.caption(
                    "Calculated from this customer's exact feature values multiplied by the Logistic Regression "
                    "coefficients (positive pushes toward churn; negative pushes toward staying)."
                )
            else:
                st.caption(
                    "Showing the top global features used by the Random Forest model. "
                    "Switch to Logistic Regression in the sidebar to see exact directional contributions for this customer."
                )
            factors_df = pd.DataFrame(result["top_factors"])
            factors_df.columns = ["Factor", "Score", "Effect"]
            st.dataframe(factors_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# TAB 2: Batch CSV Prediction
# ------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Upload a CSV File for Batch Scoring")
    st.write(
        f"Upload a `.csv` file (max **{MAX_UPLOAD_SIZE_MB} MB**) containing the 19 required customer feature columns. "
        "`customerID` is optional (kept for reference). `Churn` is not required."
    )

    # Offer a downloadable CSV template so beginners can test easily
    sample_template = pd.DataFrame(
        [
            {
                "customerID": "DEMO-0001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.5,
                "TotalCharges": 256.5,
            },
            {
                "customerID": "DEMO-0002",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 60,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 68.0,
                "TotalCharges": 4080.0,
            },
        ]
    )
    st.download_button(
        label="📄 Download Sample Input CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="churnsense_batch_template.csv",
        mime="text/csv",
    )

    with st.expander("View required column names (19 features)"):
        st.code(", ".join(FEATURE_COLUMNS), language="text")

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help=f"Maximum allowed file size: {MAX_UPLOAD_SIZE_MB} MB.",
    )

    if uploaded is not None:
        size_mb = uploaded.size / (1024 * 1024)
        if size_mb > MAX_UPLOAD_SIZE_MB:
            st.error(f"File is too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB.")
            st.stop()

        try:
            cleaned_df, warn_msgs = load_and_validate_upload(uploaded)
        except DatasetValidationError as exc:
            st.error(f"Validation error: {exc}")
            st.stop()

        for msg in warn_msgs:
            st.warning(msg)

        try:
            scored = predict_batch(pipeline, cleaned_df, low_max=low_max, medium_max=medium_max)
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            st.stop()

        # Batch summary KPIs
        total_scored = len(scored)
        pred_yes = int((scored["PredictedChurn"] == "Yes").sum())
        high_risk = int((scored["RiskLevel"] == "High Risk").sum())
        avg_prob = float(scored["ChurnProbability"].mean() * 100.0)

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi_card("Customers Scored", f"{total_scored:,}", f"Model: {active_model_name}")
        with b2:
            render_kpi_card("Predicted to Churn", f"{pred_yes:,}", f"{pred_yes / max(total_scored, 1) * 100:.1f}%", "#F87171")
        with b3:
            render_kpi_card("High-Risk Tier", f"{high_risk:,}", f"Prob ≥ {medium_max:.0%}", "#FBBF24")
        with b4:
            render_kpi_card("Avg Churn Probability", f"{avg_prob:.1f}%", "Estimated mean", "#38BDF8")

        st.markdown("#### Prediction Results Preview")
        st.dataframe(scored.sort_values("ChurnProbability", ascending=False), use_container_width=True, height=400)

        st.download_button(
            label="⬇️ Download Predictions as CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="churnsense_predictions.csv",
            mime="text/csv",
        )

render_footer_disclaimer()
