"""Page 4: Model Performance — evaluate and compare trained ML models."""

import pandas as pd
import streamlit as st

from src.evaluate import (
    chart_confusion_matrix,
    chart_feature_drivers,
    chart_roc_curves,
)
from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_kpi_card,
    render_note,
    safe_load_metadata_and_models,
    setup_page,
)

setup_page("Model Performance", icon="🤖")
render_hero(
    "Model Performance",
    "Side-by-side evaluation of classification models on the held-out test set.",
)

meta, ready = safe_load_metadata_and_models()
if not ready:
    st.stop()

selected_name = meta["selected_model"]
models = meta["models"]

# Summary header strip
c1, c2, c3, c4 = st.columns(4)
sel_metrics = models[selected_name]["metrics"]
with c1:
    render_kpi_card("Selected Model", selected_name, "Best ROC-AUC", "#2DD4BF")
with c2:
    render_kpi_card("Test ROC-AUC", f"{sel_metrics['roc_auc']:.4f}", "Threshold-independent")
with c3:
    render_kpi_card("Train / Test Split", f"{meta['train_rows']:,} / {meta['test_rows']:,}", "80/20 stratified")
with c4:
    render_kpi_card("Random Seed", str(meta["random_state"]), "Reproducible split")

render_note(
    f"<strong>Model selection criterion:</strong> {meta['selection_criterion']}. "
    "Because ~26.5% of customers churn, <strong>accuracy alone can be misleading</strong> "
    "(predicting 'No' for everyone would still score ~73.5% accuracy!). "
    "All preprocessing (imputation, scaling, one-hot encoding) was fitted <strong>only on training data</strong> "
    "inside a Scikit-learn Pipeline to prevent data leakage."
)

# Beginner-friendly metric guide
with st.expander("What do Accuracy, Precision, Recall, F1, and ROC-AUC mean in simple English?"):
    st.markdown(
        """
        - **Accuracy**: Overall percentage of correct predictions (both churn and retained).
        - **Precision**: Out of customers the model flagged as *likely to churn*, what percentage actually churned? High precision means fewer false alarms.
        - **Recall**: Out of all customers who *actually churned*, what percentage did the model catch? High recall means fewer missed at-risk customers.
        - **F1-score**: Balance (harmonic mean) between Precision and Recall — helpful when classes are imbalanced.
        - **ROC-AUC**: How well the model ranks churners above non-churners across all probability cutoffs (`0.50` = random guessing, `1.00` = perfect ranking).
        """
    )

# Comparison table
st.markdown("### Model Comparison Table (Held-Out Test Set)")
rows = []
for name, info in models.items():
    m = info["metrics"]
    rows.append(
        {
            "Model": f"{name} ★" if name == selected_name else name,
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-score": round(m["f1"], 4),
            "ROC-AUC": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
        }
    )
comp_df = pd.DataFrame(rows)
st.dataframe(comp_df, use_container_width=True, hide_index=True)

# Highlight the practical Precision vs. Recall trade-off using exact confusion matrix counts
if "Logistic Regression" in models and "Random Forest" in models:
    lr_m = models["Logistic Regression"]["metrics"]
    rf_m = models["Random Forest"]["metrics"]
    lr_cm = models["Logistic Regression"]["confusion_matrix"]
    rf_cm = models["Random Forest"]["confusion_matrix"]
    st.markdown("#### Logistic Regression vs. Random Forest — Interview-Ready Summary")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            f"""
            <div class="cs-card">
                <span class="cs-badge cs-badge-blue">Linear Baseline</span>
                <h3 style="margin-top:0.5rem;">Logistic Regression</h3>
                <p>Learns a straight-line weighted sum of features after scaling. Fast, transparent, and easy to explain directionally (positive weight = higher churn odds).</p>
                <p><strong>Confusion Matrix (374 actual churners):</strong> Caught <strong>{lr_cm[1][1]}</strong> churners (Recall {lr_m['recall']:.1%}), missed <strong>{lr_cm[1][0]}</strong>, and raised <strong>{lr_cm[0][1]}</strong> false alarms (Precision {lr_m['precision']:.1%}).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            f"""
            <div class="cs-card">
                <span class="cs-badge cs-badge-teal">Selected Model ★</span>
                <h3 style="margin-top:0.5rem;">Random Forest</h3>
                <p>Averages 200 decision trees (max depth 10, min leaf 5) to capture non-linear combinations such as short tenure + month-to-month contracts.</p>
                <p><strong>Confusion Matrix (374 actual churners):</strong> Caught <strong>{rf_cm[1][1]}</strong> churners (Recall {rf_m['recall']:.1%}), missed <strong>{rf_cm[1][0]}</strong>, and raised <strong>{rf_cm[0][1]}</strong> false alarms (Precision {rf_m['precision']:.1%}).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    render_note(
        f"<strong>Precision–Recall trade-off in practice:</strong> "
        f"Random Forest raises fewer false alarms (Precision <strong>{rf_m['precision']:.4f}</strong> vs. {lr_m['precision']:.4f}) "
        f"and ranks churners slightly better overall (ROC-AUC <strong>{rf_m['roc_auc']:.4f}</strong> vs. {lr_m['roc_auc']:.4f}), "
        f"so it is selected as the default model. However, Logistic Regression catches <strong>{lr_cm[1][1] - rf_cm[1][1]} more</strong> "
        f"actual churners (Recall <strong>{lr_m['recall']:.4f}</strong> vs. {rf_m['recall']:.4f}, F1 <strong>{lr_m['f1']:.4f}</strong> vs. {rf_m['f1']:.4f}). "
        f"A retention team with cheap outreach (e.g., an email) may prefer higher Recall; a team offering expensive discounts may prefer higher Precision."
    )

# ROC curve comparison
st.plotly_chart(chart_roc_curves(models), use_container_width=True)

# Per-model deep dive
st.markdown("### Detailed Model Diagnostics")
chosen = st.selectbox(
    "Choose a model to inspect:",
    list(models.keys()),
    index=list(models.keys()).index(selected_name),
)
info = models[chosen]
st.caption(info.get("description", ""))

left, right = st.columns(2)
with left:
    st.plotly_chart(chart_confusion_matrix(info["confusion_matrix"], chosen), use_container_width=True)
with right:
    st.markdown("#### Classification Report")
    rep_df = pd.DataFrame(info["classification_report"]).T
    for col in ["precision", "recall", "f1-score"]:
        if col in rep_df.columns:
            rep_df[col] = rep_df[col].round(4)
    if "support" in rep_df.columns:
        rep_df["support"] = rep_df["support"].round(0)
    st.dataframe(rep_df, use_container_width=True)

# Feature Drivers
if info.get("top_features"):
    st.markdown("### Feature Importance & Key Drivers")
    st.plotly_chart(chart_feature_drivers(info["top_features"], chosen), use_container_width=True)
    if chosen == "Logistic Regression":
        st.caption(
            "Bars show the largest learned coefficient magnitudes after scaling/encoding. "
            "Red = pushes predicted churn risk up; Green = pushes predicted churn risk down."
        )
    else:
        st.caption(
            "Bars show Gini feature importance inside Random Forest (which features reduced impurity most across trees). "
            "Note: importance reflects predictive usefulness, not causation."
        )

    with st.expander("View Feature Importance Table (Top 10)"):
        drv_tbl = pd.DataFrame(info["top_features"][:10])
        drv_tbl = drv_tbl[["feature", "importance", "direction"]].copy()
        drv_tbl["importance"] = drv_tbl["importance"].round(4)
        drv_tbl.columns = ["Feature", "Importance / |Coefficient|", "Signal Type"]
        st.dataframe(drv_tbl, use_container_width=True, hide_index=True)
        st.caption(
            "Plain-English takeaway: How long a customer has stayed (**tenure**), what they pay (**TotalCharges** / "
            "**MonthlyCharges**), contract flexibility (**Month-to-month** vs. **Two year**), and internet/security "
            "options (**Fiber optic**, **OnlineSecurity**, **TechSupport**, **Electronic check**) carry the strongest predictive signal."
        )

render_footer_disclaimer()
