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

# Highlight the practical Precision vs. Recall trade-off
if "Logistic Regression" in models and "Random Forest" in models:
    lr_m = models["Logistic Regression"]["metrics"]
    rf_m = models["Random Forest"]["metrics"]
    st.caption(
        f"Trade-off note: **Random Forest** achieved slightly higher ROC-AUC ({rf_m['roc_auc']:.4f} vs. {lr_m['roc_auc']:.4f}) "
        f"and Precision ({rf_m['precision']:.4f} vs. {lr_m['precision']:.4f}), while **Logistic Regression** achieved "
        f"higher Recall ({lr_m['recall']:.4f} vs. {rf_m['recall']:.4f}) and F1 ({lr_m['f1']:.4f} vs. {rf_m['f1']:.4f})."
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

render_footer_disclaimer()
