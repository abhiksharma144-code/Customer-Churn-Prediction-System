"""Model evaluation metrics and Plotly evaluation chart builders."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import COLORS, apply_plotly_theme


def evaluate_model(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute held-out test metrics, confusion matrix, ROC points, and report."""
    y_pred = pipeline.predict(X_test)
    has_proba = hasattr(pipeline, "predict_proba")
    y_proba = pipeline.predict_proba(X_test)[:, 1] if has_proba else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None,
    }

    cm = confusion_matrix(y_test, y_pred).tolist()
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Retained (No)", "Churned (Yes)"],
        output_dict=True,
        zero_division=0,
    )

    roc_data = None
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        # Downsample very dense curves slightly so JSON metadata stays lightweight
        if len(fpr) > 200:
            idx = np.linspace(0, len(fpr) - 1, 200, dtype=int)
            fpr, tpr = fpr[idx], tpr[idx]
        roc_data = {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(y), 5) for y in tpr],
        }

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "roc_curve": roc_data,
    }


def extract_feature_importance(pipeline, top_n: int = 12) -> list[dict]:
    """Extract top feature drivers from a fitted ChurnSense pipeline.

    - For Logistic Regression: uses absolute coefficient magnitude (plus direction).
    - For Random Forest: uses Gini feature_importances_.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    # Clean transformer prefixes for readability
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " = ", 1)
        if name.startswith("cat__")
        else name.replace("num__", "")
        for name in feature_names
    ]

    rows = []
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        for fname, val in zip(clean_names, coefs):
            rows.append(
                {
                    "feature": fname,
                    "importance": float(abs(val)),
                    "signed_weight": float(val),
                    "direction": "Increases churn risk" if val > 0 else "Lowers churn risk",
                }
            )
    elif hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
        for fname, val in zip(clean_names, imps):
            rows.append(
                {
                    "feature": fname,
                    "importance": float(val),
                    "signed_weight": float(val),
                    "direction": "Model split importance",
                }
            )

    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:top_n]


def chart_confusion_matrix(cm: list[list[int]], model_name: str) -> go.Figure:
    """Interactive heatmap for a 2x2 binary confusion matrix."""
    z = np.array(cm)
    labels = ["Retained (No)", "Churned (Yes)"]
    text = [
        [f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"],
        [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0, "#132038"], [1, "#2DD4BF"]],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF"),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis_autorange="reversed",
    )
    return apply_plotly_theme(fig, title=f"Confusion Matrix — {model_name}", height=360)


def chart_roc_curves(models_metadata: dict) -> go.Figure:
    """Overlay ROC curves for all evaluated models against a random baseline."""
    fig = go.Figure()
    palette = [COLORS["accent"], COLORS["accent_blue"], COLORS["warning"]]

    for idx, (name, info) in enumerate(models_metadata.items()):
        roc = info.get("roc_curve")
        auc = info["metrics"].get("roc_auc")
        if not roc:
            continue
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc:.3f})",
                line=dict(color=palette[idx % len(palette)], width=2.5),
            )
        )

    # Diagonal random-guess reference line
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(color=COLORS["text_muted"], width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        legend=dict(x=0.45, y=0.08),
    )
    return apply_plotly_theme(fig, title="ROC Curve Comparison", height=380)


def chart_feature_drivers(drivers: list[dict], model_name: str) -> go.Figure:
    """Horizontal bar chart of top features influencing a model."""
    df_drv = pd.DataFrame(drivers).iloc[::-1]
    color_map = {
        "Increases churn risk": COLORS["churn_yes"],
        "Lowers churn risk": COLORS["churn_no"],
        "Model split importance": COLORS["accent_blue"],
    }
    fig = px.bar(
        df_drv,
        x="importance",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map=color_map,
        labels={"importance": "Importance / |Coefficient|", "feature": "", "direction": ""},
    )
    fig.update_layout(yaxis_title="", xaxis_title="Importance / |Coefficient|")
    return apply_plotly_theme(fig, title=f"Top Model Drivers — {model_name}", height=400)
