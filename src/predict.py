"""Model loading and single/batch prediction helpers for ChurnSense."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils import (
    DEFAULT_LOW_RISK_MAX,
    DEFAULT_MEDIUM_RISK_MAX,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PIPELINE_PATH,
    NUMERIC_FEATURES,
    classify_risk,
)


def load_model_bundle(
    model_path: Path = MODEL_PIPELINE_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[object, dict]:
    """Load the saved best Scikit-learn pipeline and its evaluation metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run 'python -m src.train' first to train and save the models."
        )
    pipeline = joblib.load(model_path)
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def _readable_feature_label(raw_name: str) -> str:
    """Turn a ColumnTransformer feature name into plain English."""
    if raw_name.startswith("num__"):
        col = raw_name.replace("num__", "")
        labels = {
            "tenure": "Tenure (months)",
            "MonthlyCharges": "Monthly Charges",
            "TotalCharges": "Total Charges",
            "SeniorCitizen": "Senior Citizen status",
        }
        return labels.get(col, col)
    if raw_name.startswith("cat__"):
        rest = raw_name.replace("cat__", "")
        if "_" in rest:
            col, val = rest.split("_", 1)
            return f"{col} = {val}"
        return rest
    return raw_name


def explain_single_prediction(pipeline, customer_df: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Return a plain-language list of key factors influencing a single prediction.

    - For Logistic Regression: calculates exact linear log-odds contributions
      (scaled/encoded value * learned coefficient) for the customer.
    - For other models (e.g., Random Forest): falls back to the model's global
      top feature importances with the customer's actual input values.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(customer_df)
    feature_names = preprocessor.get_feature_names_out()

    factors = []
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        values = np.asarray(transformed[0]).ravel()
        contribs = values * coefs
        idx_sorted = np.argsort(np.abs(contribs))[::-1]
        for idx in idx_sorted:
            score = float(contribs[idx])
            if abs(score) < 1e-6:
                continue
            factors.append(
                {
                    "factor": _readable_feature_label(feature_names[idx]),
                    "impact_score": round(score, 3),
                    "effect": (
                        "Pushes prediction toward churn"
                        if score > 0
                        else "Pushes prediction toward staying"
                    ),
                }
            )
            if len(factors) >= top_k:
                break
    elif hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
        idx_sorted = np.argsort(imps)[::-1][:top_k]
        for idx in idx_sorted:
            factors.append(
                {
                    "factor": _readable_feature_label(feature_names[idx]),
                    "impact_score": round(float(imps[idx]), 3),
                    "effect": "Important factor in the trained model",
                }
            )
    return factors


def predict_single(
    pipeline,
    customer_data: dict,
    low_max: float = DEFAULT_LOW_RISK_MAX,
    medium_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> dict:
    """Run churn prediction for one customer dictionary using the saved pipeline."""
    row = {col: customer_data.get(col) for col in FEATURE_COLUMNS}
    input_df = pd.DataFrame([row])
    for col in NUMERIC_FEATURES:
        input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

    pred_int = int(pipeline.predict(input_df)[0])
    proba = float(pipeline.predict_proba(input_df)[0, 1]) if hasattr(pipeline, "predict_proba") else float(pred_int)
    risk = classify_risk(proba, low_max=low_max, medium_max=medium_max)
    factors = explain_single_prediction(pipeline, input_df, top_k=5)

    return {
        "prediction": "Yes" if pred_int == 1 else "No",
        "prediction_label": "Likely to Churn" if pred_int == 1 else "Likely to Stay",
        "churn_probability": proba,
        "risk_level": risk,
        "top_factors": factors,
    }


def predict_batch(
    pipeline,
    df: pd.DataFrame,
    low_max: float = DEFAULT_LOW_RISK_MAX,
    medium_max: float = DEFAULT_MEDIUM_RISK_MAX,
) -> pd.DataFrame:
    """Score a validated DataFrame and append prediction columns cleanly."""
    X = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    preds = pipeline.predict(X)
    probas = (
        pipeline.predict_proba(X)[:, 1]
        if hasattr(pipeline, "predict_proba")
        else preds.astype(float)
    )

    result = df.copy()
    result["PredictedChurn"] = ["Yes" if int(p) == 1 else "No" for p in preds]
    result["ChurnProbability"] = np.round(probas, 4)
    result["RiskLevel"] = [
        classify_risk(float(p), low_max=low_max, medium_max=medium_max) for p in probas
    ]
    return result
