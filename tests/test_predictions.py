"""Unit tests for single-customer and batch churn predictions."""

import io
import pandas as pd
import pytest

from src.data_loader import load_and_validate_upload
from src.predict import load_model_bundle, predict_batch, predict_single
from src.utils import LOGREG_PIPELINE_PATH, MODEL_PIPELINE_PATH, classify_risk


def _sample_customer(contract: str = "Month-to-month", tenure: int = 2) -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": float(85.5 * tenure),
    }


def test_classify_risk_thresholds():
    assert classify_risk(0.10, low_max=0.35, medium_max=0.65) == "Low Risk"
    assert classify_risk(0.50, low_max=0.35, medium_max=0.65) == "Medium Risk"
    assert classify_risk(0.80, low_max=0.35, medium_max=0.65) == "High Risk"


@pytest.mark.skipif(not MODEL_PIPELINE_PATH.exists(), reason="Trained model not generated yet.")
def test_single_prediction_schema_and_bounds():
    pipe, meta = load_model_bundle()
    result = predict_single(pipe, _sample_customer())
    assert result["prediction"] in {"Yes", "No"}
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_level"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert isinstance(result["top_factors"], list)
    assert meta["selected_model"] in {"Logistic Regression", "Random Forest"}


@pytest.mark.skipif(not MODEL_PIPELINE_PATH.exists(), reason="Trained model not generated yet.")
def test_batch_prediction_handles_upload_and_unseen_values():
    pipe, _ = load_model_bundle()
    rows = [
        {"customerID": "C-1", **_sample_customer(contract="Month-to-month", tenure=2)},
        {"customerID": "C-2", **_sample_customer(contract="Two year", tenure=60)},
    ]
    rows[1]["TotalCharges"] = "  "  # Simulate blank TotalCharges in uploaded CSV
    csv_stream = io.StringIO(pd.DataFrame(rows).to_csv(index=False))

    cleaned, warns = load_and_validate_upload(csv_stream)
    assert len(warns) >= 1  # Should warn about blank TotalCharges

    scored = predict_batch(pipe, cleaned)
    assert len(scored) == 2
    assert {"PredictedChurn", "ChurnProbability", "RiskLevel"}.issubset(scored.columns)
    assert scored["ChurnProbability"].between(0.0, 1.0).all()
    assert scored.loc[0, "ChurnProbability"] > scored.loc[1, "ChurnProbability"]


@pytest.mark.skipif(not LOGREG_PIPELINE_PATH.exists(), reason="LogReg model not generated yet.")
def test_logreg_single_prediction_returns_directional_factors():
    pipe, _ = load_model_bundle(model_path=LOGREG_PIPELINE_PATH)
    result = predict_single(pipe, _sample_customer())
    assert len(result["top_factors"]) > 0
    assert all("impact_score" in f and "effect" in f for f in result["top_factors"])
