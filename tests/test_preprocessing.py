"""Unit tests for data cleaning, validation, and Scikit-learn preprocessing."""

import pandas as pd
import pytest

from src.data_loader import DatasetValidationError, clean_raw_dataframe
from src.preprocessing import build_preprocessor, split_features_and_target
from src.utils import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def _make_sample_df(include_target: bool = True) -> pd.DataFrame:
    row = {
        "customerID": "0001-TEST",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 55.25,
        "TotalCharges": "   ",  # Blank string to test numeric coercion
    }
    row2 = {**row, "customerID": "0002-TEST", "gender": "Male", "tenure": 36, "TotalCharges": "1989.0"}
    df = pd.DataFrame([row, row2])
    if include_target:
        df["Churn"] = ["No", "Yes"]
    return df


def test_clean_raw_dataframe_converts_blank_total_charges():
    raw = _make_sample_df()
    cleaned = clean_raw_dataframe(raw, require_target=True)
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == pytest.approx(1989.0)


def test_clean_raw_dataframe_raises_on_missing_columns():
    raw = _make_sample_df().drop(columns=["Contract"])
    with pytest.raises(DatasetValidationError, match="Contract"):
        clean_raw_dataframe(raw, require_target=True)


def test_clean_raw_dataframe_raises_on_invalid_target():
    raw = _make_sample_df()
    raw["Churn"] = ["Maybe", "No"]
    with pytest.raises(DatasetValidationError, match="Churn"):
        clean_raw_dataframe(raw, require_target=True)


def test_split_excludes_customer_id():
    cleaned = clean_raw_dataframe(_make_sample_df(), require_target=True)
    X, y = split_features_and_target(cleaned)
    assert "customerID" not in X.columns
    assert list(X.columns) == FEATURE_COLUMNS
    assert list(y) == [0, 1]


def test_preprocessor_handles_missing_and_unseen_categories():
    train_df = clean_raw_dataframe(_make_sample_df(), require_target=True)
    X_train, _ = split_features_and_target(train_df)

    pre = build_preprocessor(scale_numeric=True)
    X_trans = pre.fit_transform(X_train)
    assert X_trans.shape[0] == 2
    assert not pd.isna(X_trans).any()

    # Unseen category + missing numeric value should NOT raise an error
    test_df = X_train.iloc[[0]].copy()
    test_df["PaymentMethod"] = "Crypto (unseen)"
    test_df["MonthlyCharges"] = None
    X_test_trans = pre.transform(test_df)
    assert X_test_trans.shape[1] == X_trans.shape[1]
    assert not pd.isna(X_test_trans).any()
    assert len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES) == len(FEATURE_COLUMNS)
