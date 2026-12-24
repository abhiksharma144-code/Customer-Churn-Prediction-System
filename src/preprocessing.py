"""Scikit-learn preprocessing pipeline builder for ChurnSense.

All imputation, scaling, and encoding happen inside a ColumnTransformer so that
when used inside a Pipeline, statistics are learned ONLY from the training split.
This prevents data leakage into the test set.
"""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate model features (excluding customerID) from the binary target (0/1)."""
    X = df[FEATURE_COLUMNS].copy()
    # Convert numeric columns explicitly in case caller passes raw-ish data
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' contains unexpected values that cannot map to 0/1."
        )
    return X, y.astype(int)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical telco features.

    Parameters
    ----------
    scale_numeric : bool
        If True, standardize numeric columns (recommended for Logistic Regression).
        If False, impute only (tree-based models like Random Forest do not need scaling).
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into stratified train and test sets for reproducible evaluation."""
    X, y = split_features_and_target(df)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
