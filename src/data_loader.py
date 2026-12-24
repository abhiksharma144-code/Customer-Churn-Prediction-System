"""Dataset loading, cleaning, and validation utilities for ChurnSense."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.utils import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TENURE_BINS,
    TENURE_LABELS,
)


class DatasetValidationError(ValueError):
    """Raised when an uploaded or local CSV does not meet ChurnSense requirements."""


def clean_raw_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Clean column names, strip stray whitespace, and convert numeric fields safely.

    Note: This function does NOT impute missing values or fit any statistics,
    so it cannot cause train/test data leakage. Missing value imputation happens
    inside the Scikit-learn Pipeline fitted only on training data.
    """
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    # Check required feature columns
    required = list(FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [col for col in required if col not in cleaned.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    # Trim whitespace inside text columns (leaves genuine NaN values intact)
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].apply(
            lambda val: val.strip() if isinstance(val, str) else val
        )
        cleaned[col] = cleaned[col].replace("", pd.NA)

    # Ensure numeric features are truly numeric (blank strings in TotalCharges become NaN)
    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Normalize SeniorCitizen if stored as Yes/No in a custom CSV
    if cleaned["SeniorCitizen"].isna().all() and df["SeniorCitizen"].notna().any():
        raw_senior = df["SeniorCitizen"].astype(str).str.strip().str.lower()
        mapped = raw_senior.map({"yes": 1, "no": 0, "1": 1, "0": 0})
        if mapped.notna().any():
            cleaned["SeniorCitizen"] = mapped

    # Validate target column when required
    if require_target:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip()
        valid_targets = {"Yes", "No"}
        observed = set(cleaned[TARGET_COLUMN].dropna().unique())
        unexpected = observed - valid_targets
        if unexpected:
            raise DatasetValidationError(
                f"Target column '{TARGET_COLUMN}' must contain only 'Yes' or 'No'. "
                f"Found unexpected values: {sorted(unexpected)}"
            )

    # Keep categorical columns cleanly typed as strings/objects (preserving NaNs)
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].where(cleaned[col].notna(), None)

    return cleaned


def add_eda_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add display-friendly helper columns for EDA charts without altering ML features."""
    out = df.copy()
    if "tenure" in out.columns:
        tenure_num = pd.to_numeric(out["tenure"], errors="coerce")
        out["TenureGroup"] = pd.cut(
            tenure_num,
            bins=TENURE_BINS,
            labels=TENURE_LABELS,
            include_lowest=True,
        ).astype(str).replace("nan", "Unknown")

    if "SeniorCitizen" in out.columns:
        out["SeniorCitizenLabel"] = (
            pd.to_numeric(out["SeniorCitizen"], errors="coerce")
            .map({0: "No", 1: "Yes"})
            .fillna("Unknown")
        )

    if TARGET_COLUMN in out.columns:
        out["ChurnFlag"] = out[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    return out


def load_telco_data(
    path: Path | str = DEFAULT_DATA_PATH,
    add_helpers: bool = True,
) -> pd.DataFrame:
    """Load, validate, and clean the IBM Telco Customer Churn CSV."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{file_path}'. "
            "Follow data/README.md to download Telco-Customer-Churn.csv."
        )

    raw_df = pd.read_csv(file_path)
    if raw_df.empty:
        raise DatasetValidationError("The dataset file is empty (0 rows).")

    cleaned = clean_raw_dataframe(raw_df, require_target=True)
    if add_helpers:
        cleaned = add_eda_helper_columns(cleaned)
    return cleaned


def get_data_quality_summary(df: pd.DataFrame) -> dict:
    """Return a concise dictionary summarizing basic data-quality checks."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()) if ID_COLUMN in df.columns else 0,
        "missing_total_charges": int(df["TotalCharges"].isna().sum()) if "TotalCharges" in df.columns else 0,
        "missing_cells_in_features": int(df[FEATURE_COLUMNS].isna().sum().sum()),
    }


def load_and_validate_upload(uploaded_file) -> Tuple[pd.DataFrame, list[str]]:
    """Load a user-uploaded CSV for batch prediction and return (cleaned_df, warnings).

    Note: The target column ('Churn') is optional for batch scoring.
    """
    warnings_list: list[str] = []
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise DatasetValidationError(f"Could not read CSV file: {exc}") from exc

    if raw_df.empty:
        raise DatasetValidationError("The uploaded CSV file contains no rows.")

    cleaned = clean_raw_dataframe(raw_df, require_target=False)

    # Report helpful warnings for missing numeric/categorical entries
    for col in NUMERIC_FEATURES:
        n_miss = int(cleaned[col].isna().sum())
        if n_miss > 0:
            warnings_list.append(
                f"'{col}' has {n_miss} missing or non-numeric value(s); median imputation will be applied."
            )
    for col in CATEGORICAL_FEATURES:
        n_miss = int(cleaned[col].isna().sum())
        if n_miss > 0:
            warnings_list.append(
                f"'{col}' has {n_miss} missing value(s); most-frequent imputation will be applied."
            )

    return cleaned, warnings_list
