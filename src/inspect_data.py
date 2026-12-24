"""Inspect the raw IBM Telco Customer Churn dataset.

Run this script from the project root folder:
    python src/inspect_data.py

It prints a beginner-friendly summary of the dataset shape, column names,
data types, missing values, blank strings in numeric-looking columns,
duplicate customer IDs, and target (Churn) distribution.
"""

from pathlib import Path
import sys
import pandas as pd

# Default location for the dataset inside the project folder
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Telco-Customer-Churn.csv"


def inspect_dataset(path: Path = DATA_PATH) -> None:
    """Load the CSV and print key data-quality checks."""
    if not path.exists():
        print(f"ERROR: Dataset not found at: {path}")
        print("See data/README.md for instructions on downloading the dataset.")
        sys.exit(1)

    # Read everything as-is first so we can catch blank strings or odd values
    df = pd.read_csv(path)

    print("=" * 60)
    print("CHURNSENSE - RAW DATASET INSPECTION REPORT")
    print("=" * 60)
    print(f"File path : {path}")
    print(f"File size : {path.stat().st_size / 1024:.1f} KB")
    print(f"Rows      : {df.shape[0]:,}")
    print(f"Columns   : {df.shape[1]}")

    print("\n--- Column Names & Raw Data Types ---")
    for col in df.columns:
        non_null = df[col].notna().sum()
        print(f"  {col:<20} dtype={str(df[col].dtype):<10} non-null={non_null:,}")

    print("\n--- Missing Values (NaN) ---")
    missing = df.isna().sum()
    if missing.sum() == 0:
        print("  None detected via pandas isna().")
    else:
        for col, count in missing[missing > 0].items():
            print(f"  {col}: {count}")

    print("\n--- Blank / Whitespace-Only Strings in Text Columns ---")
    blank_found = False
    for col in df.select_dtypes(include="object").columns:
        blank_count = df[col].astype(str).str.strip().eq("").sum()
        if blank_count > 0:
            blank_found = True
            print(f"  {col}: {blank_count} blank rows")
    if not blank_found:
        print("  None found.")

    # Specific check for TotalCharges (known to contain spaces in the IBM dataset)
    if "TotalCharges" in df.columns:
        coerced = pd.to_numeric(df["TotalCharges"], errors="coerce")
        invalid_count = coerced.isna().sum() - df["TotalCharges"].isna().sum()
        print(f"\n--- TotalCharges Numeric Conversion Check ---")
        print(f"  Values that become NaN when converted to float: {invalid_count}")
        if invalid_count > 0:
            bad_rows = df.loc[coerced.isna() & df["TotalCharges"].notna(), ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
            print("  Sample affected rows (first 5):")
            print(bad_rows.head(5).to_string(index=False))

    print("\n--- Duplicate Checks ---")
    print(f"  Duplicate full rows      : {df.duplicated().sum()}")
    if "customerID" in df.columns:
        print(f"  Duplicate customerIDs    : {df['customerID'].duplicated().sum()}")

    if "Churn" in df.columns:
        print("\n--- Target Column ('Churn') Distribution ---")
        counts = df["Churn"].value_counts(dropna=False)
        pcts = df["Churn"].value_counts(normalize=True, dropna=False) * 100
        for label in counts.index:
            print(f"  {str(label):<6}: {counts[label]:>5,} ({pcts[label]:.2f}%)")

    print("\n--- Numeric Summary (raw) ---")
    print(df.describe().to_string())

    print("\n--- Unique Value Counts for Categorical Columns ---")
    for col in df.select_dtypes(include="object").columns:
        if col not in ("customerID", "TotalCharges"):
            uniq = sorted(df[col].dropna().unique().tolist())
            print(f"  {col:<20} ({len(uniq)}): {uniq}")

    print("\n--- First 3 Rows Preview ---")
    print(df.head(3).to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    inspect_dataset()
