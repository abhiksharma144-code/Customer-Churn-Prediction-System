# Dataset Folder

This project uses the public **IBM Telco Customer Churn** dataset as its default dataset.

## Source

- Official repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Direct CSV URL: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- Repository license: **Apache License 2.0**

## Download on Windows (PowerShell)

```powershell
curl.exe -fsSL -o data/Telco-Customer-Churn.csv "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
```

Verify the raw dataset using the inspection script:

```powershell
python src/inspect_data.py
```

## Why is the CSV ignored by Git?

Dataset files (`*.csv`) are listed in `.gitignore` so large or externally sourced data files are not committed directly into the repository. Download the dataset locally into this folder as:

```
data/Telco-Customer-Churn.csv
```

## Notes

- This dataset is for educational and portfolio demonstration purposes only.
- It is a historical sample dataset, not live company data.
- `Churn` is the target column (`Yes` / `No`).
- `customerID` is an identifier and must not be used as a model feature.
