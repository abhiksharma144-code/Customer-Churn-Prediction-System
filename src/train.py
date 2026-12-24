"""Train, evaluate, compare, and save ChurnSense classification models.

Run from the project root folder:
    python -m src.train

Models trained:
1. Logistic Regression (baseline, with StandardScaler)
2. Random Forest Classifier (tree ensemble, no scaling needed)

Selection criterion:
Because churn datasets are imbalanced (~26.5% churn), we do NOT pick a model
using accuracy alone. We select the best model primarily by held-out ROC-AUC,
with F1-score as the tie-breaker.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loader import load_telco_data
from src.evaluate import evaluate_model, extract_feature_importance
from src.preprocessing import build_preprocessor, create_train_test_split
from src.utils import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    LOGREG_PIPELINE_PATH,
    METADATA_PATH,
    MODEL_PIPELINE_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RF_PIPELINE_PATH,
)


def train_and_save_models(data_path: Path = DEFAULT_DATA_PATH) -> dict:
    """Fit both models on the training split, evaluate on test split, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_telco_data(data_path, add_helpers=False)
    X_train, X_test, y_train, y_test = create_train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE
    )

    candidates = {
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "path": LOGREG_PIPELINE_PATH,
            "description": (
                "Interpretable linear baseline model. Uses StandardScaler on numeric "
                "features and OneHotEncoder on categorical features."
            ),
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=10,
                            min_samples_leaf=5,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "path": RF_PIPELINE_PATH,
            "description": (
                "Ensemble of 200 decision trees (max_depth=10, min_samples_leaf=5) "
                "able to capture non-linear feature interactions."
            ),
        },
    }

    results = {}
    for name, cfg in candidates.items():
        pipe = cfg["pipeline"]
        pipe.fit(X_train, y_train)
        eval_out = evaluate_model(pipe, X_test, y_test)
        drivers = extract_feature_importance(pipe, top_n=12)

        joblib.dump(pipe, cfg["path"])
        results[name] = {
            "description": cfg["description"],
            "artifact_path": cfg["path"].name,
            **eval_out,
            "top_features": drivers,
        }

    # Explicit selection criterion: highest ROC-AUC, tie-break by F1-score
    best_model_name = max(
        results.keys(),
        key=lambda n: (
            results[n]["metrics"]["roc_auc"] or 0.0,
            results[n]["metrics"]["f1"],
        ),
    )
    best_pipeline = candidates[best_model_name]["pipeline"]
    joblib.dump(best_pipeline, MODEL_PIPELINE_PATH)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate_pct": round(float(y_train.mean() * 100.0), 2),
        "test_churn_rate_pct": round(float(y_test.mean() * 100.0), 2),
        "feature_columns": FEATURE_COLUMNS,
        "selection_criterion": "Highest held-out ROC-AUC (tie-breaker: F1-score)",
        "selected_model": best_model_name,
        "models": results,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print("Training ChurnSense models on IBM Telco Customer Churn dataset...")
    meta = train_and_save_models()
    print(f"\nSplit: {meta['train_rows']:,} train / {meta['test_rows']:,} test (stratified, seed={meta['random_state']})")
    print(f"Selection criterion: {meta['selection_criterion']}")
    print("\n--- Held-Out Test Set Results ---")
    print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
    print("-" * 70)
    for model_name, info in meta["models"].items():
        m = info["metrics"]
        marker = "  <-- SELECTED" if model_name == meta["selected_model"] else ""
        print(
            f"{model_name:<22} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
            f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>9.4f}{marker}"
        )
    print(f"\nSaved best pipeline to: {MODEL_PIPELINE_PATH}")
    print(f"Saved metadata to     : {METADATA_PATH}")
