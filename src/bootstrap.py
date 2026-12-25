"""First-start bootstrap helper for ChurnSense (local & Streamlit Community Cloud).

Ensures the public IBM Telco Customer Churn CSV and trained model artifacts
exist before the dashboard renders:
1. If the dataset CSV is missing, downloads it atomically from the official IBM URL.
2. If any trained model artifact is missing, runs the existing training pipeline.
3. Skips downloading/training immediately when valid files already exist.
4. Uses a thread lock so concurrent visitors on cold startup never collide.

No extra third-party dependencies are required (uses Python's standard library).
"""

import os
from pathlib import Path
import tempfile
import threading
import urllib.error
import urllib.request

from src.data_loader import DatasetValidationError, load_telco_data
from src.train import train_and_save_models
from src.utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_DATASET_URL,
    LOGREG_PIPELINE_PATH,
    METADATA_PATH,
    MODEL_PIPELINE_PATH,
    RF_PIPELINE_PATH,
)

# Prevents simultaneous downloads or training runs when multiple users hit a cold app
_BOOTSTRAP_LOCK = threading.Lock()

REQUIRED_MODEL_PATHS = (
    MODEL_PIPELINE_PATH,
    LOGREG_PIPELINE_PATH,
    RF_PIPELINE_PATH,
    METADATA_PATH,
)


def dataset_exists(path: Path = DEFAULT_DATA_PATH) -> bool:
    """Return True if the dataset CSV exists and is non-empty."""
    return path.exists() and path.is_file() and path.stat().st_size > 0


def all_model_artifacts_exist(model_paths: tuple[Path, ...] = REQUIRED_MODEL_PATHS) -> bool:
    """Return True if every expected model pipeline and metadata file exists and is non-empty."""
    return all(p.exists() and p.is_file() and p.stat().st_size > 0 for p in model_paths)


def download_dataset(
    target_path: Path = DEFAULT_DATA_PATH,
    url: str = DEFAULT_DATASET_URL,
    timeout: int = 30,
) -> Path:
    """Download and validate the IBM Telco CSV atomically so partial files are never kept."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "ChurnSense-Streamlit-App/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} while downloading dataset.")
            content = response.read()

        if not content:
            raise RuntimeError("Downloaded dataset file was empty.")

        # Write to a temp file in the same folder, validate it, then swap atomically
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=".telco_download_",
            suffix=".csv.tmp",
            delete=False,
        ) as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)

        # Verify the downloaded CSV matches the expected schema before saving permanently
        load_telco_data(tmp_path, add_helpers=False)
        os.replace(tmp_path, target_path)
        tmp_path = None
        return target_path

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Could not download the IBM Telco Customer Churn dataset from the official URL. "
            f"Check internet connectivity and try again. Details: {exc}"
        ) from exc
    except DatasetValidationError as exc:
        raise RuntimeError(
            f"The downloaded dataset failed schema validation: {exc}"
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_project_ready(
    data_path: Path = DEFAULT_DATA_PATH,
    dataset_url: str = DEFAULT_DATASET_URL,
    model_paths: tuple[Path, ...] = REQUIRED_MODEL_PATHS,
    timeout: int = 30,
) -> dict:
    """Ensure the dataset and trained model artifacts exist, creating them once if absent.

    Returns a summary dictionary indicating whether downloading or training occurred.
    """
    data_path = Path(data_path)
    dataset_downloaded = False
    models_trained = False

    with _BOOTSTRAP_LOCK:
        if not dataset_exists(data_path):
            download_dataset(target_path=data_path, url=dataset_url, timeout=timeout)
            dataset_downloaded = True

        if not all_model_artifacts_exist(model_paths):
            try:
                train_and_save_models(data_path=data_path)
                models_trained = True
            except Exception as exc:
                raise RuntimeError(
                    "Dataset is available, but training the machine learning models failed. "
                    f"Details: {exc}"
                ) from exc

    return {
        "dataset_downloaded": dataset_downloaded,
        "models_trained": models_trained,
        "dataset_path": str(data_path),
    }
