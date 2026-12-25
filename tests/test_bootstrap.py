"""Unit tests for the first-start bootstrap helper (src/bootstrap.py)."""

from pathlib import Path
import urllib.error

import pytest

from src import bootstrap


def test_ensure_project_ready_skips_when_files_exist(tmp_path, monkeypatch):
    """When CSV and all model files already exist, neither download nor training runs."""
    data_file = tmp_path / "Telco-Customer-Churn.csv"
    data_file.write_text("dummy", encoding="utf-8")

    model_files = []
    for name in ("best.joblib", "lr.joblib", "rf.joblib", "meta.json"):
        p = tmp_path / name
        p.write_text("ok", encoding="utf-8")
        model_files.append(p)

    called = {"download": False, "train": False}
    monkeypatch.setattr(bootstrap, "download_dataset", lambda **kw: called.__setitem__("download", True))
    monkeypatch.setattr(bootstrap, "train_and_save_models", lambda **kw: called.__setitem__("train", True))

    status = bootstrap.ensure_project_ready(data_path=data_file, model_paths=tuple(model_files))
    assert status["dataset_downloaded"] is False
    assert status["models_trained"] is False
    assert called == {"download": False, "train": False}


def test_ensure_project_ready_downloads_and_trains_when_missing(tmp_path, monkeypatch):
    """When CSV and model artifacts are absent, both download and training run once."""
    data_file = tmp_path / "Telco-Customer-Churn.csv"
    model_files = (tmp_path / "best.joblib", tmp_path / "meta.json")
    calls = []

    def fake_download(target_path, url, timeout=30):
        calls.append("download")
        Path(target_path).write_text("csv", encoding="utf-8")
        return Path(target_path)

    def fake_train(data_path):
        calls.append("train")
        for mf in model_files:
            mf.write_text("model", encoding="utf-8")
        return {}

    monkeypatch.setattr(bootstrap, "download_dataset", fake_download)
    monkeypatch.setattr(bootstrap, "train_and_save_models", fake_train)

    status = bootstrap.ensure_project_ready(data_path=data_file, model_paths=model_files)
    assert status["dataset_downloaded"] is True
    assert status["models_trained"] is True
    assert calls == ["download", "train"]


def test_download_dataset_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    """A failed download raises a clear RuntimeError and does not create a broken CSV."""
    target = tmp_path / "Telco-Customer-Churn.csv"

    def fail_urlopen(*args, **kwargs):
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", fail_urlopen)

    with pytest.raises(RuntimeError, match="Could not download"):
        bootstrap.download_dataset(target_path=target, url="https://example.invalid/data.csv")

    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_ensure_project_ready_wraps_training_error(tmp_path, monkeypatch):
    """Training failures raise a clear RuntimeError instead of crashing silently."""
    data_file = tmp_path / "Telco-Customer-Churn.csv"
    data_file.write_text("csv", encoding="utf-8")
    missing_model = (tmp_path / "missing.joblib",)

    def fail_train(data_path):
        raise ValueError("simulated training error")

    monkeypatch.setattr(bootstrap, "train_and_save_models", fail_train)

    with pytest.raises(RuntimeError, match="training the machine learning models failed"):
        bootstrap.ensure_project_ready(data_path=data_file, model_paths=missing_model)
