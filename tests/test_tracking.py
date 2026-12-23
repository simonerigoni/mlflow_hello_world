"""Integration tests of experiment tracking against a temporary SQLite store."""

import runpy
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from mlflow_hello_world import config, data, tracking


def test_configure_tracking_creates_sqlite_and_explicit_artifact_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """configure_tracking keeps both mlflow.db and artifacts inside the target dir."""
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "store" / "mlflow.db"
    artifacts_dir = tmp_path / "store" / "mlartifacts"

    exp_id = tracking.configure_tracking(
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="test-exp",
    )

    assert db_path.is_file()
    assert artifacts_dir.is_dir()
    assert not (tmp_path / "mlruns").exists()

    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    exp = client.get_experiment(exp_id)
    assert exp is not None
    assert exp.artifact_location == config.artifacts_uri(artifacts_dir)


def test_run_experiments_logs_five_runs_with_cv_and_test_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 5 candidate models log CV metrics, test metrics, plots and loadable models."""
    monkeypatch.chdir(tmp_path)
    df = data.generate_churn_dataset(n_rows=160, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"

    results = tracking.run_experiments(
        split=split,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="churn-test",
        cv_folds=3,
        seed=42,
    )

    assert len(results) == 5
    assert not (tmp_path / "mlruns").exists()

    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    for result in results:
        assert 0.0 <= result.cv_f1 <= 1.0
        assert 0.5 <= result.cv_roc_auc <= 1.0
        assert 0.0 <= result.test_f1 <= 1.0
        assert 0.5 <= result.test_roc_auc <= 1.0

        run = client.get_run(result.run_id)
        for key in ("cv_f1", "cv_roc_auc", "test_accuracy", "test_f1", "test_roc_auc"):
            assert key in run.data.metrics
        assert run.data.tags["model_family"] == result.model_family

        artifact_paths = {a.path for a in client.list_artifacts(result.run_id, "plots")}
        assert artifact_paths == {"plots/confusion_matrix.png", "plots/roc_curve.png"}

        # Every logged model (including skops tree models) must reload cleanly via pyfunc.
        loaded = mlflow.pyfunc.load_model(result.model_uri)
        preds = loaded.predict(split.X_test.head(3))
        assert len(preds) == 3


def test_module_main_runs_tracking_and_prints_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.tracking logs runs and prints a summary."""
    monkeypatch.setattr(config, "TRACKING_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "mlartifacts")
    monkeypatch.setattr(config, "CV_FOLDS", 3)

    runpy.run_module("mlflow_hello_world.tracking", run_name="__main__")
    out = capsys.readouterr().out
    assert "logreg-alpha-1.0" in out
    assert "rf-depth-4" in out
    assert "cv_f1" in out
