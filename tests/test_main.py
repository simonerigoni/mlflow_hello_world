"""End-to-end tests of the CLI entry point (python -m mlflow_hello_world)."""

import json
import runpy
import shutil
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from mlflow_hello_world import config
from mlflow_hello_world.__main__ import main


def test_main_runs_end_to_end_and_is_idempotent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running main() twice succeeds, and the identical second run registers nothing."""
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"

    # A dataset outside the repository is recorded by file name only.
    external_dataset = tmp_path / "external_churn.csv"
    shutil.copyfile(config.DATASET_CSV, external_dataset)
    first_exit = main(
        dataset_path=external_dataset,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        cv_folds=3,
    )
    first_out = capsys.readouterr().out
    assert first_exit == 0
    assert "@champion" in first_out
    assert "@challenger" in first_out
    # Quoted so the printed command also works for paths with spaces in PowerShell
    assert 'mlflow ui --backend-store-uri "sqlite:///' in first_out

    second_exit = main(
        dataset_path=config.DATASET_CSV,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        cv_folds=3,
    )
    second_out = capsys.readouterr().out
    assert second_exit == 0
    assert "Champion kept" in second_out

    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    exp = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 10
    sources = [
        json.loads(run.inputs.dataset_inputs[0].dataset.source)["uri"]
        for run in runs
        if run.inputs is not None
    ]
    # MLflow reuses the first dataset when the name and content are the same.
    assert sources == ["external_churn.csv"] * 10

    champ = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS)
    chall = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.CHALLENGER_ALIAS)
    # The second run logs new runs but adds no versions and leaves the aliases alone.
    assert (int(champ.version), int(chall.version)) == (1, 2)
    assert len(client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'")) == 2

    traces = mlflow.search_traces(locations=[exp.experiment_id])
    assert len(traces) >= 2


def test_main_returns_exit_code_1_on_missing_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing CSV returns exit code 1 with a clear message on stderr."""
    code = main(
        dataset_path=tmp_path / "missing.csv",
        db_path=tmp_path / "mlflow.db",
        artifacts_dir=tmp_path / "mlartifacts",
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "Error:" in err
    assert "missing.csv" in err


def test_run_module_as_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """python -m mlflow_hello_world invokes main() and exits with code 0."""
    monkeypatch.setattr(config, "TRACKING_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "mlartifacts")
    monkeypatch.setattr(config, "CV_FOLDS", 3)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("mlflow_hello_world", run_name="__main__")

    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "Champion:" in out
