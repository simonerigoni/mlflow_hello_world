"""Unit tests of the config module."""

import runpy
from pathlib import Path

import pytest

from mlflow_hello_world import config

CONSTANTS = [
    "PROJECT_NAME",
    "ROOT",
    "DATA_FOLDER",
    "DATASET_CSV",
    "TEMP_FOLDER",
    "TRACKING_DB",
    "ARTIFACTS_DIR",
    "IMAGES",
    "EXPERIMENT_NAME",
    "REGISTERED_MODEL_NAME",
    "CHAMPION_ALIAS",
    "CHALLENGER_ALIAS",
    "RANDOM_SEED",
    "DATASET_ROWS",
    "TEST_SIZE",
    "CV_FOLDS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "SERVING_PORT",
]


def test_paths_are_under_project_root() -> None:
    """All project paths derive from ROOT and keep ephemeral data in temp/."""
    assert config.ROOT.is_dir()
    assert config.DATA_FOLDER == config.ROOT / "data"
    assert config.DATASET_CSV == config.DATA_FOLDER / "customers_churn.csv"
    assert config.TEMP_FOLDER == config.ROOT / "temp"
    assert config.TRACKING_DB == config.TEMP_FOLDER / "mlflow.db"
    assert config.ARTIFACTS_DIR == config.TEMP_FOLDER / "mlartifacts"
    assert config.IMAGES == config.ROOT / "images"


def test_tracking_uri_uses_posix_sqlite_format(tmp_path: Path) -> None:
    """tracking_uri returns a SQLAlchemy-valid sqlite:/// URI using forward slashes."""
    db_path = tmp_path / "nested" / "mlflow.db"
    uri = config.tracking_uri(db_path)
    assert uri.startswith("sqlite:///")
    assert "\\" not in uri
    assert uri == f"sqlite:///{db_path.resolve().as_posix()}"


def test_artifacts_uri_returns_file_uri(tmp_path: Path) -> None:
    """artifacts_uri returns a valid file:// URI for the artifact directory."""
    artifacts = tmp_path / "mlartifacts"
    uri = config.artifacts_uri(artifacts)
    assert uri.startswith("file://")
    assert uri == artifacts.resolve().as_uri()


def test_module_main_prints_all_constants(capsys: pytest.CaptureFixture[str]) -> None:
    """Running python -m mlflow_hello_world.config prints every setting."""
    runpy.run_module("mlflow_hello_world.config", run_name="__main__")
    out = capsys.readouterr().out
    for name in CONSTANTS:
        assert f"{name} =" in out
    assert "tracking_uri() =" in out
    assert "artifacts_uri() =" in out
