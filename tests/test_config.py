"""Unit tests of the config module."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from mlflow_hello_world import config

# Printed by `python -m mlflow_hello_world.config`, in definition order.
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


def test_python_dash_m_prints_constants(capsys: pytest.CaptureFixture[str]) -> None:
    """python -m mlflow_hello_world.config prints each constant's name and value."""
    runpy.run_module("mlflow_hello_world.config", run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    expected = [f"{name} = {getattr(config, name)!r}" for name in CONSTANTS]
    expected += [
        f"tracking_uri() = {config.tracking_uri()!r}",
        f"artifacts_uri() = {config.artifacts_uri()!r}",
    ]
    assert lines == expected


def test_modules_hide_informational_mlflow_logs() -> None:
    """Every MLflow command shows warnings and errors, but not informational MLflow logs."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("MLFLOW_LOGGING_LEVEL", "MLFLOW_DISABLE_AGENT_HINT")
    }
    for module in ["__main__", "tracking", "registry", "inference"]:
        code = (
            f"import mlflow_hello_world.{module}, logging, os; "
            "logger = logging.getLogger('mlflow.test'); "
            "logger.info('informational message'); "
            "logger.warning('important warning'); "
            "print(os.environ.get('MLFLOW_DISABLE_AGENT_HINT'))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "informational message" not in result.stderr
        assert "important warning" in result.stderr
        assert result.stdout.strip() == "1"
