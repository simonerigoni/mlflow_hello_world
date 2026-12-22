"""Unit tests of the plotting helpers."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from mlflow_hello_world import config, plots


def test_save_confusion_matrix_writes_valid_png(tmp_path: Path) -> None:
    """save_confusion_matrix writes a non-empty PNG file."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    out = tmp_path / "plots" / "confusion_matrix.png"

    result = plots.save_confusion_matrix(y_true, y_pred, out)

    assert result == out
    assert out.is_file()
    raw = out.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 1000


def test_save_roc_curve_writes_valid_png(tmp_path: Path) -> None:
    """save_roc_curve writes a non-empty PNG file."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.4, 0.8, 0.9, 0.2, 0.3])
    out = tmp_path / "plots" / "roc_curve.png"

    result = plots.save_roc_curve(y_true, y_prob, 0.83, out)

    assert result == out
    assert out.is_file()
    raw = out.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 1000


def test_module_main_creates_sample_plots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.plots writes sample PNGs into TEMP_FOLDER."""
    monkeypatch.setattr(config, "TEMP_FOLDER", tmp_path)

    runpy.run_module("mlflow_hello_world.plots", run_name="__main__")
    out = capsys.readouterr().out
    assert (tmp_path / "sample_confusion_matrix.png").is_file()
    assert (tmp_path / "sample_roc_curve.png").is_file()
    assert "Saved sample plots" in out
