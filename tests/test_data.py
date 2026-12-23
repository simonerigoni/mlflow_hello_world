"""Unit tests of the synthetic churn dataset module."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlflow_hello_world import config, data


def test_generate_churn_dataset_is_deterministic() -> None:
    """The same seed always generates identical rows; a different seed differs."""
    first = data.generate_churn_dataset(n_rows=100, seed=42)
    second = data.generate_churn_dataset(n_rows=100, seed=42)
    other = data.generate_churn_dataset(n_rows=100, seed=99)

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(other)


def test_generate_churn_dataset_schema_and_signal() -> None:
    """Generated data has the expected columns, realistic churn rate and learnable signal."""
    df = data.generate_churn_dataset(n_rows=config.DATASET_ROWS, seed=config.RANDOM_SEED)

    expected_cols = ["customer_id", *config.FEATURE_COLUMNS, config.TARGET_COLUMN]
    assert list(df.columns) == expected_cols
    assert len(df) == config.DATASET_ROWS
    assert df["customer_id"].is_unique
    assert set(df[config.TARGET_COLUMN].unique()) == {0, 1}

    churn_rate = float(df[config.TARGET_COLUMN].to_numpy().mean())
    assert 0.20 <= churn_rate <= 0.45

    # Churned customers should clearly have more support tickets and longer inactivity.
    churned = df[df[config.TARGET_COLUMN] == 1]
    retained = df[df[config.TARGET_COLUMN] == 0]
    assert float(np.asarray(churned["support_tickets"]).mean()) > float(
        np.asarray(retained["support_tickets"]).mean()
    )
    assert float(np.asarray(churned["days_since_last_order"]).mean()) > float(
        np.asarray(retained["days_since_last_order"]).mean()
    )


def test_generate_churn_dataset_rejects_too_few_rows() -> None:
    """A dataset too small for stratified splitting is rejected."""
    with pytest.raises(ValueError, match="at least 20"):
        data.generate_churn_dataset(n_rows=5, seed=42)


def test_save_and_load_dataset_round_trip(tmp_path: Path) -> None:
    """Saving to CSV and loading back preserves columns and row counts."""
    df = data.generate_churn_dataset(n_rows=50, seed=42)
    csv_path = tmp_path / "customers_churn.csv"

    saved = data.save_dataset(df, csv_path)
    loaded = data.load_dataset(saved)

    assert saved == csv_path
    assert len(loaded) == 50
    assert list(loaded.columns) == list(df.columns)


def test_load_dataset_errors_on_missing_file_or_columns(tmp_path: Path) -> None:
    """Missing file or missing required columns raise clear errors."""
    with pytest.raises(FileNotFoundError, match="customers_churn.csv"):
        data.load_dataset(tmp_path / "customers_churn.csv")

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"customer_id": [1, 2], "wrong_col": [3, 4]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        data.load_dataset(bad_csv)


def test_split_dataset_is_stratified() -> None:
    """Train and test splits match TEST_SIZE and preserve the churn rate."""
    df = data.generate_churn_dataset(n_rows=200, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)

    assert len(split.X_train) == 150
    assert len(split.X_test) == 50
    assert list(split.X_train.columns) == config.FEATURE_COLUMNS
    assert abs(float(split.y_train.mean()) - float(split.y_test.mean())) < 0.05


def test_committed_dataset_exists_and_is_valid() -> None:
    """The committed data/customers_churn.csv matches the generator output."""
    committed = data.load_dataset(config.DATASET_CSV)
    regenerated = data.generate_churn_dataset(n_rows=config.DATASET_ROWS, seed=config.RANDOM_SEED)
    pd.testing.assert_frame_equal(committed, regenerated)


def test_module_main_prints_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.data writes the CSV and prints a summary."""
    target = tmp_path / "customers_churn.csv"
    monkeypatch.setattr(config, "DATASET_CSV", target)

    runpy.run_module("mlflow_hello_world.data", run_name="__main__")
    out = capsys.readouterr().out
    assert target.is_file()
    assert "Saved 500 rows" in out
