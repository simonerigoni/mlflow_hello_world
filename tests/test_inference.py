"""Integration tests of @champion model loading and @mlflow.trace inference."""

import runpy
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from mlflow_hello_world import config, data, inference, registry, tracking


def test_predict_churn_loads_champion_and_logs_trace(tmp_path: Path) -> None:
    """Loading @champion and calling predict_churn returns binary predictions and a trace."""
    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"

    exp_id = tracking.configure_tracking(
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="infer-test",
    )
    results = tracking.run_experiments(
        split=split,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="infer-test",
        cv_folds=3,
        seed=42,
    )
    registry.promote_models(results, model_name="churn-infer")

    model = inference.load_champion_model(model_name="churn-infer")
    preds = inference.predict_churn(model, inference.SAMPLE_CUSTOMERS)

    assert len(preds) == len(inference.SAMPLE_CUSTOMERS)
    assert all(p in (0, 1) for p in preds)

    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(locations=[exp_id])
    assert len(traces) >= 1


def test_predict_churn_rejects_missing_feature_columns() -> None:
    """Missing feature columns fail fast with a clear ValueError."""
    bad_df = pd.DataFrame({"tenure_months": [12]})
    with pytest.raises(ValueError, match="Missing feature columns"):
        inference.predict_churn(model=None, customers_df=bad_df)


def test_module_main_prints_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.inference loads @champion and prints results."""
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"
    monkeypatch.setattr(config, "TRACKING_DB", db_path)
    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)

    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    results = tracking.run_experiments(
        split=split, db_path=db_path, artifacts_dir=artifacts_dir, cv_folds=3, seed=42
    )
    registry.promote_models(results)

    runpy.run_module("mlflow_hello_world.inference", run_name="__main__")
    out = capsys.readouterr().out
    assert "predicted_churn" in out
