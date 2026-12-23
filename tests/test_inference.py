"""Integration tests of @champion model loading and @mlflow.trace inference."""

import runpy
from pathlib import Path

import mlflow
import pytest

from mlflow_hello_world import config, data, inference, registry, tracking


def test_predict_churn_records_plain_customer_inputs(tmp_path: Path) -> None:
    """The trace records the customers as plain records and keeps the three spans."""
    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"
    results = tracking.run_experiments(
        split=split,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="infer-test",
        cv_folds=3,
        seed=42,
    )
    registry.promote_models(results, model_name="churn-infer")

    _, preds = inference.run_sample_inference(model_name="churn-infer")

    assert len(preds) == len(inference.SAMPLE_CUSTOMERS)
    assert all(p in (0, 1) for p in preds)

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id() or "")
    assert trace is not None
    spans = {span.name: span for span in trace.data.spans}
    assert set(spans) == {"predict_churn", "prepare_features", "score_customers"}
    assert spans["predict_churn"].parent_id is None
    assert spans["predict_churn"].inputs == {"customers": inference.SAMPLE_CUSTOMERS}
    assert spans["predict_churn"].outputs == preds


def test_predict_churn_rejects_missing_feature_columns() -> None:
    """Missing feature columns fail fast with a clear ValueError."""
    with pytest.raises(ValueError, match="Missing feature columns"):
        inference.predict_churn([{"tenure_months": 12}], model=None)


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
