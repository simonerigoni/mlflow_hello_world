"""Integration tests of Model Registry champion/challenger promotion."""

import runpy
from pathlib import Path

import pytest
from mlflow import MlflowClient

from mlflow_hello_world import config, data, registry, tracking


def test_promote_models_ranks_by_cv_not_test_and_sets_aliases(tmp_path: Path) -> None:
    """Promotion picks @champion and @challenger by cv_f1 (not test_f1) and sets tags."""
    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"

    results = tracking.run_experiments(
        split=split,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="reg-test",
        cv_folds=3,
        seed=42,
    )

    # Craft a case where test_f1 disagrees with cv_f1 to prove selection uses CV only.
    first, second = results[0], results[1]
    tweaked = [
        tracking.RunResult(
            **{**first.__dict__, "cv_f1": 0.91, "cv_roc_auc": 0.92, "test_f1": 0.60}
        ),
        tracking.RunResult(
            **{**second.__dict__, "cv_f1": 0.85, "cv_roc_auc": 0.88, "test_f1": 0.99}
        ),
    ]

    promo = registry.promote_models(tweaked, model_name="churn-reg-test")

    assert promo.champion.run_id == first.run_id
    assert promo.challenger.run_id == second.run_id

    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    champ_mv = client.get_model_version_by_alias("churn-reg-test", config.CHAMPION_ALIAS)
    chall_mv = client.get_model_version_by_alias("churn-reg-test", config.CHALLENGER_ALIAS)
    assert champ_mv.version == promo.champion_version
    assert chall_mv.version == promo.challenger_version
    assert champ_mv.tags["validation_status"] == "approved"
    assert champ_mv.tags["selection_metric"] == "cv_f1"
    assert chall_mv.tags["validation_status"] == "candidate"
    assert "cross-validation" in (champ_mv.description or "")


def test_promote_models_requires_at_least_two_runs() -> None:
    """Promoting fewer than two runs raises ValueError."""
    with pytest.raises(ValueError, match="at least 2"):
        registry.promote_models([])


def test_promote_models_is_idempotent_across_repeated_runs(tmp_path: Path) -> None:
    """Promoting a second time creates new versions and cleanly moves aliases."""
    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    db_path = tmp_path / "mlflow.db"
    artifacts_dir = tmp_path / "mlartifacts"

    results = tracking.run_experiments(
        split=split,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name="reg-idem",
        cv_folds=3,
        seed=42,
    )

    first_promo = registry.promote_models(results, model_name="churn-idem")
    second_promo = registry.promote_models(results, model_name="churn-idem")

    assert int(second_promo.champion_version) > int(first_promo.champion_version)
    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    champ_mv = client.get_model_version_by_alias("churn-idem", config.CHAMPION_ALIAS)
    assert champ_mv.version == second_promo.champion_version


def test_module_main_lists_registered_versions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.registry prints aliases when a model exists."""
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

    runpy.run_module("mlflow_hello_world.registry", run_name="__main__")
    out = capsys.readouterr().out
    assert config.REGISTERED_MODEL_NAME in out
    assert config.CHAMPION_ALIAS in out
