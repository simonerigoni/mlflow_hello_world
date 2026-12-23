"""Integration tests of Model Registry champion/challenger promotion."""

import dataclasses
import runpy
from pathlib import Path

import pytest
from mlflow import MlflowClient

from mlflow_hello_world import config, data, registry, tracking

MODEL = "churn-reg-test"


def _logged_runs(tmp_path: Path) -> list[tracking.RunResult]:
    """Log the five candidate runs into a temporary tracking store."""
    df = data.generate_churn_dataset(n_rows=120, seed=42)
    split = data.split_dataset(df, test_size=0.25, seed=42)
    return tracking.run_experiments(
        split=split,
        db_path=tmp_path / "mlflow.db",
        artifacts_dir=tmp_path / "mlartifacts",
        experiment_name="reg-test",
        cv_folds=3,
        seed=42,
    )


def _client(tmp_path: Path) -> MlflowClient:
    return MlflowClient(tracking_uri=config.tracking_uri(tmp_path / "mlflow.db"))


def _version_count(tmp_path: Path) -> int:
    return len(_client(tmp_path).search_model_versions(f"name='{MODEL}'"))


def _alias_version(tmp_path: Path, alias: str) -> int:
    return int(_client(tmp_path).get_model_version_by_alias(MODEL, alias).version)


def _best(results: list[tracking.RunResult]) -> tracking.RunResult:
    return max(results, key=lambda r: (r.cv_f1, r.cv_roc_auc))


def test_first_promotion_ranks_by_cv_not_test_and_sets_aliases(tmp_path: Path) -> None:
    """With no @champion yet, the top two runs by cv_f1 (not test_f1) are registered."""
    results = _logged_runs(tmp_path)
    first, second = results[0], results[1]
    # test_f1 disagrees with cv_f1 to prove that selection uses CV only.
    tweaked = [
        dataclasses.replace(first, cv_f1=0.91, cv_roc_auc=0.92, test_f1=0.60),
        dataclasses.replace(second, cv_f1=0.85, cv_roc_auc=0.88, test_f1=0.99),
    ]

    promo = registry.promote_models(tweaked, model_name=MODEL)

    assert promo.outcome == registry.FIRST_PROMOTION
    assert promo.champion.run_name == first.run_name
    assert promo.challenger.run_name == second.run_name
    assert (promo.champion.version, promo.challenger.version) == (1, 2)

    client = _client(tmp_path)
    champ_mv = client.get_model_version_by_alias(MODEL, config.CHAMPION_ALIAS)
    chall_mv = client.get_model_version_by_alias(MODEL, config.CHALLENGER_ALIAS)
    assert int(champ_mv.version) == 1
    assert int(chall_mv.version) == 2
    assert champ_mv.tags["validation_status"] == "approved"
    assert champ_mv.tags["selection_metric"] == "cv_f1"
    assert chall_mv.tags["validation_status"] == "candidate"
    assert "cross-validation" in (champ_mv.description or "")


def test_promote_models_requires_at_least_two_runs() -> None:
    """Promoting fewer than two runs raises ValueError."""
    with pytest.raises(ValueError, match="at least 2"):
        registry.promote_models([])


def test_identical_second_run_registers_nothing(tmp_path: Path) -> None:
    """The same runs again do not beat @champion: no new versions, aliases stay."""
    results = _logged_runs(tmp_path)
    registry.promote_models(results, model_name=MODEL)

    promo = registry.promote_models(results, model_name=MODEL)

    assert promo.outcome == registry.CHAMPION_KEPT
    assert _version_count(tmp_path) == 2
    assert (promo.champion.version, promo.challenger.version) == (1, 2)
    assert _alias_version(tmp_path, config.CHAMPION_ALIAS) == 1
    assert _alias_version(tmp_path, config.CHALLENGER_ALIAS) == 2
    # The kept champion is described from its own earlier run.
    assert promo.champion.run_name == _best(results).run_name
    assert promo.champion.cv_f1 == pytest.approx(_best(results).cv_f1)


def test_worse_run_keeps_champion(tmp_path: Path) -> None:
    """A best new run with lower cv_f1 registers nothing."""
    results = _logged_runs(tmp_path)
    registry.promote_models(results, model_name=MODEL)
    worse = [dataclasses.replace(r, cv_f1=r.cv_f1 - 0.2) for r in results]

    promo = registry.promote_models(worse, model_name=MODEL)

    assert promo.outcome == registry.CHAMPION_KEPT
    assert _version_count(tmp_path) == 2


def test_better_run_replaces_champion_and_demotes_old_one(tmp_path: Path) -> None:
    """A strictly better run becomes @champion and the old champion becomes @challenger."""
    results = _logged_runs(tmp_path)
    registry.promote_models(results, model_name=MODEL)
    best = _best(results)
    # A tiny gain must still count: the comparison uses the full-precision metric.
    better = dataclasses.replace(best, cv_f1=best.cv_f1 + 1e-6)

    promo = registry.promote_models([better, *results], model_name=MODEL)

    assert promo.outcome == registry.CHAMPION_REPLACED
    assert _version_count(tmp_path) == 3
    assert (promo.champion.version, promo.challenger.version) == (3, 1)
    assert _alias_version(tmp_path, config.CHAMPION_ALIAS) == 3
    assert _alias_version(tmp_path, config.CHALLENGER_ALIAS) == 1
    client = _client(tmp_path)
    assert client.get_model_version(MODEL, "3").tags["validation_status"] == "approved"
    assert client.get_model_version(MODEL, "1").tags["validation_status"] == "candidate"


def test_module_main_lists_registered_versions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m mlflow_hello_world.registry prints aliases when a model exists."""
    monkeypatch.setattr(config, "TRACKING_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "mlartifacts")
    registry.promote_models(_logged_runs(tmp_path))

    runpy.run_module("mlflow_hello_world.registry", run_name="__main__")
    out = capsys.readouterr().out
    assert config.REGISTERED_MODEL_NAME in out
    assert config.CHAMPION_ALIAS in out
