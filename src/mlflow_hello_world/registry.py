# Model Registry promotion with @champion and @challenger aliases
#
# python -m mlflow_hello_world.registry
"""Keep @champion and @challenger in the MLflow Model Registry, replacing the champion
only when a new run has a strictly higher CV F1."""

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from mlflow_hello_world import config, tracking  # noqa: E402

# What promote_models did, printed by the pipeline.
FIRST_PROMOTION = "first promotion: registered the top two runs"
CHAMPION_REPLACED = "new champion: the best new run beat the previous champion"
CHAMPION_KEPT = "champion kept: no new run beat it, nothing registered"


@dataclass(frozen=True)
class RegisteredVersion:
    """A model version behind an alias, with the scores of the run that produced it."""

    version: int
    run_name: str
    cv_f1: float
    test_f1: float


@dataclass(frozen=True)
class PromotionResult:
    """What promote_models did and where @champion and @challenger point now."""

    model_name: str
    outcome: str
    champion: RegisteredVersion
    challenger: RegisteredVersion


def _register_and_tag(
    client: MlflowClient,
    result: tracking.RunResult,
    model_name: str,
    alias: str,
    validation_status: str,
) -> None:
    """Register one logged model, assign its alias, and attach governance metadata."""
    version = str(mlflow.register_model(model_uri=result.model_uri, name=model_name).version)
    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    client.update_model_version(
        name=model_name,
        version=version,
        description=(
            f"{result.run_name} ({result.model_family}) selected by cross-validation "
            f"(cv_f1={result.cv_f1:.3f}, test_f1={result.test_f1:.3f}, "
            f"test_roc_auc={result.test_roc_auc:.3f})."
        ),
    )
    client.set_model_version_tag(model_name, version, "validation_status", validation_status)
    client.set_model_version_tag(model_name, version, "selection_metric", "cv_f1")
    client.set_model_version_tag(model_name, version, "cv_f1", f"{result.cv_f1:.4f}")
    client.set_model_version_tag(model_name, version, "test_f1", f"{result.test_f1:.4f}")


def _aliased_version(client: MlflowClient, model_name: str, alias: str) -> RegisteredVersion:
    """Read the version behind an alias and the metrics of the run that produced it."""
    model_version = client.get_model_version_by_alias(model_name, alias)
    run = client.get_run(model_version.run_id or "")
    # The run's full-precision metric, not the 4-decimal tag: rounding could make an
    # identical model look better or worse than the champion.
    return RegisteredVersion(
        version=int(model_version.version),
        run_name=run.info.run_name or "",
        cv_f1=run.data.metrics["cv_f1"],
        test_f1=run.data.metrics["test_f1"],
    )


def _current_champion(client: MlflowClient, model_name: str) -> RegisteredVersion | None:
    """Return the current @champion, or None before the first promotion."""
    try:
        return _aliased_version(client, model_name, config.CHAMPION_ALIAS)
    except MlflowException:
        return None


def promote_models(
    results: list[tracking.RunResult],
    model_name: str = config.REGISTERED_MODEL_NAME,
) -> PromotionResult:
    """Update @champion and @challenger from the new runs, ranked by (cv_f1, cv_roc_auc).

    - No @champion yet: register the top two runs as @champion and @challenger.
    - Best new run has a strictly higher cv_f1: it becomes @champion and the previous
      champion becomes @challenger.
    - Otherwise: register nothing and leave the aliases and tags as they are.

    Selection uses training-set cross-validation only, so the held-out test score stays an
    unbiased estimate. Comparing cv_f1 across runs is only fair while the data and the folds
    stay the same.
    """
    if len(results) < 2:
        raise ValueError(
            f"Need at least 2 runs to assign @champion and @challenger, got {len(results)}"
        )

    ranked = sorted(results, key=lambda r: (r.cv_f1, r.cv_roc_auc), reverse=True)
    best = ranked[0]
    client = MlflowClient()
    champion = _current_champion(client, model_name)

    if champion is None:
        outcome = FIRST_PROMOTION
        _register_and_tag(client, best, model_name, config.CHAMPION_ALIAS, "approved")
        _register_and_tag(client, ranked[1], model_name, config.CHALLENGER_ALIAS, "candidate")
    elif best.cv_f1 > champion.cv_f1:
        outcome = CHAMPION_REPLACED
        _register_and_tag(client, best, model_name, config.CHAMPION_ALIAS, "approved")
        old = str(champion.version)
        client.set_registered_model_alias(model_name, config.CHALLENGER_ALIAS, old)
        client.set_model_version_tag(model_name, old, "validation_status", "candidate")
    else:
        outcome = CHAMPION_KEPT

    return PromotionResult(
        model_name=model_name,
        outcome=outcome,
        champion=_aliased_version(client, model_name, config.CHAMPION_ALIAS),
        challenger=_aliased_version(client, model_name, config.CHALLENGER_ALIAS),
    )


def describe_registered_model(
    model_name: str = config.REGISTERED_MODEL_NAME,
    db_path: Path = config.TRACKING_DB,
) -> str:
    """Return a human-readable summary of registered versions and aliases."""
    client = MlflowClient(tracking_uri=config.tracking_uri(db_path))
    try:
        model = client.get_registered_model(model_name)
    except MlflowException:
        return f"Model '{model_name}' is not registered yet."

    lines = [f"Registered model: {model.name}"]
    for alias, version in sorted(model.aliases.items()):
        lines.append(f"  @{alias} -> v{version}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe_registered_model())
