# Model Registry promotion with @champion and @challenger aliases
#
# python -m mlflow_hello_world.registry
"""Promote the top two runs (by CV F1) into the MLflow Model Registry."""

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from mlflow_hello_world import config, tracking  # noqa: E402


@dataclass(frozen=True)
class PromotionResult:
    """Summary of the registered @champion and @challenger model versions."""

    model_name: str
    champion: tracking.RunResult
    champion_version: int
    challenger: tracking.RunResult
    challenger_version: int


def _register_and_tag(
    client: MlflowClient,
    result: tracking.RunResult,
    model_name: str,
    alias: str,
    validation_status: str,
) -> int:
    """Register one logged model, assign its alias, and attach governance metadata."""
    registered = mlflow.register_model(model_uri=result.model_uri, name=model_name)
    version = int(registered.version)
    version_str = str(version)

    client.set_registered_model_alias(name=model_name, alias=alias, version=version_str)
    client.update_model_version(
        name=model_name,
        version=version_str,
        description=(
            f"{result.run_name} ({result.model_family}) selected by cross-validation "
            f"(cv_f1={result.cv_f1:.3f}, test_f1={result.test_f1:.3f}, "
            f"test_roc_auc={result.test_roc_auc:.3f})."
        ),
    )
    client.set_model_version_tag(model_name, version_str, "validation_status", validation_status)
    client.set_model_version_tag(model_name, version_str, "selection_metric", "cv_f1")
    client.set_model_version_tag(model_name, version_str, "cv_f1", f"{result.cv_f1:.4f}")
    client.set_model_version_tag(model_name, version_str, "test_f1", f"{result.test_f1:.4f}")
    return version


def promote_models(
    results: list[tracking.RunResult],
    model_name: str = config.REGISTERED_MODEL_NAME,
) -> PromotionResult:
    """Register the top two runs ranked by (cv_f1, cv_roc_auc) and assign aliases.

    Selection strictly uses training-set cross-validation metrics so the held-out
    test score remains an unbiased estimate of generalization performance.
    """
    if len(results) < 2:
        raise ValueError(
            f"Need at least 2 runs to assign @champion and @challenger, got {len(results)}"
        )

    ranked = sorted(results, key=lambda r: (r.cv_f1, r.cv_roc_auc), reverse=True)
    champion_run, challenger_run = ranked[0], ranked[1]

    client = MlflowClient()
    champion_version = _register_and_tag(
        client=client,
        result=champion_run,
        model_name=model_name,
        alias=config.CHAMPION_ALIAS,
        validation_status="approved",
    )
    challenger_version = _register_and_tag(
        client=client,
        result=challenger_run,
        model_name=model_name,
        alias=config.CHALLENGER_ALIAS,
        validation_status="candidate",
    )

    return PromotionResult(
        model_name=model_name,
        champion=champion_run,
        champion_version=champion_version,
        challenger=challenger_run,
        challenger_version=challenger_version,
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
