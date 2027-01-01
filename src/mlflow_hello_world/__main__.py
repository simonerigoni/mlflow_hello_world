# One command that does everything: load data, track 5 runs, promote @champion and @challenger,
# and run traced predictions with the @champion model
#
# python -m mlflow_hello_world
"""Single entry point for the mlflow_hello_world pipeline."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.exceptions import MlflowException  # noqa: E402

from mlflow_hello_world import config, data, inference, registry, tracking  # noqa: E402


def _alias_line(label: str, model_name: str, alias: str, entry: registry.RegisteredVersion) -> str:
    """One summary line for an alias, e.g. Champion: models:/customer-churn@champion (v1, ...)."""
    return (
        f"{label} models:/{model_name}@{alias} (v{entry.version}, {entry.run_name}, "
        f"cv_f1={entry.cv_f1:.3f}, test_f1={entry.test_f1:.3f})"
    )


def main(
    dataset_path: Path | None = None,
    db_path: Path | None = None,
    artifacts_dir: Path | None = None,
    cv_folds: int | None = None,
) -> int:
    """Run the full MLflow Hello World pipeline and return a POSIX exit code."""
    resolved_dataset = dataset_path or config.DATASET_CSV
    resolved_db = db_path or config.TRACKING_DB
    resolved_artifacts = artifacts_dir or config.ARTIFACTS_DIR
    resolved_folds = cv_folds or config.CV_FOLDS

    try:
        df = data.load_dataset(resolved_dataset)
        split = data.split_dataset(df)
        results = tracking.run_experiments(
            split=split,
            db_path=resolved_db,
            artifacts_dir=resolved_artifacts,
            cv_folds=resolved_folds,
            dataset_path=resolved_dataset,
        )
        promo = registry.promote_models(results)
        predictions_df, _ = inference.run_sample_inference(
            model_name=promo.model_name,
            alias=config.CHAMPION_ALIAS,
        )
    except (FileNotFoundError, ValueError, MlflowException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print()
    print("=== Experiment Results (ranked by 5-fold CV F1) ===")
    print(tracking.format_results_table(results))
    print()
    print("=== Model Registry ===")
    print(promo.outcome[0].upper() + promo.outcome[1:])
    print(_alias_line("Champion:  ", promo.model_name, config.CHAMPION_ALIAS, promo.champion))
    print(_alias_line("Challenger:", promo.model_name, config.CHALLENGER_ALIAS, promo.challenger))
    print()
    print("=== Traced @champion Sample Predictions ===")
    print(predictions_df.to_string(index=False))
    print()
    print("Open the MLflow UI with:")
    # Absolute URI so the command works from any folder; quoted so a path with spaces
    # stays one argument in PowerShell and bash.
    print(f'  uv run mlflow ui --backend-store-uri "{config.tracking_uri(resolved_db)}"')
    return 0


if __name__ == "__main__":
    tracking.quiet_harmless_warnings()
    raise SystemExit(main())
