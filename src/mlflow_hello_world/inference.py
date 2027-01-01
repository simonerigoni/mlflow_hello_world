# Reloading the @champion model via pyfunc and running @mlflow.trace predictions
#
# python -m mlflow_hello_world.inference
"""Load models:/customer-churn@champion and run traced churn predictions."""

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from mlflow_hello_world import config, tracking  # noqa: E402

# Three representative customers spanning low, medium, and high churn risk.
# Plain records (not a DataFrame) so the trace shows them in full and readable.
SAMPLE_CUSTOMERS: list[dict[str, float | int]] = [
    {
        "tenure_months": 48,
        "monthly_spend_eur": 190.0,
        "orders_last_90d": 14,
        "support_tickets": 0,
        "days_since_last_order": 7,
        "is_annual_plan": 1,
    },
    {
        "tenure_months": 14,
        "monthly_spend_eur": 95.0,
        "orders_last_90d": 4,
        "support_tickets": 3,
        "days_since_last_order": 65,
        "is_annual_plan": 0,
    },
    {
        "tenure_months": 3,
        "monthly_spend_eur": 35.0,
        "orders_last_90d": 1,
        "support_tickets": 8,
        "days_since_last_order": 150,
        "is_annual_plan": 0,
    },
]


def load_champion_model(
    model_name: str = config.REGISTERED_MODEL_NAME,
    alias: str = config.CHAMPION_ALIAS,
) -> Any:
    """Load the registered model pointed to by `@alias` using MLflow's pyfunc flavor."""
    return mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")


@mlflow.trace(name="prepare_features")
def _prepare_features(customers: list[dict[str, float | int]]) -> pd.DataFrame:
    """Validate the records and put the feature columns in training order."""
    customers_df = pd.DataFrame(customers)
    missing = sorted(set(config.FEATURE_COLUMNS) - set(customers_df.columns))
    if missing:
        raise ValueError(f"Missing feature columns for inference: {missing}")
    return pd.DataFrame(customers_df[config.FEATURE_COLUMNS])


def _score_customers(model: Any, features: pd.DataFrame) -> list[int]:
    """Run the loaded pyfunc model and return plain Python integer labels."""
    # A plain span, not @mlflow.trace, so the trace does not record the model object
    # (its repr is a local path); the inputs are the feature rows as records.
    with mlflow.start_span(name="score_customers") as span:
        span.set_inputs({"features": features.to_dict(orient="records")})
        predictions = [int(value) for value in model.predict(features)]
        span.set_outputs(predictions)
    return predictions


def predict_churn(customers: list[dict[str, float | int]], model: Any) -> list[int]:
    """Predict churn for customer records, recording a parent-child MLflow trace."""
    # Same reason as above: record only the customers, never the model.
    with mlflow.start_span(name="predict_churn") as span:
        span.set_inputs({"customers": customers})
        predictions = _score_customers(model, _prepare_features(customers))
        span.set_outputs(predictions)
    return predictions


def run_sample_inference(
    model_name: str = config.REGISTERED_MODEL_NAME,
    alias: str = config.CHAMPION_ALIAS,
    db_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Load `@champion` and run traced predictions on `SAMPLE_CUSTOMERS`."""
    if db_path is not None and artifacts_dir is not None:
        tracking.configure_tracking(db_path=db_path, artifacts_dir=artifacts_dir)
    model = load_champion_model(model_name=model_name, alias=alias)
    predictions = predict_churn(SAMPLE_CUSTOMERS, model)
    mlflow.flush_trace_async_logging()
    output = pd.DataFrame(SAMPLE_CUSTOMERS)
    output["predicted_churn"] = predictions
    return output, predictions


if __name__ == "__main__":
    results_df, _ = run_sample_inference(
        db_path=config.TRACKING_DB,
        artifacts_dir=config.ARTIFACTS_DIR,
    )
    print(results_df.to_string(index=False))
