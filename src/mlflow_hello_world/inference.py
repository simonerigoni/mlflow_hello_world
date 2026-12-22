# Reloading the @champion model via pyfunc and running @mlflow.trace predictions
#
# python -m mlflow_hello_world.inference
"""Load models:/customer-churn@champion and run traced churn predictions."""

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from mlflow_hello_world import config, tracking  # noqa: E402

# Three representative customers spanning low, medium, and high churn risk.
SAMPLE_CUSTOMERS = pd.DataFrame(
    [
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
)


def load_champion_model(
    model_name: str = config.REGISTERED_MODEL_NAME,
    alias: str = config.CHAMPION_ALIAS,
) -> Any:
    """Load the registered model pointed to by `@alias` using MLflow's pyfunc flavor."""
    return mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")


@mlflow.trace(name="prepare_features")
def _prepare_features(customers_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and order feature columns before scoring."""
    missing = sorted(set(config.FEATURE_COLUMNS) - set(customers_df.columns))
    if missing:
        raise ValueError(f"Missing feature columns for inference: {missing}")
    return pd.DataFrame(customers_df[config.FEATURE_COLUMNS]).copy()


@mlflow.trace(name="score_customers")
def _score_customers(model: Any, features: pd.DataFrame) -> list[int]:
    """Run the loaded pyfunc model and return plain Python integer labels."""
    raw_predictions = model.predict(features)
    return [int(value) for value in raw_predictions]


@mlflow.trace(name="predict_churn")
def predict_churn(model: Any, customers_df: pd.DataFrame) -> list[int]:
    """Predict churn for a batch of customers, recording a parent-child MLflow trace."""
    features = _prepare_features(customers_df)
    return _score_customers(model, features)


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
    predictions = predict_churn(model, SAMPLE_CUSTOMERS)
    mlflow.flush_trace_async_logging()
    output = SAMPLE_CUSTOMERS.copy()
    output["predicted_churn"] = predictions
    return output, predictions


if __name__ == "__main__":
    results_df, _ = run_sample_inference(
        db_path=config.TRACKING_DB,
        artifacts_dir=config.ARTIFACTS_DIR,
    )
    print(results_df.to_string(index=False))
