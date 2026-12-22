# Synthetic e-commerce customer churn dataset
#
# python -m mlflow_hello_world.data
"""Generate, save, load and split the offline customer churn dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mlflow_hello_world import config


@dataclass(frozen=True)
class DatasetSplit:
    """Stratified train/test split keeping full frames for MLflow dataset logging."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def generate_churn_dataset(
    n_rows: int = config.DATASET_ROWS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a deterministic synthetic e-commerce customer churn dataset.

    Churn probabilities combine linear terms (support tickets, inactivity, tenure,
    annual plan) with a non-linear interaction (many tickets AND long inactivity)
    plus mild noise so both linear and tree-based models learn meaningful signal.
    """
    if n_rows < 20:
        raise ValueError(f"n_rows must be at least 20 for stratified splitting, got {n_rows}")

    rng = np.random.default_rng(seed)

    customer_id = np.arange(1, n_rows + 1, dtype=int)
    tenure_months = rng.integers(1, 61, size=n_rows)
    monthly_spend_eur = np.round(rng.uniform(10.0, 300.0, size=n_rows), 2)
    orders_last_90d = rng.integers(0, 26, size=n_rows)
    support_tickets = rng.integers(0, 11, size=n_rows)
    days_since_last_order = rng.integers(0, 181, size=n_rows)
    is_annual_plan = rng.binomial(1, 0.4, size=n_rows)

    # Non-linear log-odds so tree models and linear models both find real signal
    # while leaving room for meaningful performance differences between families.
    high_risk_combo = ((support_tickets >= 5) & (days_since_last_order >= 90)).astype(float)
    low_engagement = ((orders_last_90d <= 2) & (tenure_months <= 12)).astype(float)
    log_odds = (
        -2.3
        + 0.35 * support_tickets
        + 0.018 * days_since_last_order
        - 0.045 * tenure_months
        - 0.08 * orders_last_90d
        - 0.004 * monthly_spend_eur
        - 1.0 * is_annual_plan
        + 2.4 * high_risk_combo
        + 1.3 * low_engagement
        + rng.normal(0.0, 0.75, size=n_rows)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-log_odds))
    churned = (rng.uniform(0.0, 1.0, size=n_rows) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_spend_eur": monthly_spend_eur,
            "orders_last_90d": orders_last_90d,
            "support_tickets": support_tickets,
            "days_since_last_order": days_since_last_order,
            "is_annual_plan": is_annual_plan,
            "churned": churned,
        }
    )


def save_dataset(df: pd.DataFrame, path: Path = config.DATASET_CSV) -> Path:
    """Write the dataset to CSV, creating parent folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(path: Path = config.DATASET_CSV) -> pd.DataFrame:
    """Load the churn CSV and validate that every required column is present."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `uv run python -m mlflow_hello_world.data` "
            "to regenerate it."
        )

    df = pd.read_csv(path)
    required = {*config.FEATURE_COLUMNS, config.TARGET_COLUMN}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty")
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> DatasetSplit:
    """Split the dataset into stratified training and test sets."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[config.TARGET_COLUMN],
    )
    train_frame = pd.DataFrame(train_df).reset_index(drop=True)
    test_frame = pd.DataFrame(test_df).reset_index(drop=True)

    return DatasetSplit(
        train_df=train_frame,
        test_df=test_frame,
        X_train=pd.DataFrame(train_frame[config.FEATURE_COLUMNS]).copy(),
        y_train=pd.Series(train_frame[config.TARGET_COLUMN]).copy(),
        X_test=pd.DataFrame(test_frame[config.FEATURE_COLUMNS]).copy(),
        y_test=pd.Series(test_frame[config.TARGET_COLUMN]).copy(),
    )


if __name__ == "__main__":
    dataset = generate_churn_dataset()
    output_path = save_dataset(dataset, config.DATASET_CSV)
    churn_rate = float(dataset[config.TARGET_COLUMN].to_numpy().mean())
    print(f"Saved {len(dataset)} rows to {output_path} (churn rate: {churn_rate:.1%})")
    print(dataset.head().to_string(index=False))
