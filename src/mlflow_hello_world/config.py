# Config
#
# python -m mlflow_hello_world.config
"""Shared constants and URI helpers for the mlflow_hello_world package.

None of these settings are secrets, so no .env file is needed. Ephemeral MLflow
storage (the SQLite backend and local artifact store) lives under temp/, which
is ignored by Git.
"""

from pathlib import Path

PROJECT_NAME = "mlflow_hello_world"

# Paths. The package lives in src/mlflow_hello_world, so the repo root is two levels up.
ROOT = Path(__file__).resolve().parents[2]
DATA_FOLDER = ROOT / "data"
DATASET_CSV = DATA_FOLDER / "customers_churn.csv"
TEMP_FOLDER = ROOT / "temp"
TRACKING_DB = TEMP_FOLDER / "mlflow.db"
ARTIFACTS_DIR = TEMP_FOLDER / "mlartifacts"
IMAGES = ROOT / "images"

# MLflow experiment and Model Registry identifiers.
EXPERIMENT_NAME = "customer-churn"
REGISTERED_MODEL_NAME = "customer-churn"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

# Synthetic dataset and evaluation settings.
RANDOM_SEED = 42
DATASET_ROWS = 500
TEST_SIZE = 0.25
CV_FOLDS = 5

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_spend_eur",
    "orders_last_90d",
    "support_tickets",
    "days_since_last_order",
    "is_annual_plan",
]
TARGET_COLUMN = "churned"

# Port used in the optional `mlflow models serve` example in the README.
SERVING_PORT = 5001


def tracking_uri(db_path: Path = TRACKING_DB) -> str:
    """Build a Windows- and Linux-safe SQLAlchemy SQLite tracking URI.

    Using `as_posix()` yields `sqlite:///C:/.../mlflow.db` on Windows (3 slashes)
    and `sqlite:////.../mlflow.db` on Linux (4 slashes), both valid for SQLAlchemy.
    """
    return f"sqlite:///{db_path.resolve().as_posix()}"


def artifacts_uri(artifacts_dir: Path = ARTIFACTS_DIR) -> str:
    """Build a file:// URI for the local MLflow artifact store."""
    return artifacts_dir.resolve().as_uri()


if __name__ == "__main__":
    print(f"{PROJECT_NAME = }")
    print(f"{ROOT = }")
    print(f"{DATA_FOLDER = }")
    print(f"{DATASET_CSV = }")
    print(f"{TEMP_FOLDER = }")
    print(f"{TRACKING_DB = }")
    print(f"{ARTIFACTS_DIR = }")
    print(f"{IMAGES = }")
    print(f"{EXPERIMENT_NAME = }")
    print(f"{REGISTERED_MODEL_NAME = }")
    print(f"{CHAMPION_ALIAS = }")
    print(f"{CHALLENGER_ALIAS = }")
    print(f"{RANDOM_SEED = }")
    print(f"{DATASET_ROWS = }")
    print(f"{TEST_SIZE = }")
    print(f"{CV_FOLDS = }")
    print(f"{FEATURE_COLUMNS = }")
    print(f"{TARGET_COLUMN = }")
    print(f"{SERVING_PORT = }")
    print(f"{tracking_uri() = }")
    print(f"{artifacts_uri() = }")
