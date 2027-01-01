# Experiment tracking with a local SQLite backend and local artifact store
#
# python -m mlflow_hello_world.tracking
"""Configure MLflow tracking, train candidate churn models and log runs."""

import logging
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Disable MLflow usage telemetry by default before importing mlflow so local runs stay offline.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow import sklearn as mlflow_sklearn  # noqa: E402
from mlflow.data.pandas_dataset import from_pandas  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.base import BaseEstimator  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402

from mlflow_hello_world import config, data, plots  # noqa: E402

# MLflow 3 serializes scikit-learn models with skops by default; tree ensembles
# require explicitly trusting scikit-learn's internal Cython Tree node class.
TREE_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


@dataclass(frozen=True)
class CandidateModel:
    """One model configuration to evaluate and log as an MLflow run."""

    run_name: str
    estimator: BaseEstimator
    skops_trusted_types: list[str] | None = None


@dataclass(frozen=True)
class RunResult:
    """Key identifiers and evaluation metrics produced by a single MLflow run."""

    run_name: str
    model_family: str
    model_uri: str
    cv_f1: float
    cv_roc_auc: float
    test_f1: float
    test_roc_auc: float


class _OncePipWarning(logging.Filter):
    """Show MLflow's harmless missing-pip warning only once per process."""

    shown = False

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage().startswith("Failed to resolve installed pip version"):
            if self.shown:
                return False
            self.shown = True
        return True


PIP_WARNING_FILTER = _OncePipWarning()


def quiet_harmless_warnings() -> None:
    # The dataset has no missing values; the README explains this and the remaining warning.
    warnings.filterwarnings(
        "ignore", message=".*Inferred schema contains integer column", category=UserWarning
    )
    logging.getLogger("mlflow.utils.environment").addFilter(PIP_WARNING_FILTER)


def configure_tracking(
    db_path: Path = config.TRACKING_DB,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    experiment_name: str = config.EXPERIMENT_NAME,
) -> str:
    """Point MLflow at a local SQLite backend and explicit artifact folder.

    Creating the experiment with an explicit `artifact_location` prevents MLflow
    from writing a stray `./mlruns` directory in the current working directory.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    uri = config.tracking_uri(db_path)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=config.artifacts_uri(artifacts_dir),
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name)
    return experiment_id


def build_candidate_models(seed: int = config.RANDOM_SEED) -> list[CandidateModel]:
    """Return the five candidate classifiers compared in the experiment."""
    return [
        CandidateModel(
            run_name="logreg-alpha-1.0",
            estimator=LogisticRegression(alpha=1.0, max_iter=500),
        ),
        CandidateModel(
            run_name="logreg-alpha-0.1",
            estimator=LogisticRegression(alpha=0.1, max_iter=500),
        ),
        CandidateModel(
            run_name="rf-depth-4",
            estimator=RandomForestClassifier(n_estimators=100, max_depth=4, random_state=seed),
            skops_trusted_types=TREE_TRUSTED_TYPES,
        ),
        CandidateModel(
            run_name="rf-depth-8",
            estimator=RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed),
            skops_trusted_types=TREE_TRUSTED_TYPES,
        ),
        CandidateModel(
            run_name="gb-depth-3",
            estimator=GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed),
            skops_trusted_types=TREE_TRUSTED_TYPES,
        ),
    ]


def _evaluate_candidate(
    candidate: CandidateModel,
    split: data.DatasetSplit,
    training_dataset: Any,
    cv_folds: int,
    seed: int,
) -> RunResult:
    """Run CV on train, fit on full train, evaluate on test, and log everything to MLflow."""
    estimator: Any = candidate.estimator
    model_family = type(estimator).__name__

    # Select models on training-set CV only so the held-out test set remains unbiased.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_scores = cross_validate(
        estimator,
        split.X_train,
        split.y_train,
        cv=cv,
        scoring=["f1", "roc_auc"],
    )
    cv_f1 = float(cv_scores["test_f1"].mean())
    cv_roc_auc = float(cv_scores["test_roc_auc"].mean())

    with mlflow.start_run(run_name=candidate.run_name):
        mlflow.log_input(training_dataset, context="training")
        mlflow.set_tags(
            {
                "model_family": model_family,
                "dataset": "customers_churn_v1",
                "selection_strategy": f"{cv_folds}-fold-stratified-cv",
            }
        )
        mlflow.log_params(estimator.get_params())

        estimator.fit(split.X_train, split.y_train)
        y_pred = estimator.predict(split.X_test)
        y_prob = estimator.predict_proba(split.X_test)[:, 1]

        test_accuracy = float(accuracy_score(split.y_test, y_pred))
        test_precision = float(precision_score(split.y_test, y_pred, zero_division="warn"))
        test_recall = float(recall_score(split.y_test, y_pred, zero_division="warn"))
        test_f1 = float(f1_score(split.y_test, y_pred, zero_division="warn"))
        test_roc_auc = float(np.asarray(roc_auc_score(split.y_test, y_prob)).item())

        mlflow.log_metrics(
            {
                "cv_f1": cv_f1,
                "cv_roc_auc": cv_roc_auc,
                "test_accuracy": test_accuracy,
                "test_precision": test_precision,
                "test_recall": test_recall,
                "test_f1": test_f1,
                "test_roc_auc": test_roc_auc,
            }
        )

        with tempfile.TemporaryDirectory() as plot_dir:
            cm_path = plots.save_confusion_matrix(
                split.y_test, y_pred, Path(plot_dir) / "confusion_matrix.png"
            )
            roc_path = plots.save_roc_curve(
                split.y_test, y_prob, test_roc_auc, Path(plot_dir) / "roc_curve.png"
            )
            mlflow.log_artifact(str(cm_path), artifact_path="plots")
            mlflow.log_artifact(str(roc_path), artifact_path="plots")

        signature = infer_signature(split.X_train, estimator.predict(split.X_train))
        model_info = mlflow_sklearn.log_model(
            sk_model=estimator,
            name="model",
            signature=signature,
            input_example=split.X_train.head(3),
            skops_trusted_types=candidate.skops_trusted_types,
        )

        return RunResult(
            run_name=candidate.run_name,
            model_family=model_family,
            model_uri=model_info.model_uri,
            cv_f1=cv_f1,
            cv_roc_auc=cv_roc_auc,
            test_f1=test_f1,
            test_roc_auc=test_roc_auc,
        )


def run_experiments(
    split: data.DatasetSplit,
    db_path: Path = config.TRACKING_DB,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    experiment_name: str = config.EXPERIMENT_NAME,
    cv_folds: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
    dataset_path: Path = config.DATASET_CSV,
) -> list[RunResult]:
    """Configure tracking and log all five candidate model runs."""
    configure_tracking(
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        experiment_name=experiment_name,
    )
    # Store a relative path so the MLflow database does not contain local user folders.
    absolute_dataset_path = dataset_path.resolve()
    project_root = config.ROOT.resolve()
    if absolute_dataset_path.is_relative_to(project_root):
        source = absolute_dataset_path.relative_to(project_root).as_posix()
    else:
        source = absolute_dataset_path.name
    with warnings.catch_warnings():
        # MLflow registers the same local source twice; both registrations store this path.
        warnings.filterwarnings(
            "ignore", message="The specified dataset source can be interpreted in multiple ways"
        )
        training_dataset = from_pandas(
            split.train_df,
            source=source,
            targets=config.TARGET_COLUMN,
            name="customers_churn_train",
        )

    return [
        _evaluate_candidate(candidate, split, training_dataset, cv_folds, seed)
        for candidate in build_candidate_models(seed=seed)
    ]


def format_results_table(results: list[RunResult]) -> str:
    """Format run results as a plain-text table sorted by CV F1 descending."""
    ordered = sorted(results, key=lambda r: (r.cv_f1, r.cv_roc_auc), reverse=True)
    header = f"{'Run':<20} {'cv_f1':>8} {'cv_auc':>8} {'test_f1':>8} {'test_auc':>8}"
    lines = [header, "-" * len(header)]
    for r in ordered:
        lines.append(
            f"{r.run_name:<20} {r.cv_f1:>8.3f} {r.cv_roc_auc:>8.3f} "
            f"{r.test_f1:>8.3f} {r.test_roc_auc:>8.3f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    quiet_harmless_warnings()
    df = data.load_dataset(config.DATASET_CSV)
    dataset_split = data.split_dataset(df)
    run_results = run_experiments(dataset_split)
    print(format_results_table(run_results))
