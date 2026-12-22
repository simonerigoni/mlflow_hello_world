# Tests

Tests are implemented using `pytest` and coverage is tracked with `pytest-cov`. They need neither Docker, nor the network, nor any `.env` file: every test writes its SQLite database and MLflow artifacts into a temporary `tmp_path` folder.

## Running the tests

From the root of the repository, after `uv sync`:

- `uv run pytest`: all the tests
- `uv run pytest tests/test_tracking.py`: one test file
- `uv run pytest tests/test_main.py::test_main_runs_end_to_end_and_is_idempotent`: one test
- `uv run pre-commit run --all-files`: all the hooks, including pytest with coverage

## Test files

- `tests/test_config.py`: paths under `ROOT`, POSIX `sqlite:///` and `file://` URI formatting, and `python -m mlflow_hello_world.config`.
- `tests/test_data.py`: deterministic generation, schema and learnable churn signal, invalid row counts, CSV round-trip, missing file or column errors, stratified train/test split, committed `data/customers_churn.csv` consistency, and `python -m mlflow_hello_world.data`.
- `tests/test_plots.py`: confusion matrix and ROC curve PNG creation with valid PNG headers, and `python -m mlflow_hello_world.plots`.
- `tests/test_tracking.py`: explicit SQLite backend and `artifact_location` (no stray `./mlruns`), 5-fold CV and held-out test metrics across all 5 runs, plot artifacts, `skops` model reloadability, and `python -m mlflow_hello_world.tracking`.
- `tests/test_registry.py`: ranking by `cv_f1` rather than `test_f1`, `@champion` and `@challenger` aliases, validation tags, minimum run count check, idempotent repeated promotions, and `python -m mlflow_hello_world.registry`.
- `tests/test_inference.py`: `models:/...@champion` loading via `pyfunc`, binary predictions, `@mlflow.trace` recording verified via `mlflow.search_traces`, missing feature column error, and `python -m mlflow_hello_world.inference`.
- `tests/test_main.py`: full end-to-end pipeline, idempotency across two consecutive runs, exit code `1` on missing dataset, and `python -m mlflow_hello_world`.
