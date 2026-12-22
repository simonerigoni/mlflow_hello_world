# mlflow_hello_world

MLflow Hello World

## Introduction

This is a small Hello World project for [MLflow](https://mlflow.org/) 3. It runs completely offline with a local SQLite backend, no Docker and no API keys.

With one command (`uv run python -m mlflow_hello_world`), the project:

1. Loads a synthetic e-commerce customer churn dataset (`data/customers_churn.csv`, 500 rows, fixed seed).
2. Trains and compares five `scikit-learn` classifiers using **5-fold stratified cross-validation** on the training set for model selection, and evaluates each model on a held-out test set for unbiased reporting.
3. Logs the training dataset, parameters, cross-validation and test metrics, tags, matplotlib plots (confusion matrix and ROC curve), and `skops`-serialized models with signatures and input examples to `temp/mlflow.db` and `temp/mlartifacts/`.
4. Registers the top two models (ranked by `cv_f1`, tie-broken by `cv_roc_auc`) in the MLflow Model Registry under `customer-churn` with the `@champion` and `@challenger` aliases, tags and descriptions.
5. Reloads `models:/customer-churn@champion` through `mlflow.pyfunc.load_model` and runs a `@mlflow.trace`-decorated inference function on three sample customers, so the MLflow UI **Traces** tab is populated too.

## Software and Libraries

This project uses Python 3.15 and the most important packages are:

- [uv](https://docs.astral.sh/uv/)
- [MLflow](https://mlflow.org/)
- [scikit-learn](https://scikit-learn.org/)
- [pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [matplotlib](https://matplotlib.org/)

## Project structure

```text
mlflow_hello_world/
├── data/
│   ├── DATA.md
│   └── customers_churn.csv          # Committed synthetic dataset (seed 42, 500 rows)
├── docs/
│   └── superpowers/                 # Design spec and implementation plan
├── src/mlflow_hello_world/
│   ├── __init__.py
│   ├── __main__.py                  # Single command that runs the full pipeline
│   ├── config.py                    # Project constants and Windows-safe URI helpers
│   ├── data.py                      # Synthetic dataset generator, loader and split
│   ├── inference.py                 # Loads @champion via pyfunc with @mlflow.trace
│   ├── plots.py                     # Confusion matrix and ROC curve PNG helpers
│   ├── registry.py                  # Promotes @champion and @challenger by CV F1
│   └── tracking.py                  # SQLite backend setup, 5-fold CV and run logging
├── tests/
│   ├── COVERAGE.md
│   ├── TESTS.md
│   └── test_*.py
├── pyproject.toml
├── TODO.md
└── README.md
```

## Data

See [data/DATA.md](data/DATA.md) for the schema of `data/customers_churn.csv` and how to regenerate it. All rows are fake and generated deterministically with seed `42`, so every run is reproducible and offline.

## Local configuration

To set up a local environment and install all dependencies, run `uv sync` from the project folder.

The settings are constants in `src/mlflow_hello_world/config.py`. None of them is a secret, so the project needs no `.env` file.

| Constant | What it is | Value |
| --- | --- | --- |
| `DATASET_CSV` | Synthetic customer churn CSV | `data/customers_churn.csv` |
| `TRACKING_DB` | Local SQLite backend store, ignored by Git | `temp/mlflow.db` |
| `ARTIFACTS_DIR` | Local artifact store, ignored by Git | `temp/mlartifacts` |
| `EXPERIMENT_NAME` | MLflow experiment name | `customer-churn` |
| `REGISTERED_MODEL_NAME` | Model Registry name | `customer-churn` |
| `CHAMPION_ALIAS` / `CHALLENGER_ALIAS` | Model Registry aliases | `champion` / `challenger` |
| `CV_FOLDS` | Stratified CV folds on the training set | `5` |

### Usage telemetry

MLflow 3 enables anonymous usage telemetry by default. The Python modules in this repo set `MLFLOW_DISABLE_TELEMETRY=true` automatically before importing `mlflow`. When calling the `mlflow` CLI directly (such as `mlflow ui` or `mlflow models serve`), you can also disable it in your shell:

- **Windows PowerShell:** `$env:MLFLOW_DISABLE_TELEMETRY = "true"`
- **bash / zsh:** `export MLFLOW_DISABLE_TELEMETRY=true`

## Code Quality

Code quality is maintained through automated checks and linting using pre-commit. You can change the hooks in `.pre-commit-config.yaml`.

To trigger the pre-commit hooks without an actual commit you can run `uv run pre-commit run --all-files -v`.

It is also possible to run manually the individual tools:

- `uv run ruff check --fix`
- `uv run ruff format .`
- `uv run pyright .`

## Testing

Tests are implemented using `pytest` and coverage is tracked with `pytest-cov`. See [tests/TESTS.md](tests/TESTS.md) for how to run them and what each test file covers; the coverage report is in [tests/COVERAGE.md](tests/COVERAGE.md).

## Running the code

Run the whole pipeline with one command (works identically in Windows PowerShell and bash):

```powershell
uv run python -m mlflow_hello_world
```

Running the command a second time is safe: it reuses the `customer-churn` experiment, logs a fresh set of runs, registers new model versions, and updates `@champion` and `@challenger`.

### Opening the MLflow UI

Start the local MLflow UI against `temp/mlflow.db`:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///temp/mlflow.db
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser to inspect:

- **Experiments -> `customer-churn`:** compare the five runs by `cv_f1`, `cv_roc_auc`, and held-out `test_*` metrics, and inspect each run's logged dataset, parameters, and `plots/` artifacts (`confusion_matrix.png`, `roc_curve.png`).
- **Models -> `customer-churn`:** inspect the registered versions, `@champion` and `@challenger` aliases, descriptions, and validation tags.
- **Experiments -> `customer-churn` -> Traces:** inspect the `predict_churn` trace and its `prepare_features` and `score_customers` child spans.

### Optional: local REST model serving

You can serve the `@champion` model locally without `conda` or `virtualenv` by passing `--env-manager local`:

In **Windows PowerShell** (terminal 1):

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///temp/mlflow.db"
uv run mlflow models serve -m models:/customer-churn@champion -p 5001 --env-manager local
```

In **Windows PowerShell** (terminal 2):

```powershell
$payload = @{
    dataframe_records = @(
        @{
            tenure_months         = 48
            monthly_spend_eur     = 190.0
            orders_last_90d       = 14
            support_tickets       = 0
            days_since_last_order = 7
            is_annual_plan        = 1
        },
        @{
            tenure_months         = 3
            monthly_spend_eur     = 35.0
            orders_last_90d       = 1
            support_tickets       = 8
            days_since_last_order = 150
            is_annual_plan        = 0
        }
    )
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5001/invocations" -ContentType "application/json" -Body $payload
```

Or in **bash / zsh**:

```bash
MLFLOW_TRACKING_URI=sqlite:///temp/mlflow.db uv run mlflow models serve -m models:/customer-churn@champion -p 5001 --env-manager local
```

```bash
curl -sS -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records":[{"tenure_months":48,"monthly_spend_eur":190.0,"orders_last_90d":14,"support_tickets":0,"days_since_last_order":7,"is_annual_plan":1},{"tenure_months":3,"monthly_spend_eur":35.0,"orders_last_90d":1,"support_tickets":8,"days_since_last_order":150,"is_annual_plan":0}]}'
```

### Other useful commands

| Command | What it does |
| --- | --- |
| `uv run python -m mlflow_hello_world.config` | Prints all project constants and URIs |
| `uv run python -m mlflow_hello_world.data` | Regenerates `data/customers_churn.csv` and prints a preview |
| `uv run python -m mlflow_hello_world.plots` | Saves sample confusion matrix and ROC curve PNGs into `temp/` |
| `uv run python -m mlflow_hello_world.tracking` | Runs the 5 experiments and prints the CV / test metrics table |
| `uv run python -m mlflow_hello_world.registry` | Prints the registered versions and aliases of `customer-churn` |
| `uv run python -m mlflow_hello_world.inference` | Loads `@champion` and runs traced predictions on 3 sample customers |

## Results

Models are ranked by **5-fold stratified cross-validation F1 (`cv_f1`)** on the 375-row training set (tie-broken by `cv_roc_auc`), while the 125-row held-out test set (`test_f1`, `test_roc_auc`) is used only for final unbiased reporting—never for model selection.

On the committed `data/customers_churn.csv` (seed `42`), all five models learn clear churn signal (`ROC-AUC ~0.85–0.90`), with the top two promoted to `@champion` and `@challenger` in the local Model Registry and reloaded via `mlflow.pyfunc.load_model` for traced inference.

## List of activities

In the [TODO.md](TODO.md) file you can find the list of tasks and ongoing activities.

## Licensing and Acknowledgements

Have a look at [LICENSE.md](LICENSE.md).

## Outro

I hope this repository was interesting and thank you for taking the time to check it out. Let me know if you have any question and if you like the content that I create feel free to [buy me a coffee](https://www.buymeacoffee.com/simonerigoni).
