# MLflow Hello World

[![CI](https://github.com/simonerigoni/mlflow_hello_world/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/simonerigoni/mlflow_hello_world/actions/workflows/ci.yml?query=branch%3Amain) [![License](https://img.shields.io/github/license/simonerigoni/mlflow_hello_world)](LICENSE.md) [![Python](https://img.shields.io/badge/python-3.15-blue)](pyproject.toml) [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit) [![Renovate](https://img.shields.io/badge/renovate-enabled-brightgreen?logo=renovatebot)](https://renovatebot.com)

## Introduction

A simple [MLflow](https://mlflow.org/) 3 Hello World with fake customer churn data. It runs offline with a local SQLite database: no server, no Docker and no API key are needed. It is the MLflow sibling of [dagster_hello_world](https://github.com/simonerigoni/dagster_hello_world) and [dbt_hello_world](https://github.com/simonerigoni/dbt_hello_world).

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

The package lives in `src/mlflow_hello_world`, in the `src` layout:

```text
src/mlflow_hello_world
├── __main__.py   # the one command: tracking, registry and traced predictions
├── config.py     # settings, as constants, and the Windows-safe URI helpers
├── data.py       # generates, loads and splits data/customers_churn.csv
├── plots.py      # the confusion matrix and ROC curve pictures
├── tracking.py   # the SQLite tracking store, 5-fold CV and the five runs
├── registry.py   # registers the best two runs as @champion and @challenger
└── inference.py  # loads @champion and runs the traced predictions
```

## Data

Have a look at the `data` folder and its [DATA.md](data/DATA.md) file.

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

One command does everything. Run it from the root of the repository:

```bash
uv run python -m mlflow_hello_world
```

It works the same in PowerShell on Windows and in a Linux or macOS shell. At the end it prints the command that opens the MLflow UI.

Running the command a second time is safe: it reuses the `customer-churn` experiment, logs a fresh set of runs, registers new model versions, and updates `@champion` and `@challenger`.

### Opening the MLflow UI

Start the local MLflow UI against `temp/mlflow.db`, from the root of the repository:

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

Models are ranked by **5-fold stratified cross-validation F1 (`cv_f1`)** on the 375-row training set (tie-broken by `cv_roc_auc`). The 125-row held-out test set (`test_f1`, `test_roc_auc`) is used only to report how well the chosen model generalizes, never to choose it.

The screenshots come from a run of `uv run python -m mlflow_hello_world` followed by the MLflow UI.

The five runs of the `customer-churn` experiment, sorted by `cv_f1`:

![The five runs of the customer-churn experiment in MLflow](images/experiments.png)

The champion run `logreg-alpha-1.0` with its metrics and parameters:

![The champion run logreg-alpha-1.0 in MLflow](images/run-details.png)

The `customer-churn` registered model, with `@champion` on version 1 and `@challenger` on version 2:

![The customer-churn registered model in MLflow](images/model-registry.png)

The `predict_churn` trace with its `prepare_features` and `score_customers` spans:

![The predict_churn trace in MLflow](images/traces.png)

## List of activities

In the [TODO.md](TODO.md) file you can find the list of tasks and ongoing activities.

## Licensing and Acknowledgements

Have a look at [LICENSE.md](LICENSE.md).

## Outro

I hope this repository was interesting and thank you for taking the time to check it out. Let me know if you have any question and if you like the content that I create feel free to [buy me a coffee](https://www.buymeacoffee.com/simonerigoni).
