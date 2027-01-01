# MLflow Hello World

[![CI](https://github.com/simonerigoni/mlflow_hello_world/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/simonerigoni/mlflow_hello_world/actions/workflows/ci.yml?query=branch%3Amain) [![License](https://img.shields.io/github/license/simonerigoni/mlflow_hello_world)](LICENSE.md) [![Python](https://img.shields.io/badge/python-3.15-blue)](pyproject.toml) [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit) [![Renovate](https://img.shields.io/badge/renovate-enabled-brightgreen?logo=renovatebot)](https://renovatebot.com)

## Introduction

A simple [MLflow](https://mlflow.org/) 3 Hello World with fake customer churn data. It runs offline with a local SQLite database: no server, no Docker and no API key are needed. It is the MLflow sibling of [dagster_hello_world](https://github.com/simonerigoni/dagster_hello_world), [dbt_hello_world](https://github.com/simonerigoni/dbt_hello_world) and [openmetadata_hello_world](https://github.com/simonerigoni/openmetadata_hello_world).

One command shows:

- **Tracking**: five `scikit-learn` runs with their dataset, parameters, metrics, plots and models.
- **Model Registry**: the best run by cross-validation as `@champion`, replaced only by a better one, and `@challenger`.
- **Tracing**: predictions of the `@champion` model recorded as a trace.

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
├── registry.py   # @champion and @challenger, replaced only by a better run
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

MLflow 3 sends anonymous usage telemetry by default. The Python modules of this project turn it off. For the `mlflow` command line, set `$env:MLFLOW_DISABLE_TELEMETRY = "true"` in PowerShell or `export MLFLOW_DISABLE_TELEMETRY=true` in bash.

## Code Quality

Code quality is maintained through automated checks and linting using pre-commit.

Pre-commit is a framework for managing and maintaining multi-language pre-commit hooks. A pre-commit hook is a script that runs before a commit operation in a version control system. This allows to shift left code quality checks and remediations. You can change the hooks by updating the file `.pre-commit-config.yaml`.

To trigger the pre-commit hooks without an actual commit you can run `pre-commit run --all-files -v`.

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

Running it again logs five new runs. A new run becomes `@champion` only if its `cv_f1` is strictly higher than the current champion's, and the old champion becomes `@challenger`; otherwise nothing is registered and the aliases stay where they are.

To see the champion change, open `src/mlflow_hello_world/tracking.py` and, in `build_candidate_models`, change the second candidate from `0.1` to `10.0` in both `run_name="logreg-alpha-0.1"` and `alpha=0.1`. Run the command again: `logreg-alpha-10.0` reaches `cv_f1=0.764`, beats `logreg-alpha-1.0` (`0.741`) and becomes `@champion` on a new version, while the old champion becomes `@challenger`. Undo the edit afterwards, for example with `git checkout -- src/mlflow_hello_world/tracking.py`.

### Opening the MLflow UI

Start the local MLflow UI against `temp/mlflow.db`, from the root of the repository:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///temp/mlflow.db
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000): the runs are under **Experiments**, the aliases under **Models** and the trace under the **Traces** tab of the experiment.

### Optional: local REST model serving

Serve `@champion` with the packages of this project (`--env-manager local`), in PowerShell on Windows:

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///temp/mlflow.db"
uv run mlflow models serve -m models:/customer-churn@champion -p 5001 --env-manager local
```

Then, in a second terminal:

```powershell
$body = '{"dataframe_records": [{"tenure_months": 3, "monthly_spend_eur": 35.0, "orders_last_90d": 1, "support_tickets": 8, "days_since_last_order": 150, "is_annual_plan": 0}]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5001/invocations -ContentType application/json -Body $body
```

The answer is the prediction `1`: this customer is likely to churn. On macOS or Linux use `export MLFLOW_TRACKING_URI=sqlite:///temp/mlflow.db` and send the same JSON with `curl`.

### Other useful commands

| Command | What it does |
| --- | --- |
| `uv run python -m mlflow_hello_world.config` | Prints all project constants and URIs |
| `uv run python -m mlflow_hello_world.data` | Regenerates `data/customers_churn.csv` and prints a preview |
| `uv run python -m mlflow_hello_world.plots` | Saves sample confusion matrix and ROC curve PNGs into `temp/` |
| `uv run python -m mlflow_hello_world.tracking` | Runs the 5 experiments and prints the CV / test metrics table |
| `uv run python -m mlflow_hello_world.registry` | Prints the `@champion` and `@challenger` aliases of `customer-churn` and the versions they point to |
| `uv run python -m mlflow_hello_world.inference` | Loads `@champion` and runs traced predictions on 3 sample customers |

### Troubleshooting

The Python modules show MLflow warnings and errors by default. To see all MLflow logs while troubleshooting, set `$env:MLFLOW_LOGGING_LEVEL = "INFO"` in PowerShell or `export MLFLOW_LOGGING_LEVEL=INFO` in bash before running the command.

The main command and the tracking command hide MLflow's repeated warning about integer columns in the model schema. The training data has no missing values; if a prediction request does have a missing value in an integer column, the served model rejects it.

These remaining messages are harmless:

- **`Failed to resolve installed pip version`**: uv environments do not include `pip` by default. MLflow shows this warning once and writes `pip` without a version into the saved model's `conda.yaml`. Serving with `--env-manager local`, as shown above, still works.
- **`Registered model 'customer-churn' already exists`**: MLflow prints this when it adds a second version to the same registered model, as it does for the first `@challenger` and for any later champion. The new version is still created.

### Clean up

To start again from scratch, stop the MLflow UI and the model server with `Ctrl+C`, then delete the `temp/` folder from the root of the repository. In PowerShell:

```powershell
Remove-Item -Recurse -Force temp
```

On macOS or Linux, run `rm -rf temp`. This removes all runs, registered models, traces and artifacts. The next run of `uv run python -m mlflow_hello_world` creates them again and registers the first `@champion` and `@challenger`. Use this to reset the results after the champion-change exercise too, after undoing the edit to `tracking.py`.

## Results

Models are chosen by 5-fold cross-validation F1 (`cv_f1`) on the 375 training rows. The 125 test rows (`test_f1`, `test_roc_auc`) only report how well the chosen model generalizes.

The table shows the output of the first run on the default data:

| Run | `cv_f1` | `cv_roc_auc` | `test_f1` | `test_roc_auc` |
| --- | ---: | ---: | ---: | ---: |
| `logreg-alpha-1.0` | 0.741 | 0.895 | 0.721 | 0.866 |
| `logreg-alpha-0.1` | 0.721 | 0.895 | 0.721 | 0.866 |
| `gb-depth-3` | 0.712 | 0.868 | 0.667 | 0.857 |
| `rf-depth-8` | 0.709 | 0.890 | 0.712 | 0.869 |
| `rf-depth-4` | 0.681 | 0.893 | 0.593 | 0.873 |

`logreg-alpha-1.0` becomes `@champion` because it has the highest `cv_f1` (0.741). `logreg-alpha-0.1` has the second highest `cv_f1` (0.721) and becomes `@challenger`. The two logistic regression models predict the test rows equally well in terms of `test_f1`, but the choice between them uses only cross-validation.

In the MLflow UI, open **Experiments** > `customer-churn` > **Training runs** to compare the metrics, and use **Columns** to show more of them. Open a run to see its parameters and dataset, and its **Artifacts** tab to see the `confusion_matrix.png` and `roc_curve.png` plots. Under **Models**, open `customer-churn` to see which versions have the `@champion` and `@challenger` aliases. In the experiment's **Traces** tab, open `predict_churn` to see the sample customers, the `prepare_features` and `score_customers` steps, and the predicted labels.

The screenshots come from a run of `uv run python -m mlflow_hello_world` followed by the MLflow UI.

The five runs of the `customer-churn` experiment, sorted by `cv_f1`, followed by the plot artifacts of the champion run:

![The five runs of the customer-churn experiment in MLflow and the champion's plots](images/experiments.png)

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
