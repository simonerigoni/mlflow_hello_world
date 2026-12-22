# MLflow Hello World — Design Specification

**Date:** 2026-12-22
**Repository:** `https://github.com/simonerigoni/mlflow_hello_world`
**Branch:** `feat/mlflow-hello-world`
**Status:** Approved by Simone Rigoni (2026-12-22)

---

## 1. Goal & Scope

Build a clean, self-contained, offline **MLflow Hello World** project in the same style as `openmetadata_hello_world`, `dagster_hello_world`, and `dbt_hello_world`. A single command (`uv run python -m mlflow_hello_world`) runs an end-to-end MLflow 3.x workflow on a small synthetic customer churn dataset:

1. Loads deterministic offline tabular data (`data/customers_churn.csv`, 500 rows, fixed seed `42`).
2. Trains and compares 5 scikit-learn candidate models using **5-fold stratified cross-validation on the training set** for model selection, plus final evaluation on the held-out test set.
3. Logs datasets, parameters, CV and test metrics, tags, matplotlib artifacts (confusion matrix & ROC curve), and `skops`-serialized models with signatures and input examples to a local SQLite backend (`temp/mlflow.db`) and local artifact store (`temp/mlartifacts/`).
4. Registers the top two models (selected by `cv_f1`, tie-broken by `cv_roc_auc`) in the MLflow Model Registry under `customer-churn` with `@champion` and `@challenger` aliases, descriptions, and validation tags.
5. Reloads `models:/customer-churn@champion` via `mlflow.pyfunc.load_model` and runs a `@mlflow.trace`-instrumented inference helper on sample customers so the MLflow UI **Traces** tab is populated without requiring any LLM API key.
6. Prints a summary table, sample predictions, and the exact Windows PowerShell-compatible `uv run mlflow ui ...` command. The README also documents optional local REST serving via `uv run mlflow models serve --env-manager local`.

### Intentionally Out of Scope (YAGNI)
- Docker Compose, Postgres, MinIO, or remote tracking servers.
- `.env` files, credentials, or authentication/RBAC.
- Hyperparameter search frameworks (Optuna/Hyperopt) or autologging magic.
- Paid LLM API calls or LLM-as-a-judge evaluations.
- Legacy Model Registry stages (removed in MLflow 3).
- Auto-starting background web servers from `__main__.py`.

---

## 2. Global Constraints & Conventions

- **Python:** `.python-version` = `3.15`, `requires-python = ">=3.15"`.
- **Packaging:** `src/mlflow_hello_world/` layout with `uv_build` backend, GPL-3.0-or-later license preserving existing `LICENSE.md`.
- **Dependencies:** Minimal runtime dependencies: `mlflow>=3.19.0`, `scikit-learn>=1.10.0`, `matplotlib>=3.11.2` (with `pandas` and `numpy` as transitive dependencies, or explicit if directly imported — keep `pandas` and `numpy` explicit since `data.py` and `inference.py` import them directly!).
- **Dev dependencies:** `pre-commit`, `pyright`, `pytest-cov`, `ruff`.
- **Code style:** Simple, readable code; small functions; clear names; comments explaining *why*; constants in `config.py`; `if __name__ == "__main__":` in every Python module under `src/mlflow_hello_world/` (empty `__init__.py`, matching `dagster_hello_world` and `openmetadata_hello_world`).
- **Tests & coverage:** `tests/TESTS.md` and generated, tracked `tests/COVERAGE.md` inside `tests/`. All tests run offline using `tmp_path`.
- **CI & repo files:** `.github/workflows/ci.yml` pinning `simonerigoni/github/.github/workflows/python-uv-ci.yml@c91b61f9dcc491e37c7bb8edae3ed668515fd165 # v1.9.0` with `coverage-file: tests/COVERAGE.md`; `.pre-commit-config.yaml`, `renovate.json`, `.github/FUNDING.yml`, `.github/GITHUB.md`, `data/DATA.md`, `TODO.md`, `.gitignore`.
- **Windows PowerShell compatibility:**
  - SQLite URI constructed via `f"sqlite:///{path.resolve().as_posix()}"`.
  - Artifact URI constructed via `artifacts_dir.resolve().as_uri()`, passed explicitly when creating the experiment so `./mlruns` is never created in the repo root.
  - All README commands work in Windows PowerShell (e.g. `Invoke-RestMethod` for local serving).
- **MLflow 3.19.0 / scikit-learn 1.10.0 specifics:**
  - Pass `skops_trusted_types=["sklearn.tree._tree.Tree"]` when logging tree-based models.
  - Use `alpha` (not deprecated `C`) in `LogisticRegression`.
  - Use `locations=[experiment_id]` (not deprecated `experiment_ids`) in `mlflow.search_traces`.
- **Idempotency:** Running `uv run python -m mlflow_hello_world` twice reuses the existing experiment, logs new runs, registers new versions, and cleanly updates `@champion` and `@challenger` without errors.

---

## 3. Architecture & Module Design

```text
src/mlflow_hello_world/
  __init__.py        # Empty package marker (matches dagster/openmetadata repos)
  config.py          # All non-secret constants + POSIX/URI helpers
  data.py            # Synthetic churn dataset generator, CSV loader, stratified split
  plots.py           # Pure matplotlib (Agg) confusion matrix and ROC curve plots
  tracking.py        # Tracking/experiment setup, 5-fold CV + test evaluation, MLflow logging
  registry.py        # Champion/challenger promotion by CV metrics, aliases, tags, descriptions
  inference.py       # Load models:/customer-churn@champion + @mlflow.trace prediction helper
  __main__.py        # Single CLI entry point orchestrating the full pipeline + error handling
```

### Dataset (`data/customers_churn.csv`)
500 rows generated deterministically (`RANDOM_SEED = 42`):
- `customer_id` (1..500, excluded from features)
- `tenure_months` (int, 1..60)
- `monthly_spend_eur` (float, 10.0..300.0)
- `orders_last_90d` (int, 0..25)
- `support_tickets` (int, 0..10)
- `days_since_last_order` (int, 0..180)
- `is_annual_plan` (int, 0 or 1)
- `churned` (int, 0 or 1) — generated from a learnable non-linear log-odds function (higher churn with high `support_tickets`, high `days_since_last_order`, low `tenure_months`, monthly plan, plus an interaction between `support_tickets` and `days_since_last_order` and mild Gaussian noise) targeting ~30–35% churn rate so models achieve realistic, differentiated F1/ROC-AUC scores (~0.75–0.90).

### Candidate Models (`tracking.py`)
1. `logreg-alpha-1.0`: `LogisticRegression(alpha=1.0, max_iter=500)`
2. `logreg-alpha-0.1`: `LogisticRegression(alpha=0.1, max_iter=500)`
3. `rf-depth-4`: `RandomForestClassifier(n_estimators=100, max_depth=4, random_state=seed)`
4. `rf-depth-8`: `RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed)`
5. `gb-depth-3`: `GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed)`

Each run:
- Evaluates 5-fold `StratifiedKFold` CV on `X_train, y_train` -> logs `cv_f1`, `cv_roc_auc`.
- Fits on full `X_train, y_train` and evaluates on held-out `X_test, y_test` -> logs `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`.
- Logs training dataset via `mlflow.data.from_pandas` + `mlflow.log_input(..., context="training")`.
- Saves and logs `confusion_matrix.png` and `roc_curve.png` under `plots/` artifact path.
- Logs the fitted sklearn model with `infer_signature`, `input_example`, `name="model"`, and `skops_trusted_types` for tree models.

### Model Registry (`registry.py`)
- Ranks runs by `(cv_f1, cv_roc_auc)` descending (never selecting on test scores).
- Registers the top two runs under `customer-churn` via `mlflow.register_model(f"runs:/{run_id}/model", model_name)` (or `result.model_uri`).
- Sets alias `champion` on #1 and `challenger` on #2 via `MlflowClient.set_registered_model_alias`.
- Sets version tags (`selection_metric="cv_f1"`, `cv_f1`, `test_f1`, `validation_status="approved"` / `"candidate"`) and version descriptions.

### Traced Inference (`inference.py`)
- `load_champion_model(model_name, alias)`: loads `models:/customer-churn@champion` via `mlflow.pyfunc.load_model`.
- `predict_churn(model, customers_df)`: decorated with `@mlflow.trace(name="predict_churn")`, calls traced child helpers `_prepare_features` and `_score_customers`, returning `list[int]` predictions.

### Error Handling (`__main__.py`)
- Catches `FileNotFoundError`, `ValueError`, and `MlflowException`, prints a concise actionable message to `stderr`, and exits with code `1`.

---

## 4. Testing & Verification Plan

- Unit and integration tests in `tests/`:
  - `test_config.py`
  - `test_data.py`
  - `test_plots.py`
  - `test_tracking.py`
  - `test_registry.py`
  - `test_inference.py`
  - `test_main.py` (including idempotency: running `main()` twice succeeds and keeps valid aliases)
- Verification checks before completion:
  1. `uv lock --check`
  2. `uv run ruff check .` & `uv run ruff format --check .`
  3. `uv run pyright .`
  4. `uv run pytest tests -v --durations=0 --cov --cov-report=markdown:tests/COVERAGE.md`
  5. `uv run pre-commit run --all-files -v`
  6. `pip-audit` via `uv export` + `uvx --from pip-audit==2.10.1 pip-audit`
  7. End-to-end run of `uv run python -m mlflow_hello_world` twice in a clean state.
  8. Start `uv run mlflow ui --backend-store-uri sqlite:///temp/mlflow.db`, verify runs, registered models, and traces via HTTP API, then stop it.
  9. Start `uv run mlflow models serve -m models:/customer-churn@champion -p 5001 --env-manager local`, POST the exact README payload to `/invocations`, verify valid JSON predictions, then stop it.
  10. Check MLflow 3.19.0 telemetry behavior and document opt-out if enabled.
