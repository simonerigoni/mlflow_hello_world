# MLflow Hello World Implementation Plan

> **For agentic workers:** Execute task-by-task using TDD (`test-driven-development`). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `mlflow_hello_world` locally on branch `feat/mlflow-hello-world` matching Simone's hello-world repo conventions and the approved design spec.

**Architecture:** Seven small, typed Python modules under `src/mlflow_hello_world/` (`config`, `data`, `plots`, `tracking`, `registry`, `inference`, `__main__`) backed by local SQLite (`temp/mlflow.db`) and local artifacts (`temp/mlartifacts/`), tested offline with `pytest` against `tmp_path`.

**Tech Stack:** Python 3.15, `uv` / `uv_build`, `mlflow>=3.19.0`, `scikit-learn>=1.10.0`, `matplotlib>=3.11.2`, `pandas`, `numpy`, `ruff`, `pyright`, `pytest-cov`, `pre-commit`.

## Global Constraints

- Python `3.15` (`.python-version = 3.15`, `requires-python = ">=3.15"`).
- `src/mlflow_hello_world/` layout; empty `__init__.py`; `if __name__ == "__main__":` in every other module under `src/mlflow_hello_world/`.
- Settings as constants in `config.py`; no `.env`; no secrets; Windows-safe POSIX/URI paths.
- Champion selected by 5-fold CV on training set (`cv_f1`, tie-break `cv_roc_auc`); test set used only for final evaluation.
- Same-name files match reference repos (`dagster_hello_world`, `openmetadata_hello_world`, `dbt_hello_world`); `TESTS.md` and `COVERAGE.md` in `tests/`.
- Commits use `Simone Rigoni <18033122+simonerigoni@users.noreply.github.com>`, no trailers.

---

### Task 1: Project Scaffolding & Dependencies

**Files:**
- Create: `.python-version`, `.gitignore`, `pyproject.toml`, `.pre-commit-config.yaml`, `renovate.json`, `.github/workflows/ci.yml`, `.github/FUNDING.yml`, `.github/GITHUB.md`, `src/mlflow_hello_world/__init__.py`

- [ ] **Step 1:** Create all project configuration and CI files matching Simone's reference repos (pinning `simonerigoni/github` `v1.9.0`).
- [ ] **Step 2:** Run `uv sync --all-groups` to generate `uv.lock` and verify Python 3.15 + MLflow 3.19.0 + dev tools install cleanly.
- [ ] **Step 3:** Inspect `mlflow` telemetry modules in `.venv` to verify whether telemetry is enabled by default and how to disable it.
- [ ] **Step 4:** Commit scaffolding + `uv.lock`.

---

### Task 2: `config.py` (TDD)

**Files:**
- Test: `tests/test_config.py`
- Create: `src/mlflow_hello_world/config.py`

**Interfaces:**
- Produces: `PROJECT_NAME`, `ROOT`, `DATA_FOLDER`, `DATASET_CSV`, `TEMP_FOLDER`, `TRACKING_DB`, `ARTIFACTS_DIR`, `IMAGES`, `EXPERIMENT_NAME`, `REGISTERED_MODEL_NAME`, `CHAMPION_ALIAS`, `CHALLENGER_ALIAS`, `RANDOM_SEED`, `DATASET_ROWS`, `TEST_SIZE`, `CV_FOLDS`, `FEATURE_COLUMNS`, `TARGET_COLUMN`, `SERVING_PORT`, `tracking_uri(db_path: Path = TRACKING_DB) -> str`, `artifacts_uri(artifacts_dir: Path = ARTIFACTS_DIR) -> str`.

- [ ] **Step 1:** Write failing `tests/test_config.py` (testing constants, Windows/Linux POSIX SQLite URI, `file://` artifact URI, and `python -m mlflow_hello_world.config`).
- [ ] **Step 2:** Run `uv run pytest tests/test_config.py -v` and verify it fails (`ImportError`).
- [ ] **Step 3:** Implement `src/mlflow_hello_world/config.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_config.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 3: `data.py` & `data/customers_churn.csv` (TDD)

**Files:**
- Test: `tests/test_data.py`
- Create: `src/mlflow_hello_world/data.py`, `data/customers_churn.csv`, `data/DATA.md`

**Interfaces:**
- Consumes: `config.DATASET_CSV`, `config.DATASET_ROWS`, `config.RANDOM_SEED`, `config.TEST_SIZE`, `config.FEATURE_COLUMNS`, `config.TARGET_COLUMN`.
- Produces: `DatasetSplit` dataclass (`train_df`, `test_df`, `X_train`, `y_train`, `X_test`, `y_test`), `generate_churn_dataset(n_rows, seed) -> pd.DataFrame`, `save_dataset(df, path) -> Path`, `load_dataset(path) -> pd.DataFrame`, `split_dataset(df, test_size, seed) -> DatasetSplit`.

- [ ] **Step 1:** Write failing `tests/test_data.py` (determinism, schema, value ranges, churn rate 20–45%, learnable signal, stratified split sizes, missing/malformed CSV errors, `python -m mlflow_hello_world.data`).
- [ ] **Step 2:** Run `uv run pytest tests/test_data.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/data.py`.
- [ ] **Step 4:** Generate `data/customers_churn.csv` with `uv run python -m mlflow_hello_world.data` and write `data/DATA.md`.
- [ ] **Step 5:** Run `uv run pytest tests/test_data.py -v` and verify it passes.
- [ ] **Step 6:** Commit.

---

### Task 4: `plots.py` (TDD)

**Files:**
- Test: `tests/test_plots.py`
- Create: `src/mlflow_hello_world/plots.py`

**Interfaces:**
- Produces: `save_confusion_matrix(y_true, y_pred, output_path: Path) -> Path`, `save_roc_curve(y_true, y_prob, roc_auc: float, output_path: Path) -> Path`.

- [ ] **Step 1:** Write failing `tests/test_plots.py` (PNG files created, valid PNG header, non-empty, `python -m mlflow_hello_world.plots`).
- [ ] **Step 2:** Run `uv run pytest tests/test_plots.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/plots.py` using `matplotlib.use("Agg")`.
- [ ] **Step 4:** Run `uv run pytest tests/test_plots.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 5: `tracking.py` (TDD)

**Files:**
- Test: `tests/test_tracking.py`
- Create: `src/mlflow_hello_world/tracking.py`

**Interfaces:**
- Consumes: `config`, `data.DatasetSplit`, `plots.save_confusion_matrix`, `plots.save_roc_curve`.
- Produces: `CandidateModel` dataclass (`run_name`, `estimator`, `skops_trusted_types`), `RunResult` dataclass (`run_id`, `run_name`, `model_family`, `model_uri`, `cv_f1`, `cv_roc_auc`, `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`), `configure_tracking(db_path, artifacts_dir, experiment_name) -> str`, `build_candidate_models(seed) -> list[CandidateModel]`, `run_experiments(split, db_path, artifacts_dir, experiment_name, cv_folds, seed) -> list[RunResult]`.

- [ ] **Step 1:** Write failing `tests/test_tracking.py` (SQLite DB + artifacts dir created under `tmp_path`, no `./mlruns` leak, all 5 runs logged with CV and test metrics, artifacts present, models reloadable with `skops`).
- [ ] **Step 2:** Run `uv run pytest tests/test_tracking.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/tracking.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_tracking.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 6: `registry.py` (TDD)

**Files:**
- Test: `tests/test_registry.py`
- Create: `src/mlflow_hello_world/registry.py`

**Interfaces:**
- Consumes: `config.REGISTERED_MODEL_NAME`, `config.CHAMPION_ALIAS`, `config.CHALLENGER_ALIAS`, `tracking.RunResult`.
- Produces: `PromotionResult` dataclass (`model_name`, `champion`, `champion_version`, `challenger`, `challenger_version`), `promote_models(results, model_name) -> PromotionResult`.

- [ ] **Step 1:** Write failing `tests/test_registry.py` (ranks by `cv_f1` then `cv_roc_auc`, NOT test metrics; sets `@champion` and `@challenger` aliases; sets tags and descriptions; rejects fewer than 2 runs; re-running updates aliases cleanly).
- [ ] **Step 2:** Run `uv run pytest tests/test_registry.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/registry.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_registry.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 7: `inference.py` (TDD)

**Files:**
- Test: `tests/test_inference.py`
- Create: `src/mlflow_hello_world/inference.py`

**Interfaces:**
- Consumes: `config.REGISTERED_MODEL_NAME`, `config.CHAMPION_ALIAS`, `config.FEATURE_COLUMNS`.
- Produces: `SAMPLE_CUSTOMERS`, `load_champion_model(model_name, alias)`, `predict_churn(model, customers_df) -> list[int]`, `run_sample_inference(model_name, alias) -> tuple[pd.DataFrame, list[int]]`.

- [ ] **Step 1:** Write failing `tests/test_inference.py` (loads `models:/...@champion`, returns binary predictions matching length, logs a trace with child spans queryable via `mlflow.search_traces(locations=[exp_id])`, rejects missing feature columns).
- [ ] **Step 2:** Run `uv run pytest tests/test_inference.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/inference.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_inference.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 8: `__main__.py` & End-to-End Idempotency (TDD)

**Files:**
- Test: `tests/test_main.py`
- Create: `src/mlflow_hello_world/__main__.py`

**Interfaces:**
- Consumes: `config`, `data`, `tracking`, `registry`, `inference`.
- Produces: `main(dataset_path, db_path, artifacts_dir) -> int`.

- [ ] **Step 1:** Write failing `tests/test_main.py` (full pipeline runs cleanly on `tmp_path`, prints summary table & UI command, running twice succeeds with updated aliases and no errors, missing dataset returns exit code `1` with clear stderr message, `python -m mlflow_hello_world` works).
- [ ] **Step 2:** Run `uv run pytest tests/test_main.py -v` and verify it fails.
- [ ] **Step 3:** Implement `src/mlflow_hello_world/__main__.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_main.py -v` and verify it passes.
- [ ] **Step 5:** Commit.

---

### Task 9: Documentation, Coverage & Final Verification

**Files:**
- Create: `tests/TESTS.md`, `tests/COVERAGE.md` (generated), `TODO.md`
- Modify: `README.md` (preserving Simone's existing heading/subtitle, no broken image links)

- [ ] **Step 1:** Write `README.md`, `tests/TESTS.md`, and `TODO.md` matching Simone's reference repos' sections, order, and wording, with PowerShell-compatible commands and telemetry note.
- [ ] **Step 2:** Generate `tests/COVERAGE.md` via pytest, run ruff, pyright, pre-commit, `uv lock --check`, and `pip-audit`.
- [ ] **Step 3:** Run full live verification: `uv run python -m mlflow_hello_world` twice, `mlflow ui` HTTP API check (runs, registry, traces), `mlflow models serve --env-manager local` HTTP `/invocations` check with exact README payload, stop servers, clean `temp/`.
- [ ] **Step 4:** Critical diff review against spec, fix any issues, re-run verification, commit.
