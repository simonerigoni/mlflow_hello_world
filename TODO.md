# MLflow Hello World

## TODO

Overview of the status of the tasks of this project.

## Tasks

### To do

- [ ] Capture screenshots of the MLflow UI (Experiments, Run details, Model Registry, Traces) and add them to `images/` and `README.md`
- [ ] Add a Medium story and a Blogspot post about the project

### In Progress

- [ ] None

### Done ✓

- [x] Project initialization
- [x] Synthetic e-commerce customer churn dataset (`data/customers_churn.csv`, fixed seed)
- [x] Local SQLite tracking backend (`temp/mlflow.db`) and explicit local artifact store (`temp/mlartifacts/`)
- [x] Five `scikit-learn` candidate runs with 5-fold stratified CV for selection and held-out test evaluation
- [x] Dataset logging, parameters, metrics, tags, matplotlib plot artifacts, signatures and `skops` model serialization
- [x] Model Registry promotion with `@champion` and `@challenger` aliases, descriptions and validation tags
- [x] Reloading `@champion` via `mlflow.pyfunc.load_model` with `@mlflow.trace` parent-child spans
- [x] One command that does everything (`uv run python -m mlflow_hello_world`), idempotent on repeated runs
- [x] Configuration as constants in `config.py`, no `.env` file
- [x] Optional local REST serving instructions (`mlflow models serve --env-manager local`) for Windows PowerShell and bash
- [x] Use `uv`, `ruff`, `pyright`, `pytest-cov` and `pre-commit`
- [x] Add shared GitHub Actions CI (`v1.9.0`)
