# MLflow Hello World

## Data

This folder contains the data used by the project.

All the data is fake, generated deterministically with seed `42` so the project runs completely offline and every run starts from the same rows. Recreate it with `uv run python -m mlflow_hello_world.data`.

* **customers_churn.csv**: 500 synthetic e-commerce customers with:
  * `customer_id`: unique integer identifier (excluded from model features)
  * `tenure_months`: how many months the customer has been subscribed (1 to 60)
  * `monthly_spend_eur`: average monthly spend in euros (10.00 to 300.00)
  * `orders_last_90d`: number of orders in the last 90 days (0 to 25)
  * `support_tickets`: number of support tickets opened (0 to 10)
  * `days_since_last_order`: days elapsed since the most recent order (0 to 180)
  * `is_annual_plan`: `1` for an annual plan, `0` for monthly
  * `churned`: target label (`1` if the customer churned, `0` otherwise)

The generator lives in `src/mlflow_hello_world/data.py`.
