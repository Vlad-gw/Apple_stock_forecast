# Experiment results

These CSV files are extracted from the saved tables in the executed notebook, preserving the displayed rounding. They are not a new training run.

- experiments_ranked.csv — 27 configurations ranked by validation MAPE.
- test_metrics.csv — selected models and naive baseline on the test split.
- horizon_mape.csv — MAPE by trading-day forecast horizon.
- paired_bootstrap.csv — paired block bootstrap summary.
- data_split.csv — chronological split.
- historical_forecast.csv — five-step forecast after the last historical observation.

Running the notebook regenerates full-precision CSVs, per-origin predictions, model checkpoints and training histories. Raw data and model checkpoints are not included in this repository.
