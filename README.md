# Time Series Forecasting — V1 and V2

This folder contains two notebooks that forecast hourly energy consumption using XGBoost:

- `time_series_forecasting.ipynb` (V1)
- `time_series_forecasting_v2.ipynb` (V2)

This README explains, step-by-step, the methods used in each notebook and highlights the changes in V2.

## Common prerequisites

Install required packages (example with pip):

```bash
pip install pandas numpy matplotlib seaborn xgboost scikit-learn jupyter
```

## V1 — `time_series_forecasting.ipynb`

Step-by-step methods:

1. Data loading
   - Read `PJME_hourly.csv` and set `Datetime` as a DateTime index.
2. Visual inspection
   - Plot raw time series and inspect tails/heads.
3. Train/test split
   - Split by date: training data < `2015-01-01`, testing data >= `2015-01-01`.
4. Feature engineering
   - Create time-derived features: `hour`, `dayofweek`, `dayofyear`, `quarter`, `month`, `year`.
5. Model training
   - Use `xgboost.XGBRegressor` (n_estimators=1000, early_stopping) trained on the training split; evaluate on the test split.
6. Evaluation
   - Compute RMSE/MAE, plot predictions vs ground truth, inspect feature importances from the trained model.
7. Error analysis
   - Compute per-day absolute errors and summarize.

Notes: V1 uses a single chronological train/test split and basic time features.

## V2 — `time_series_forecasting_v2.ipynb`

Step-by-step methods (adds improvements over V1):

1. Data loading
   - Read `PJME_hourly.csv`, set `Datetime` as DateTime index.
2. Outlier analysis and filtering
   - Inspect distribution of `PJME_MW` and remove obvious low outliers (example filter `PJME_MW > 19000`).
3. Indexing and sorting
   - Ensure the DataFrame is time-sorted and indexed.
4. Time Series Cross-Validation
   - Use `sklearn.model_selection.TimeSeriesSplit` with multiple folds and a rolling validation window (explicit `test_size` and `gap`) to avoid leakage.
5. Feature engineering
   - Create richer time-derived features: `hour`, `dayofweek`, `dayofmonth`, `quarter`, `month`, `year`, `dayofyear`, `weekofyear`.
6. Lag features
   - Add long-range lag features (e.g., `lag1` = value 364 days earlier, `lag2` = 728 days earlier, `lag3` = 1092 days earlier) by mapping past timestamps to current index.
7. Cross-validated training and evaluation
   - For each TimeSeriesSplit fold:
     - Build X_train, y_train, X_val, y_val using the selected features and lags.
     - Train `xgboost.XGBRegressor` with early stopping and record per-fold RMSE.
   - Aggregate fold scores to estimate generalization performance.
8. Retrain on full data
   - Fit the final `XGBRegressor` on all available (non-future) data using the chosen features.
9. Future forecasting (predicting horizon)
   - Create a `future` DateTime index for the intended forecasting horizon, mark future rows with `isFuture = True`, recompute features and lags for future timestamps, and predict using the final model.
10. Persist model
    - Save the trained model to `predict_energy_mw.pkl`.

Notes: V2 improves on V1 by adding outlier removal, explicit time-series cross-validation, lag features, and the ability to generate multi-step future forecasts.

## Which notebook to use?

- Use V1 for a quick baseline and visual inspection.
- Use V2 for a production-ready approach with proper time-series CV and longer-term lag features; it also contains the future-prediction flow and model persistence.

## Example outputs

### V1 example results

- Final validation RMSE on the test set: approximately `3749`
- Example per-row test error and MAE captured during evaluation:

```text
Datetime           PJME_MW  predictions  absolute_error  Mean_absolute_error
2015-01-01 00:00   32802.0  32393.35     408.65         2903.07
2015-12-31 01:00   24305.0  29040.17     4735.17         2903.07
```

### V2 example results

- Mean cross-validated RMSE across folds: `3742.67`
- Per-fold RMSE values:

```text
[3760.83, 3420.30, 3478.02, 4053.01, 4001.19]
```

- Final R² score on the full training dataset: `0.7139`

> Plots for predictions, error analysis, and feature importances are available directly in the notebooks.

## Files

- `time_series_forecasting.ipynb` — baseline implementation (V1)
- `time_series_forecasting_v2.ipynb` — improved implementation with CV, lag features, forecasting (V2)
- `predict_energy_mw.pkl` — saved XGBoost model produced by V2 (if created by the notebook)
- `flow_diagram.md` — flow diagram (Mermaid) comparing V1 and V2 (created alongside this README)

## Flow Diagram
![V1 vs V2 Flow Diagram](flow_diagram.png)
