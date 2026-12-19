# Sample result structure

This is a format example. Placeholder values are not model results.

```text
[transform] using observed target window 2006-2025
[transform] <indicators-kept> indicators kept (coverage >= 90%) over 20 years
[transform] output: <up-to-19-rows> rows x <feature-count> features -> data/processed/features.csv
[transform] future feature row for 2026 -> data/processed/future_features.csv
[validate] 10/10 checks passed
{
  "best_model": "<linear_regression | ridge | random_forest>",
  "backtest_train_years": [2007, 2023],
  "backtest_years": [2024, 2025],
  "final_model_train_years": [2007, 2025],
  "forecast_years": [2026, 2027],
  "unit": "US$ trillion (current prices)",
  "backtest_mae": <computed-value>,
  "backtest_rmse": <computed-value>,
  "backtest_r2": <computed-value>,
  "baseline_mae_last_year_gdp": <computed-value>
}
[train] wrote 4 backtest/forecast rows to reports/predictions.csv
```

The CSV will contain actuals and model predictions for 2024-2025, then model projections for 2026-2027. Actual values for future years are blank because they are not yet published. Future sector inputs are held at their latest observed levels.

```csv
year,kind,actual_gdp_usd_trillion,predicted_gdp_usd_trillion,baseline_gdp_usd_trillion
2024,historical_backtest,<actual>,<prediction>,<2023-gdp>
2025,historical_backtest,<actual>,<prediction>,<2024-gdp>
2026,forecast,,<projection>,<2025-gdp>
2027,forecast,,<projection>,<2026-projection>
```
