"""Compare GDP-level models, backtest recent years, then forecast future years."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from io_utils import read_table


def make_models(n_features: int) -> dict:
    """Create comparable regression pipelines with feature selection inside CV."""
    k = max(1, min(5, n_features))
    return {
        "ridge": Pipeline([
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_regression, k=k)),
            ("model", RidgeCV(alphas=np.logspace(-2, 3, 20))),
        ]),
        "random_forest": Pipeline([
            ("select", SelectKBest(f_regression, k=k)),
            ("model", RandomForestRegressor(n_estimators=300, random_state=42)),
        ]),
        "linear_regression": Pipeline([
            ("select", SelectKBest(f_regression, k=k)),
            ("model", LinearRegression()),
        ]),
    }


def train(
    df: pd.DataFrame,
    backtest_years: int = 1,
    future_features: pd.DataFrame | None = None,
    future_years: int = 0,
) -> tuple:
    """Select with time-series CV, backtest recent actuals, then forecast recursively."""
    df = df.sort_values("year").reset_index(drop=True)
    if backtest_years < 1 or future_years < 0:
        raise ValueError("backtest_years must be positive and future_years cannot be negative")
    last_actual_year = int(df["year"].iloc[-1])
    backtest_start = last_actual_year - backtest_years + 1
    train_mask = df["year"] < backtest_start
    test_mask = df["year"].between(backtest_start, last_actual_year)
    if int(test_mask.sum()) != backtest_years:
        raise ValueError("Not enough consecutive historical rows for the requested backtest")
    if int(train_mask.sum()) < 8:
        raise ValueError("At least eight earlier annual rows are required for model selection")

    feature_cols = [c for c in df.columns if c not in ("year", "target")]
    if not feature_cols:
        raise ValueError("The feature table contains no model features")
    X, y = df[feature_cols], df["target"]
    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask], y.loc[test_mask]

    n_splits = max(2, min(3, len(X_train) - 1))
    cv = TimeSeriesSplit(n_splits=n_splits)
    cv_mae = {}
    for name, candidate in make_models(len(feature_cols)).items():
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        cv_mae[name] = float(-scores.mean())

    best = min(cv_mae, key=cv_mae.get)
    backtest_model = make_models(len(feature_cols))[best].fit(X_train, y_train)
    backtest_pred = backtest_model.predict(X_test)

    # Naive baseline: GDP level for the year equals the previous year's level.
    baseline_col = "NY_GDP_MKTP_CD_lag1"
    if baseline_col not in X_test.columns:
        baseline_col = "NY_GDP_MKTP_CN_lag1"
    if baseline_col not in X_test.columns:
        baseline_col = "NY_GDP_MKTP_KD_ZG_lag1"
    baseline = X_test[baseline_col].to_numpy() if baseline_col in X_test.columns else np.full(len(y_test), y_train.mean())

    rows = [
        {
            "year": int(year),
            "kind": "historical_backtest",
            "actual_gdp_usd_trillion": float(actual),
            "predicted_gdp_usd_trillion": float(predicted_value),
            "baseline_gdp_usd_trillion": float(base),
        }
        for year, actual, predicted_value, base in zip(df.loc[test_mask, "year"], y_test, backtest_pred, baseline)
    ]

    # Refit the selected model through the latest actual year before projecting.
    final_model = make_models(len(feature_cols))[best].fit(X, y)
    future_predictions = []
    if future_years:
        if future_features is None or future_features.empty:
            raise ValueError("Future feature row is required; rerun the transform step")
        future_features = future_features.sort_values("year").reset_index(drop=True)
        first_future = future_features.iloc[0]
        expected_first_year = last_actual_year + 1
        if int(first_future["year"]) != expected_first_year:
            raise ValueError(f"Future feature row should start at {expected_first_year}")
        if set(feature_cols) - set(future_features.columns):
            missing = sorted(set(feature_cols) - set(future_features.columns))
            raise ValueError(f"Future feature row is missing columns: {missing}")
        latest_feature_values = first_future[feature_cols].astype(float).copy()
        previous_gdp = float(df.loc[df["year"] == last_actual_year, "target"].iloc[0])
        for step in range(future_years):
            forecast_year = expected_first_year + step
            if step:
                # No future sector observations exist: keep sector predictors at last known levels.
                latest_feature_values = latest_feature_values.copy()
                if baseline_col in latest_feature_values.index:
                    latest_feature_values[baseline_col] = previous_gdp
            x_future = latest_feature_values[feature_cols].to_frame().T
            predicted_value = float(final_model.predict(x_future)[0])
            future_predictions.append((forecast_year, predicted_value, previous_gdp))
            rows.append({
                "year": forecast_year,
                "kind": "forecast",
                "actual_gdp_usd_trillion": None,
                "predicted_gdp_usd_trillion": predicted_value,
                "baseline_gdp_usd_trillion": previous_gdp,
            })
            previous_gdp = predicted_value

    metrics = {
        "best_model": best,
        "cv_mae_by_model": cv_mae,
        "backtest_train_years": [int(df.loc[train_mask, "year"].iloc[0]), int(df.loc[train_mask, "year"].iloc[-1])],
        "backtest_years": [int(df.loc[test_mask, "year"].iloc[0]), int(df.loc[test_mask, "year"].iloc[-1])],
        "final_model_train_years": [int(df["year"].iloc[0]), last_actual_year],
        "forecast_years": [future_predictions[0][0], future_predictions[-1][0]] if future_predictions else [],
        "unit": "US$ trillion (current prices)",
        "n_features": len(feature_cols),
        "backtest_mae": float(mean_absolute_error(y_test, backtest_pred)),
        "backtest_rmse": float(np.sqrt(mean_squared_error(y_test, backtest_pred))),
        "backtest_r2": float(r2_score(y_test, backtest_pred)) if len(y_test) > 1 else None,
        "baseline_mae_last_year_gdp": float(mean_absolute_error(y_test, baseline)),
        "future_sector_assumption": "Sector predictors remain at their latest observed values for 2026-2027.",
        "prediction_rows": rows,
    }
    if future_features is None:
        # Preserve the original helper's metrics keys for older local callers.
        metrics["test_mae"] = metrics["backtest_mae"]
        metrics["test_rmse"] = metrics["backtest_rmse"]
        metrics["baseline_mae_last_year_growth"] = metrics["baseline_mae_last_year_gdp"]
    return final_model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/features")
    parser.add_argument("--model-out", default="models/gdp_model.joblib")
    parser.add_argument("--metrics-out", default="reports/metrics.json")
    parser.add_argument("--predictions-out", default="reports/predictions.csv")
    parser.add_argument("--future-input", default="data/processed/future_features.csv")
    parser.add_argument("--backtest-years", type=int, default=2,
                        help="Number of latest actual years to evaluate (default: 2)")
    parser.add_argument("--forecast-years", type=int, default=2,
                        help="Number of future years to project after the latest actual year")
    args = parser.parse_args()

    model, metrics = train(
        read_table(args.input),
        args.backtest_years,
        read_table(args.future_input),
        args.forecast_years,
    )
    rows = metrics.pop("prediction_rows")
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.predictions_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with Path(args.predictions_out).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metrics, indent=2))
    print(f"[train] wrote {len(rows)} held-out predictions to {args.predictions_out}")


if __name__ == "__main__":
    main()
