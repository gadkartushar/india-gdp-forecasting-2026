"""Read pipeline artifacts and render the GDP model evaluation dashboard."""
import csv
import json
from pathlib import Path

from django.conf import settings
from django.shortcuts import render


def _read_artifacts() -> tuple[dict | None, list[dict]]:
    reports = settings.BASE_DIR / "reports"
    metrics_path = reports / "metrics.json"
    predictions_path = reports / "predictions.csv"
    if not metrics_path.exists() or not predictions_path.exists():
        return None, []

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        with predictions_path.open(newline="", encoding="utf-8") as stream:
            predictions = [
                {
                    "year": int(row["year"]),
                    "kind": row.get("kind", "historical_backtest"),
                    "actual": float(row["actual_gdp_usd_trillion"]) if row.get("actual_gdp_usd_trillion") else None,
                    "predicted": float(row["predicted_gdp_usd_trillion"]),
                    "baseline": float(row["baseline_gdp_usd_trillion"]),
                }
                for row in csv.DictReader(stream)
            ]
        return metrics, predictions
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None, []


def home(request):
    metrics, predictions = _read_artifacts()
    return render(
        request,
        "gdp_predictor/home.html",
        {
            "metrics": metrics,
            "best_model_label": metrics.get("best_model", "").replace("_", " ").title() if metrics else "",
            "predictions": predictions,
            "chart_data": predictions,
            "has_r2": metrics is not None and metrics.get("backtest_r2") is not None,
            "ready": bool(metrics and predictions),
        },
    )
