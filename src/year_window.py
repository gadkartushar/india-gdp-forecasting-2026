"""Resolve a recent analysis window from the latest observed target value in a WDI CSV."""
import csv
import math
from pathlib import Path


def resolve_year_window(
    csv_path: str,
    target: str = "NY.GDP.MKTP.CD",
    start: int | None = None,
    end: int | None = None,
    window_years: int = 20,
) -> tuple[int, int]:
    """Use the latest non-missing target year, with a rolling window by default."""
    if window_years < 5:
        raise ValueError("window_years must be at least 5")

    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        year_columns = sorted(int(name) for name in fieldnames if name and name.isdigit())
        if not year_columns:
            raise ValueError(f"No year columns found in {csv_path}")

        row = next((item for item in reader if item.get("Indicator Code") == target), None)
        if row is None:
            raise ValueError(f"Target indicator {target} is missing from {csv_path}")

        observed_years = []
        for year in year_columns:
            raw_value = (row.get(str(year)) or "").strip()
            if not raw_value or raw_value in {"..", "NA", "N/A"}:
                continue
            try:
                value = float(raw_value)
            except ValueError:
                continue
            if math.isfinite(value):
                observed_years.append(year)

    if not observed_years:
        raise ValueError(f"Target indicator {target} has no numeric observations")

    latest_target_year = max(observed_years)
    resolved_end = latest_target_year if end is None else end
    if resolved_end > latest_target_year:
        raise ValueError(
            f"Requested end year {resolved_end} has no target value; latest available is {latest_target_year}"
        )
    earliest_year = min(year_columns)
    resolved_start = max(earliest_year, resolved_end - window_years + 1) if start is None else start
    if resolved_start >= resolved_end:
        raise ValueError(f"Start year {resolved_start} must be earlier than end year {resolved_end}")
    return resolved_start, resolved_end
