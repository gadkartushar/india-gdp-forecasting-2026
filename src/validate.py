"""Step 3 - Validate: data-quality gate. The pipeline stops here if the features are bad."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from io_utils import read_table


def run_checks(df: pd.DataFrame, min_rows: int = 8, min_features: int = 5) -> list:
    """Return a list of {name, passed, detail} dicts."""
    feature_cols = [c for c in df.columns if c not in ("year", "target")]
    numeric = df[feature_cols + ["target"]] if {"target"} <= set(df.columns) else pd.DataFrame()
    checks = [
        ("has_required_columns", {"year", "target"} <= set(df.columns), f"columns={list(df.columns)[:3]}..."),
        ("enough_rows", len(df) >= min_rows, f"rows={len(df)} (min {min_rows})"),
        ("enough_features", len(feature_cols) >= min_features, f"features={len(feature_cols)} (min {min_features})"),
    ]
    if "year" in df.columns:
        checks.append(("no_duplicate_years", not df["year"].duplicated().any(), "year is unique"))
        checks.append(("years_sorted", bool(df["year"].is_monotonic_increasing), "years ascending"))
        checks.append(("no_missing_years", bool((df["year"].diff().dropna() == 1).all()), "consecutive years"))
    if "target" in df.columns:
        checks.append(("target_not_null", not df["target"].isna().any(), "target has no nulls"))
    if not numeric.empty:
        checks.append(("no_null_features", not numeric.isna().any().any(), "no nulls in features"))
        checks.append(("no_infinite_values", not np.isinf(numeric.to_numpy(dtype=float)).any(), "no inf values"))
        checks.append(("no_constant_columns", not (numeric.nunique() <= 1).any(), "every column varies"))
    return [{"name": n, "passed": bool(ok), "detail": d} for n, ok, d in checks]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/processed/features")
    p.add_argument("--report", default="reports/validation_report.json")
    a = p.parse_args()

    results = run_checks(read_table(a.input))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(results, indent=2))
    failed = [r for r in results if not r["passed"]]
    print(f"[validate] {len(results) - len(failed)}/{len(results)} checks passed")
    for r in failed:
        print(f"  FAILED: {r['name']} - {r['detail']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
