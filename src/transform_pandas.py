"""Pandas version of the transform step. Same logic and output as transform_spark.py.

Use it to run the pipeline without Spark, and to unit-test the logic.
"""
import argparse

import pandas as pd

from indicators import USD_TRILLION_CODES, read_indicator_list
from year_window import resolve_year_window


def build_feature_tables(raw: pd.DataFrame, start, end, target, min_coverage, indicator_file=None):
    year_cols = [c for c in raw.columns if str(c).isdigit() and start <= int(c) <= end]
    if not year_cols:
        raise ValueError(f"No year columns between {start} and {end}")
    n_years = len(year_cols)

    wide_in = raw.set_index("Indicator Code")[year_cols].apply(pd.to_numeric, errors="coerce")
    wide_in = wide_in[~wide_in.index.duplicated(keep="first")]
    coverage = wide_in.notna().sum(axis=1) / n_years
    keep = sorted(coverage[coverage >= min_coverage].index)
    if indicator_file:
        wanted = read_indicator_list(indicator_file)
        missing = [c for c in wanted if c not in keep]
        if missing:
            print(f"[transform] WARNING skipped (absent or too sparse in {start}-{end}): {missing}")
        keep = [c for c in wanted if c in keep]
    if target not in keep:
        raise ValueError(f"Target {target} has too little data in {start}-{end}")
    print(f"[transform] {len(keep)} indicators kept (coverage >= {min_coverage:.0%}) over {n_years} years")

    df = wide_in.loc[keep].T                       # one row per year
    df.index = df.index.astype(int)
    df = df.sort_index()
    df.columns = [c.replace(".", "_") for c in df.columns]
    for code in USD_TRILLION_CODES:
        column = code.replace(".", "_")
        if column in df.columns:
            df[column] = df[column] / 1_000_000_000_000
    target_col = target.replace(".", "_")
    feature_cols = [c for c in df.columns if c != target_col]
    df[feature_cols] = df[feature_cols].ffill()
    out = pd.DataFrame({"year": df.index, "target": df[target_col].to_numpy()})
    for c in df.columns:
        out[f"{c}_lag1"] = df[c].shift(1).to_numpy()
    history = out.dropna().sort_values("year").reset_index(drop=True)
    future_row = {"year": int(df.index[-1]) + 1}
    for c in df.columns:
        future_row[f"{c}_lag1"] = float(df[c].iloc[-1]) if pd.notna(df[c].iloc[-1]) else None
    return history, pd.DataFrame([future_row])


def build_features(raw: pd.DataFrame, start, end, target, min_coverage, indicator_file=None) -> pd.DataFrame:
    """Backward-compatible history-only transform helper."""
    return build_feature_tables(raw, start, end, target, min_coverage, indicator_file)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/raw/wdi_india.csv")
    p.add_argument("--output", default="data/processed/features.csv")
    p.add_argument("--future-output", default="data/processed/future_features.csv")
    p.add_argument("--start", type=int, default=None, help="Optional explicit first year")
    p.add_argument("--end", type=int, default=None, help="Optional explicit last observed year")
    p.add_argument("--window-years", type=int, default=20)
    p.add_argument("--target", default="NY.GDP.MKTP.CD", help="WDI GDP (current US$) target")
    p.add_argument("--min-coverage", type=float, default=0.9)
    p.add_argument("--indicators-file", default="config/sector_indicators.txt")
    a = p.parse_args()
    start, end = resolve_year_window(a.input, a.target, a.start, a.end, a.window_years)
    print(f"[transform] using observed target window {start}-{end}")
    df, future = build_feature_tables(pd.read_csv(a.input), start, end, a.target, a.min_coverage, a.indicators_file or None)
    df.to_csv(a.output, index=False)
    future.to_csv(a.future_output, index=False)
    print(f"[transform] output: {len(df)} rows x {df.shape[1] - 2} features -> {a.output}")
    print(f"[transform] future feature row for {int(future['year'].iloc[0])} -> {a.future_output}")


if __name__ == "__main__":
    main()
