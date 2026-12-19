"""Step 2 - Transform (PySpark): wide WDI file -> one row per year with lagged features.

raw (wide: one row per indicator, one column per year)
  -> long (indicator, year, value)
  -> keep indicators with enough coverage
  -> pivot to one row per year
  -> forward-fill predictor gaps only (never target values)
  -> lag every feature by 1 year so year t is predicted from year t-1 data
  -> parquet
"""
import argparse

from pyspark.sql import SparkSession, Window, functions as F

from indicators import USD_TRILLION_CODES, read_indicator_list
from year_window import resolve_year_window


def build_feature_tables(spark, input_path, start, end, target, min_coverage, indicator_file=None):
    raw = spark.read.option("header", True).csv(input_path)

    year_cols = [c for c in raw.columns if c.isdigit() and start <= int(c) <= end]
    if not year_cols:
        raise SystemExit(f"No year columns between {start} and {end} in {input_path}")
    n_years = len(year_cols)

    # wide -> long
    stack_expr = "stack({}, {}) as (year, value)".format(
        n_years, ", ".join(f"'{c}', `{c}`" for c in year_cols)
    )
    long_df = (
        raw.select(F.col("Indicator Code").alias("indicator"), F.expr(stack_expr))
        .withColumn("year", F.col("year").cast("int"))
        .withColumn("value", F.col("value").cast("double"))
    )

    # keep indicators observed in at least `min_coverage` of the years
    coverage = long_df.groupBy("indicator").agg((F.count("value") / F.lit(n_years)).alias("coverage"))
    keep = sorted(r["indicator"] for r in coverage.filter(F.col("coverage") >= min_coverage).collect())
    if indicator_file:
        wanted = read_indicator_list(indicator_file)
        missing = [c for c in wanted if c not in keep]
        if missing:
            print(f"[transform] WARNING skipped (absent or too sparse in {start}-{end}): {missing}")
        keep = [c for c in wanted if c in keep]
    if target not in keep:
        raise SystemExit(f"Target {target} has too little data in {start}-{end}")
    print(f"[transform] {len(keep)} indicators kept (coverage >= {min_coverage:.0%}) over {n_years} years")

    # long -> one row per year
    wide = long_df.filter(F.col("indicator").isin(keep)).groupBy("year").pivot("indicator", keep).agg(F.first("value"))
    wide = wide.toDF(*[c.replace(".", "_") for c in wide.columns])
    target_col = target.replace(".", "_")
    series_cols = [c for c in wide.columns if c != "year"]
    feature_cols = [c for c in series_cols if c != target_col]

    # Forward-fill predictor gaps only; never invent or backfill the target.
    w_fwd = Window.orderBy("year").rowsBetween(Window.unboundedPreceding, 0)
    for c in feature_cols:
        wide = wide.withColumn(c, F.last(c, True).over(w_fwd))

    for code in USD_TRILLION_CODES:
        column = code.replace(".", "_")
        if column in wide.columns:
            wide = wide.withColumn(column, F.col(column) / F.lit(1_000_000_000_000))

    # Predict year t using values available through year t-1.
    w_order = Window.orderBy("year")
    lagged = wide.select(
        "year",
        F.col(target_col).alias("target"),
        *[F.lag(F.col(c), 1).over(w_order).alias(f"{c}_lag1") for c in series_cols],
    )
    history = lagged.dropna().orderBy("year")
    latest_year = int(wide.agg(F.max("year").alias("latest")).first()["latest"])
    latest_values = wide.filter(F.col("year") == latest_year)
    future = latest_values.select(
        F.lit(latest_year + 1).cast("int").alias("year"),
        *[F.col(c).alias(f"{c}_lag1") for c in series_cols],
    )
    return history, future


def build_features(spark, input_path, start, end, target, min_coverage, indicator_file=None):
    """Backward-compatible history-only transform helper."""
    return build_feature_tables(spark, input_path, start, end, target, min_coverage, indicator_file)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/raw/wdi_india.csv")
    p.add_argument("--output", default="data/processed/features")
    p.add_argument("--future-output", default="data/processed/future_features")
    p.add_argument("--start", type=int, default=None, help="Optional explicit first year")
    p.add_argument("--end", type=int, default=None, help="Optional explicit last observed year")
    p.add_argument("--window-years", type=int, default=20, help="Recent annual window when start/end omitted")
    p.add_argument("--target", default="NY.GDP.MKTP.CD", help="WDI code: GDP (current US$), reported in US$ trillion")
    p.add_argument("--min-coverage", type=float, default=0.9)
    p.add_argument("--indicators-file", default="config/sector_indicators.txt",
                   help="WDI codes to use as features; pass '' to use every well-covered indicator")
    a = p.parse_args()

    start, end = resolve_year_window(a.input, a.target, a.start, a.end, a.window_years)
    print(f"[transform] using observed target window {start}-{end}")

    spark = SparkSession.builder.appName("gdp_transform").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    df, future = build_feature_tables(spark, a.input, start, end, a.target, a.min_coverage, a.indicators_file or None)
    print(f"[transform] output: {df.count()} rows x {len(df.columns) - 2} features")
    df.coalesce(1).write.mode("overwrite").parquet(a.output)
    future.coalesce(1).write.mode("overwrite").parquet(a.future_output)
    print(f"[transform] wrote future feature row for {end + 1} -> {a.future_output}")
    spark.stop()


if __name__ == "__main__":
    main()
