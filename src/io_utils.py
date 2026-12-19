from pathlib import Path

import pandas as pd


def read_table(path: str) -> pd.DataFrame:
    """Read a CSV file, a parquet file, or a Spark parquet directory."""
    p = Path(path)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return pd.read_parquet(p)
