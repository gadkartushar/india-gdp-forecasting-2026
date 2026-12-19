"""Run with:  python -m unittest discover -s tests -v   (from the project root)"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ingest import clean_wdi_csv  # noqa: E402
from train import train  # noqa: E402
from indicators import read_indicator_list  # noqa: E402
from transform_pandas import build_features  # noqa: E402
from validate import run_checks  # noqa: E402


def synthetic_features(n_years=15, n_features=12, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"year": np.arange(2008, 2008 + n_years)})
    df["target"] = rng.normal(6, 2, n_years)
    for i in range(n_features):
        df[f"IND{i}_lag1"] = rng.normal(0, 1, n_years)
    df["NY_GDP_MKTP_KD_ZG_lag1"] = df["target"].shift(1).bfill()
    return df


class ValidateTests(unittest.TestCase):
    def test_good_data_passes(self):
        self.assertTrue(all(c["passed"] for c in run_checks(synthetic_features())))

    def test_duplicate_year_fails(self):
        df = synthetic_features()
        df.loc[1, "year"] = df.loc[0, "year"]
        failed = {c["name"] for c in run_checks(df) if not c["passed"]}
        self.assertIn("no_duplicate_years", failed)

    def test_null_target_fails(self):
        df = synthetic_features()
        df.loc[3, "target"] = np.nan
        failed = {c["name"] for c in run_checks(df) if not c["passed"]}
        self.assertIn("target_not_null", failed)

    def test_gap_in_years_fails(self):
        df = synthetic_features().drop(index=5).reset_index(drop=True)
        failed = {c["name"] for c in run_checks(df) if not c["passed"]}
        self.assertIn("no_missing_years", failed)


class IngestTests(unittest.TestCase):
    def test_header_rows_removed(self):
        raw = ('"Data Source","World Development Indicators",\n\n"Last Updated Date","2025-01-01",\n\n'
               '"Country Name","Country Code","Indicator Name","Indicator Code","2020","2021",\n'
               '"India","IND","GDP growth","NY.GDP.MKTP.KD.ZG","-5.8","9.7",\n')
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "in.csv"), Path(d, "out.csv")
            src.write_text(raw)
            self.assertEqual(clean_wdi_csv(str(src), str(dst)), 1)
            self.assertTrue(dst.read_text().startswith('"Country Name"'))

    def test_wrong_file_raises(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "bad.csv")
            src.write_text("a,b\n1,2\n")
            with self.assertRaises(ValueError):
                clean_wdi_csv(str(src), str(Path(d, "o.csv")))


class TrainTests(unittest.TestCase):
    def test_train_returns_metrics(self):
        model, m = train(synthetic_features())
        for key in ("test_mae", "test_rmse", "baseline_mae_last_year_growth", "best_model"):
            self.assertIn(key, m)
        self.assertTrue(np.isfinite(m["test_mae"]))
        self.assertLess(m["train_years"][1], m["test_years"][0])  # no leakage across time


def synthetic_wdi(years=range(2005, 2023), seed=1):
    """WDI-shaped wide table. Random numbers - only for testing the code, never for results."""
    rng = np.random.default_rng(seed)
    codes = ["NY.GDP.MKTP.KD.ZG", "NV.AGR.TOTL.KD.ZG", "NV.IND.TOTL.KD.ZG", "NV.SRV.TOTL.KD.ZG", "SPARSE.IND", "OTHER.IND"]
    rows = []
    for c in codes:
        vals = rng.normal(5, 2, len(years))
        row = {"Country Name": "India", "Indicator Code": c, **{str(y): v for y, v in zip(years, vals)}}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.loc[df["Indicator Code"] == "SPARSE.IND", [str(y) for y in years][:12]] = np.nan  # mostly missing
    return df


class SectorTransformTests(unittest.TestCase):
    def test_indicator_file_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "ind.txt")
            f.write_text("# comment\nNY.GDP.MKTP.KD.ZG  # target\n\nNV.AGR.TOTL.KD.ZG\nNV.AGR.TOTL.KD.ZG\n")
            self.assertEqual(read_indicator_list(str(f)), ["NY.GDP.MKTP.KD.ZG", "NV.AGR.TOTL.KD.ZG"])

    def test_transform_filters_and_lags(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "ind.txt")
            f.write_text("NY.GDP.MKTP.KD.ZG\nNV.AGR.TOTL.KD.ZG\nNV.IND.TOTL.KD.ZG\nSPARSE.IND\nNOT.IN.FILE\n")
            out = build_features(synthetic_wdi(), 2008, 2022, "NY.GDP.MKTP.KD.ZG", 0.9, str(f))
        self.assertEqual(len(out), 14)                      # 15 years minus the first (lag) row
        self.assertNotIn("SPARSE_IND_lag1", out.columns)    # sparse indicator dropped
        self.assertIn("NV_AGR_TOTL_KD_ZG_lag1", out.columns)
        self.assertEqual(out["year"].iloc[0], 2009)

    def test_end_to_end_validate_and_train(self):
        out = build_features(synthetic_wdi(), 2005, 2022, "NY.GDP.MKTP.KD.ZG", 0.5, None)
        self.assertTrue(all(c["passed"] for c in run_checks(out, min_rows=8, min_features=3)))
        _, m = train(out)
        self.assertTrue(np.isfinite(m["test_mae"]))


if __name__ == "__main__":
    unittest.main()
