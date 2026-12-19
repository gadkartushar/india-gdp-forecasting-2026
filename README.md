# India GDP Forecasting Platform

An updated college project that predicts India's national GDP in US$ trillions, uses World Bank sector indicators, compares the original Linear Regression approach with Ridge and Random Forest, and displays the results on a web dashboard.

## Pipeline

```text
World Bank WDI CSV
        -> India-only ingestion
        -> sector feature transform
        -> data-quality validation
        -> model comparison and backtest
        -> 2026-2027 projections
        -> Django dashboard
```

- **GDP target:** World Bank GDP (current US$), converted to US$ trillion.
- **Sector inputs:** agriculture, industry, manufacturing, services, ICT service exports, GDP growth, sector shares, employment, trade, and investment indicators where available.
- **Models:** Linear Regression, Ridge, and Random Forest. Time-series cross-validation selects the model; no random row split is used.
- **2024-2025:** historical one-step-ahead backtests compared with observed GDP.
- **2026-2027:** conditional model projections using the latest known sector inputs. Since future sector data does not exist yet, sector predictors are held at their latest observed values; GDP is projected recursively.
- **Dashboard:** reads saved metrics and predictions, rather than retraining on each page request.

The old report sums three custom columns (business, agriculture, and IT) and labels the result in crores. This version preserves the 2024 focus, Linear Regression option, and web presentation, while using a consistent national GDP measure and a broader sector feature set from World Bank WDI.

## Windows setup

Use Python 3.11 and Java 17. In PowerShell, from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
java -version
```

Download the [World Bank World Development Indicators bulk CSV](https://datatopics.worldbank.org/world-development-indicators/), extract `WDICSV.csv`, and save it as `data/incoming/wdi_india.csv`. The ingest step keeps India rows from the bulk file. GDP and the current-US-dollar sector series are converted from dollars to trillions by dividing by 1,000,000,000,000.

Run the project stages in order:

```powershell
python src/ingest.py --src data/incoming/wdi_india.csv --dst data/raw/wdi_india.csv
python src/transform_pandas.py
python src/validate.py --input data/processed/features.csv
python src/train.py --input data/processed/features.csv --future-input data/processed/future_features.csv --backtest-years 2 --forecast-years 2
python manage.py runserver
```

Open `http://127.0.0.1:8000`. The backtest covers 2024 and 2025; the forecast table also includes model projections for 2026 and 2027.

On Windows, use the Pandas transform shown above to avoid Spark's `winutils.exe` requirement when writing Parquet. On Linux, the equivalent commands are:

```bash
python src/transform_spark.py
python src/validate.py --input data/processed/features
python src/train.py --input data/processed/features --future-input data/processed/future_features --backtest-years 2 --forecast-years 2
```

## Docker and Airflow

Put the WDI CSV at `data/incoming/wdi_india.csv`, then run:

```powershell
docker compose up --build
```

Open Airflow at `http://127.0.0.1:8080`, trigger the `gdp_pipeline` DAG, and view the dashboard at `http://127.0.0.1:8000`.

## Interpretation

- 2024-2025 are historical backtests. The backtest model is fit on earlier years, then compared with the actual GDP for each held-out year.
- 2026-2027 are estimates, not World Bank forecasts or actuals. The model assumes sector indicators remain at their latest observed levels; the GDP lag is updated using each predicted GDP value.
- GDP is in current US dollars, so the series reflects price changes and exchange-rate movements as well as economic growth.
- MAE and RMSE are in US$ trillion. R² for a two-year backtest is a small-sample statistic and should be interpreted cautiously.
- The feature period defaults to the latest 20 years with target data. With data through 2025, one-year lags yield at most 19 historical feature rows.
- Missing GDP target values are never filled. Predictor gaps are forward-filled only.
- This is an academic project, not an official economic forecast. Keep the future-sector assumption visible when presenting 2026-2027 values.

See [`SAMPLE_OUTPUT.md`](SAMPLE_OUTPUT.md) for the output structure. Sample placeholders are not computed results.
