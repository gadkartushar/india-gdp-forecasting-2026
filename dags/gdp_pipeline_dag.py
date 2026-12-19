"""Airflow DAG: ingest -> transform (PySpark) -> validate -> train."""
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = os.environ.get("PROJECT_DIR", "/opt/project")
RAW_DOWNLOAD = f"{PROJECT}/data/incoming/wdi_india.csv"  # the CSV you downloaded from World Bank

default_args = {"owner": "tushar", "retries": 2, "retry_delay": timedelta(minutes=2)}

with DAG(
    dag_id="gdp_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,          # trigger manually from the Airflow UI
    catchup=False,
    default_args=default_args,
    tags=["gdp", "pyspark"],
) as dag:
    ingest = BashOperator(
        task_id="ingest",
        bash_command=f"cd {PROJECT} && python src/ingest.py --src {RAW_DOWNLOAD} --dst data/raw/wdi_india.csv",
    )
    transform = BashOperator(
        task_id="transform_spark",
        bash_command=f"cd {PROJECT} && python src/transform_spark.py",
    )
    validate = BashOperator(
        task_id="validate",
        bash_command=f"cd {PROJECT} && python src/validate.py",
    )
    train = BashOperator(
        task_id="train_model",
        bash_command=(
            f"cd {PROJECT} && python src/train.py "
            "--input data/processed/features "
            "--future-input data/processed/future_features "
            "--backtest-years 2 --forecast-years 2"
        ),
    )

    ingest >> transform >> validate >> train
