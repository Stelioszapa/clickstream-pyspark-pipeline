import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Python-side datetimes are converted with the local TZ; align it with
# spark.sql.session.timeZone=UTC so literals in tests mean the same instant.
os.environ["TZ"] = "UTC"
time.tzset()
os.environ.setdefault("SPARK_DRIVER_MEMORY", "2g")
os.environ.setdefault("SPARK_MASTER", "local[2]")


@pytest.fixture(scope="session")
def spark():
    from src.config import get_spark
    session = get_spark("pytest", aqe=False, shuffle_partitions=8)
    yield session
    session.stop()


@pytest.fixture(scope="session")
def silver(spark, tmp_path_factory):
    """~60k synthetic events pushed through the real Raw -> Bronze -> Silver path,
    with strong country skew so salting / hot-key code paths are exercised."""
    from src.generate_synthetic import generate
    from src.ingestion import apply_quality_gate, assign_country, read_raw_csv, to_bronze

    raw_dir = tmp_path_factory.mktemp("raw")
    generate(spark, 60_000, seed=3).coalesce(2).write.mode("overwrite") \
        .option("header", True).csv(str(raw_dir))
    bronze = to_bronze(read_raw_csv(spark, raw_dir), dirty_rate=0.02)
    bronze_dir = tmp_path_factory.mktemp("bronze")
    bronze.write.mode("overwrite").parquet(str(bronze_dir))
    valid, _ = apply_quality_gate(spark.read.parquet(str(bronze_dir)))
    df = assign_country(valid, top_share=0.7).cache()
    df.count()
    yield df
    df.unpersist()
