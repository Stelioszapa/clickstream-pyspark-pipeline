"""Central configuration: paths, pipeline constants and SparkSession factory.

Every tunable can be overridden with an environment variable so that the same
code runs on a laptop (synthetic sample) and on a bigger box / cluster
(full 40M-100M row Kaggle dataset) without edits.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional

from pyspark.sql import SparkSession

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CLICKSTREAM_DATA_DIR", PROJECT_ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"                # raw CSV files (Kaggle or synthetic)
BRONZE_DIR = DATA_DIR / "bronze"          # typed, Snappy Parquet, untouched content
SILVER_DIR = DATA_DIR / "silver"          # validated + enriched (country)
QUARANTINE_DIR = DATA_DIR / "quarantine"  # Dead-Letter Queue (+ error_reason)
GOLD_DIR = DATA_DIR / "gold"              # sessions, funnel, user features

DQ_REPORT_PATH = QUARANTINE_DIR / "_dq_report.json"  # '_' prefix -> ignored by Spark readers
EVENT_LOG_DIR = Path(os.environ.get("SPARK_EVENT_LOG_DIR", PROJECT_ROOT / "spark-events"))
BENCHMARK_DIR = PROJECT_ROOT / "benchmarks" / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"

# --------------------------------------------------------------------------- #
# Pipeline constants
# --------------------------------------------------------------------------- #
VALID_EVENT_TYPES = ("view", "cart", "purchase")
SALT_FACTOR = int(os.environ.get("SALT_FACTOR", 16))
TOP_K = int(os.environ.get("TOP_K", 10))
SESSION_TIMEOUT_SECONDS = int(os.environ.get("SESSION_TIMEOUT_MINUTES", 30)) * 60

# Zipf-skewed country enrichment: ~68% of all users (and hence records) land in
# the first country of the list.
COUNTRIES = (
    "GR", "DE", "FR", "IT", "ES", "NL", "PL", "RO", "PT", "SE",
    "BE", "AT", "CZ", "HU", "BG", "DK", "FI", "IE", "SK", "HR",
)
COUNTRY_TOP_SHARE = float(os.environ.get("COUNTRY_TOP_SHARE", 0.68))

SHUFFLE_PARTITIONS = int(os.environ.get("SHUFFLE_PARTITIONS", 16))


def get_spark(
    app_name: str,
    *,
    aqe: bool = True,
    shuffle_partitions: Optional[int] = None,
    event_log: bool = False,
    extra_conf: Optional[Mapping[str, str]] = None,
) -> SparkSession:
    """Build (or reuse) a SparkSession with the project's defaults.

    Notes
    -----
    * ``spark.driver.memory`` only takes effect when the JVM is launched, i.e.
      for the first session of a Python process.
    * Kryo is enabled for JVM-side serialization (RDD shuffles of JVM objects,
      broadcast, caching). PySpark RDDs carry pickled byte arrays, so Kryo
      mostly helps the DataFrame / broadcast paths - see README trade-offs.
    * ``aqe=False`` is used in the benchmarks to isolate the skew phenomenon.
    """
    parts = shuffle_partitions or SHUFFLE_PARTITIONS
    conf: dict[str, str] = {
        "spark.master": os.environ.get("SPARK_MASTER", "local[*]"),
        "spark.driver.memory": os.environ.get("SPARK_DRIVER_MEMORY", "4g"),
        "spark.sql.shuffle.partitions": str(parts),
        "spark.default.parallelism": str(parts),
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.kryoserializer.buffer.max": "256m",
        "spark.sql.adaptive.enabled": str(aqe).lower(),
        "spark.sql.adaptive.coalescePartitions.enabled": str(aqe).lower(),
        "spark.sql.adaptive.skewJoin.enabled": str(aqe).lower(),
        "spark.sql.parquet.compression.codec": "snappy",
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.files.maxPartitionBytes": "64m",
        "spark.ui.showConsoleProgress": "false",
        # Threshold after which PySpark's Python-side aggregation (groupByKey,
        # reduceByKey combiners) spills to disk.
        "spark.python.worker.memory": os.environ.get("SPARK_PYTHON_WORKER_MEMORY", "512m"),
    }
    if event_log:
        EVENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        conf.update({
            "spark.eventLog.enabled": "true",
            "spark.eventLog.dir": EVENT_LOG_DIR.as_uri(),
            "spark.eventLog.compress": "false",
            "spark.eventLog.rolling.enabled": "false",
        })
    if extra_conf:
        conf.update(extra_conf)

    builder = SparkSession.builder.appName(app_name)
    for key, value in conf.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    # Runtime SQL confs must be re-applied when getOrCreate() reuses a session.
    for key in ("spark.sql.shuffle.partitions", "spark.sql.adaptive.enabled",
                "spark.sql.adaptive.coalescePartitions.enabled",
                "spark.sql.adaptive.skewJoin.enabled"):
        spark.conf.set(key, conf[key])
    return spark
