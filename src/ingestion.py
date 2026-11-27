"""Stage 1 - Raw CSV -> Bronze -> Data Quality Gate -> Silver / Quarantine (DLQ).

Flow
----
1. **Raw -> Bronze**: CSV read with a strict ``StructType`` in PERMISSIVE mode.
   Rows whose fields cannot be cast (e.g. ``price = "N/A"``, broken timestamps,
   missing columns) are *kept* and the original line is preserved in
   ``_corrupt_record`` - nothing is silently dropped. Optionally, controlled
   defects are injected (``--dirty-rate``) to exercise the gate on the real
   dataset too. Output: Snappy Parquet.
2. **Bronze -> Silver / Quarantine**: every validation rule is evaluated on
   every row; failing rule names are concatenated into ``error_reason``.
   Valid rows are enriched with a Zipf-skewed ``country`` and written to Silver,
   invalid rows go to the Dead-Letter Queue together with their reasons.
3. A JSON report with rejection statistics is written to
   ``data/quarantine/_dq_report.json``.

Usage:
    python -m src.ingestion [--raw data/raw] [--dirty-rate 0.01] [--top-share 0.68]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, LongType, StringType, StructField,
                               StructType, TimestampType)

from src.config import (BRONZE_DIR, COUNTRIES, COUNTRY_TOP_SHARE, DQ_REPORT_PATH,
                        QUARANTINE_DIR, RAW_DIR, SILVER_DIR, VALID_EVENT_TYPES,
                        get_spark)

CORRUPT_COL = "_corrupt_record"

RAW_SCHEMA = StructType([
    StructField("event_time", TimestampType(), True),
    StructField("event_type", StringType(), True),
    StructField("product_id", LongType(), True),
    StructField("category_id", LongType(), True),
    StructField("category_code", StringType(), True),
    StructField("brand", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("user_id", LongType(), True),
    StructField("user_session", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])
BUSINESS_COLUMNS = [f.name for f in RAW_SCHEMA.fields if f.name != CORRUPT_COL]

# (rule name, predicate that is TRUE when the row VIOLATES the rule).
# Order matters only for ``primary_reason`` (first violated rule).
def quality_rules() -> list[tuple[str, Column]]:
    """Validation rules, built lazily (Columns need an active SparkContext)."""
    return [
        ("malformed_row", F.col(CORRUPT_COL).isNotNull()),
        ("null_event_time", F.col("event_time").isNull()),
        ("null_user_id", F.col("user_id").isNull()),
        ("null_product_id", F.col("product_id").isNull()),
        ("invalid_event_type", F.col("event_type").isNull()
                               | ~F.col("event_type").isin(*VALID_EVENT_TYPES)),
        ("non_positive_price", F.col("price").isNull() | (F.col("price") <= 0)),
    ]


RULE_NAMES = ("malformed_row", "null_event_time", "null_user_id", "null_product_id",
              "invalid_event_type", "non_positive_price")

DEFECT_TYPES = ("null_user_id", "null_product_id", "negative_price", "invalid_event_type")


# --------------------------------------------------------------------------- #
# Raw -> Bronze
# --------------------------------------------------------------------------- #
def read_raw_csv(spark: SparkSession, path: str | Path) -> DataFrame:
    """Read raw CSV(s) with schema enforcement; corrupt lines are preserved."""
    return (
        spark.read.schema(RAW_SCHEMA)
        .option("header", True)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_COL)
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss z")
        .option("enforceSchema", True)
        .csv(str(path))
    )


def inject_defects(df: DataFrame, rate: float, seed: int = 7) -> DataFrame:
    """Controlled dirty-data injection (simulates upstream corruption).

    A fraction ``rate`` of rows receives exactly one defect from
    ``DEFECT_TYPES``; the column ``_injected_defect`` records which one so the
    gate's recall can be verified. ``rate=0`` leaves data untouched.
    """
    if rate <= 0:
        return df.withColumn("_injected_defect", F.lit(None).cast("string"))
    hit = F.rand(seed) < rate
    kind = F.floor(F.rand(seed + 1) * len(DEFECT_TYPES)).cast("int")
    defect = F.when(hit, F.element_at(F.array(*[F.lit(d) for d in DEFECT_TYPES]), kind + 1))
    df = df.withColumn("_injected_defect", defect)
    d = F.col("_injected_defect")
    return (
        df.withColumn("user_id", F.when(d == "null_user_id", F.lit(None).cast("long")).otherwise(F.col("user_id")))
          .withColumn("product_id", F.when(d == "null_product_id", F.lit(None).cast("long")).otherwise(F.col("product_id")))
          .withColumn("price", F.when(d == "negative_price", -F.abs(F.col("price")) - 1.0).otherwise(F.col("price")))
          .withColumn("event_type", F.when(d == "invalid_event_type", F.lit("remove_from_cart")).otherwise(F.col("event_type")))
    )


def to_bronze(raw: DataFrame, dirty_rate: float = 0.0, seed: int = 7) -> DataFrame:
    """Attach lineage metadata and (optionally) inject controlled defects."""
    df = (raw.withColumn("_source_file", F.col("_metadata.file_name"))
             .withColumn("_ingested_at", F.current_timestamp()))
    return inject_defects(df, dirty_rate, seed)


# --------------------------------------------------------------------------- #
# Data Quality Gate
# --------------------------------------------------------------------------- #
def with_error_reason(df: DataFrame) -> DataFrame:
    """Add ``error_reason`` (';'-joined violated rules, NULL when valid)."""
    reasons = [F.when(pred, F.lit(name)) for name, pred in quality_rules()]
    joined = F.concat_ws(";", *reasons)  # concat_ws skips NULLs
    return df.withColumn("error_reason", F.when(joined != "", joined))


def apply_quality_gate(bronze: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Split Bronze rows into ``(valid, quarantine)``.

    The two outputs are a disjoint, exhaustive partition of the input
    (``valid.count() + quarantine.count() == bronze.count()``).
    """
    flagged = with_error_reason(bronze)
    valid = flagged.filter(F.col("error_reason").isNull()).select(*BUSINESS_COLUMNS)
    quarantine = (
        flagged.filter(F.col("error_reason").isNotNull())
        .withColumn("primary_reason", F.split("error_reason", ";").getItem(0))
        .withColumn("quarantined_at", F.current_timestamp())
    )
    return valid, quarantine


# --------------------------------------------------------------------------- #
# Controlled skew: Zipf country enrichment
# --------------------------------------------------------------------------- #
def zipf_exponent_for_top_share(k: int, top_share: float) -> float:
    """Solve for s such that p_1 = 1 / H_{k,s} == top_share (bisection)."""
    if top_share <= 1.0 / k:
        return 0.0  # uniform
    lo, hi = 0.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p1 = 1.0 / sum(1.0 / (i ** mid) for i in range(1, k + 1))
        lo, hi = (mid, hi) if p1 < top_share else (lo, mid)
    return (lo + hi) / 2


def zipf_probabilities(k: int, top_share: float) -> list[float]:
    s = zipf_exponent_for_top_share(k, top_share)
    w = [1.0 / (i ** s) for i in range(1, k + 1)]
    total = sum(w)
    return [x / total for x in w]


def assign_country(df: DataFrame, top_share: float = COUNTRY_TOP_SHARE,
                   countries: tuple[str, ...] = COUNTRIES, salt: int = 2024) -> DataFrame:
    """Deterministically map each ``user_id`` to a Zipf-distributed country.

    The mapping is a pure function of ``user_id`` (hash -> uniform -> inverse
    CDF), so a user always has the same country, re-runs are reproducible and
    no join / broadcast is needed.
    """
    probs = zipf_probabilities(len(countries), top_share)
    u = F.pmod(F.xxhash64(F.col("user_id"), F.lit(salt)), F.lit(1_000_000)) / 1_000_000.0
    expr, cdf = None, 0.0
    for country, p in zip(countries[:-1], probs[:-1]):
        cdf += p
        expr = (F.when(u < cdf, country) if expr is None else expr.when(u < cdf, country))
    expr = expr.otherwise(countries[-1])
    return df.withColumn("country", expr)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_report(spark: SparkSession, raw_rows: int, elapsed: float) -> dict:
    silver = spark.read.parquet(str(SILVER_DIR))
    quarantine = spark.read.parquet(str(QUARANTINE_DIR))
    n_valid, n_bad = silver.count(), quarantine.count()
    by_reason = {r["reason"]: r["n"] for r in
                 quarantine.select(F.explode(F.split("error_reason", ";")).alias("reason"))
                           .groupBy("reason").agg(F.count("*").alias("n")).collect()}
    by_primary = {r["primary_reason"]: r["n"] for r in
                  quarantine.groupBy("primary_reason").agg(F.count("*").alias("n")).collect()}
    injected = {r["_injected_defect"]: r["n"] for r in
                quarantine.filter(F.col("_injected_defect").isNotNull())
                          .groupBy("_injected_defect").agg(F.count("*").alias("n")).collect()}
    countries = (silver.groupBy("country").count().orderBy(F.desc("count")).collect())
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "raw_rows": raw_rows,
        "silver_rows": n_valid,
        "quarantine_rows": n_bad,
        "quarantine_rate_pct": round(100.0 * n_bad / max(raw_rows, 1), 4),
        "violations_by_rule": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
        "quarantine_by_primary_reason": dict(sorted(by_primary.items(), key=lambda kv: -kv[1])),
        "injected_defects_caught": injected,
        "silver_country_share_pct": {r["country"]: round(100.0 * r["count"] / max(n_valid, 1), 2)
                                     for r in countries},
    }


def run(spark: SparkSession, raw_path: str | Path = RAW_DIR, dirty_rate: float = 0.01,
        top_share: float = COUNTRY_TOP_SHARE, seed: int = 7) -> dict:
    t0 = time.perf_counter()

    # 1) Raw -> Bronze (typed, Snappy Parquet). The raw DataFrame must not be
    #    queried for _corrupt_record alone (Spark restriction), so we persist
    #    the full row set to Bronze first.
    raw = read_raw_csv(spark, raw_path)
    to_bronze(raw, dirty_rate, seed).write.mode("overwrite").parquet(str(BRONZE_DIR))
    bronze = spark.read.parquet(str(BRONZE_DIR))
    raw_rows = bronze.count()

    # 2) Quality gate -> Silver (+ country) / Quarantine
    valid, quarantine = apply_quality_gate(bronze)
    assign_country(valid, top_share).write.mode("overwrite").parquet(str(SILVER_DIR))
    quarantine.write.mode("overwrite").parquet(str(QUARANTINE_DIR))

    # 3) Report
    report = build_report(spark, raw_rows, time.perf_counter() - t0)
    DQ_REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=str(RAW_DIR), help="CSV file, directory or glob")
    parser.add_argument("--dirty-rate", type=float, default=0.01,
                        help="fraction of rows receiving an injected defect (0 disables)")
    parser.add_argument("--top-share", type=float, default=COUNTRY_TOP_SHARE,
                        help="share of users mapped to the hottest country")
    args = parser.parse_args()

    spark = get_spark("ingestion")
    report = run(spark, args.raw, args.dirty_rate, args.top_share)
    print(json.dumps(report, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
