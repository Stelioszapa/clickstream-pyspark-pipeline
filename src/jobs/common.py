"""Shared schemas and helpers for the three pipeline implementations.

All implementations of a query return a DataFrame with *exactly* the same
schema, so that outputs can be compared row-by-row (tests/test_equivalence.py)
and materialised the same way by the benchmark harness.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, LongType, StringType, StructField,
                               StructType)

from src.config import TOP_K

QUERY_A_KEYS = ("country", "event_type", "category_code")
QUERY_B_KEYS = ("country", "product_id")

QUERY_A_SCHEMA = StructType([
    StructField("country", StringType(), True),
    StructField("event_type", StringType(), True),
    StructField("category_code", StringType(), True),   # NULL is a legitimate group
    StructField("event_count", LongType(), False),
    StructField("revenue", DoubleType(), True),
])

# Purchases per (country, product) BEFORE ranking.
PRODUCT_AGG_SCHEMA = StructType([
    StructField("country", StringType(), True),
    StructField("product_id", LongType(), True),
    StructField("purchase_count", LongType(), False),
    StructField("purchase_revenue", DoubleType(), True),
])

QUERY_B_COLUMNS = ("country", "product_id", "purchase_count", "purchase_revenue", "rank")


# PySpark's ExternalMerger *sorts* keys when it spills to disk, so RDD keys
# must be totally ordered: (country, "view", None) vs (country, "view", "tv")
# raises TypeError in Python 3. NULL categories are therefore encoded with a
# sentinel string inside RDD keys and decoded back when building the output.
NULL_KEY = "\u0000<NULL>"


def enc(value):
    return NULL_KEY if value is None else value


def dec(value):
    return None if value == NULL_KEY else value


def rdd_to_df(spark: SparkSession, rdd, schema: StructType) -> DataFrame:
    """Convert an RDD of plain tuples into a typed DataFrame (no schema inference)."""
    return spark.createDataFrame(rdd, schema=schema, verifySchema=False)


def purchases(silver: DataFrame) -> DataFrame:
    return silver.filter(F.col("event_type") == "purchase")


def rank_top_k(product_agg: DataFrame, k: int = TOP_K) -> DataFrame:
    """Top-K products per country with ``dense_rank`` (ties share a rank, so a
    country may return more than K rows when counts tie - this is the
    deterministic semantics of dense_rank and is identical in all pipelines)."""
    w = Window.partitionBy("country").orderBy(F.desc("purchase_count"))
    return (product_agg
            .withColumn("rank", F.dense_rank().over(w))
            .filter(F.col("rank") <= k)
            .select(*QUERY_B_COLUMNS))


def salted_rank_top_k(product_agg: DataFrame, k: int = TOP_K, salt_factor: int = 16) -> DataFrame:
    """Two-phase Top-K that avoids funnelling a hot country into one window task.

    Phase 1 ranks inside ``(country, salt)`` buckets, where ``salt`` is a hash
    of ``product_id``. Each product's count is already complete, so a product
    whose *global* dense_rank is <= K also has a *local* dense_rank <= K in its
    bucket (the distinct counts above it locally are a subset of the global
    ones). Keeping local rank <= K is therefore lossless, and phase 2 ranks at
    most ``salt_factor * K`` candidate rows per country.
    """
    salted = product_agg.withColumn(
        "_salt", F.pmod(F.xxhash64("product_id"), F.lit(salt_factor)))
    w_local = Window.partitionBy("country", "_salt").orderBy(F.desc("purchase_count"))
    candidates = (salted.withColumn("_local_rank", F.dense_rank().over(w_local))
                        .filter(F.col("_local_rank") <= k)
                        .drop("_local_rank", "_salt"))
    return rank_top_k(candidates, k)
