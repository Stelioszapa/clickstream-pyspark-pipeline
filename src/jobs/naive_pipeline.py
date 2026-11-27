"""Baseline pipeline - RDD ``groupByKey()`` with NO map-side pre-aggregation.

Every single Silver record crosses the network during the shuffle, and all
values of a key are materialised in one Python worker of one reduce task.
With a Zipf-skewed ``country`` the hottest key, e.g.
``(GR, view, NULL-category)``, holds ~20% of all rows, so its reduce task
becomes a straggler and spills to disk.

Usage:
    python -m src.jobs.naive_pipeline          # writes data/gold/benchmarks/naive_*
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from src.config import TOP_K
from src.jobs.common import (dec, enc, PRODUCT_AGG_SCHEMA, QUERY_A_SCHEMA, purchases,
                             rank_top_k, rdd_to_df)
from src.jobs.runner import num_partitions, run_cli


def _count_and_sum(values) -> tuple[int, float]:
    # ``values`` is a ResultIterable holding *all* prices of the key.
    n, s = 0, 0.0
    for v in values:
        n += 1
        s += v
    return n, s


def query_a(spark: SparkSession, silver: DataFrame) -> DataFrame:
    """count(*) and sum(price) per (country, event_type, category_code)."""
    pairs = (silver.select("country", "event_type", "category_code", "price").rdd
             .map(lambda r: ((r[0], r[1], enc(r[2])), r[3])))
    grouped = pairs.groupByKey(numPartitions=num_partitions(spark))
    result = grouped.map(lambda kv: (kv[0][0], kv[0][1], dec(kv[0][2]), *_count_and_sum(kv[1])))
    return rdd_to_df(spark, result, QUERY_A_SCHEMA)


def query_b(spark: SparkSession, silver: DataFrame, k: int = TOP_K) -> DataFrame:
    """Top-K purchased products per country (dense_rank window)."""
    pairs = (purchases(silver).select("country", "product_id", "price").rdd
             .map(lambda r: ((r[0], r[1]), r[2])))
    grouped = pairs.groupByKey(numPartitions=num_partitions(spark))
    product_agg = grouped.map(lambda kv: (kv[0][0], kv[0][1], *_count_and_sum(kv[1])))
    return rank_top_k(rdd_to_df(spark, product_agg, PRODUCT_AGG_SCHEMA), k)


VARIANTS = {"rdd_groupByKey": {}}

if __name__ == "__main__":
    run_cli("naive", query_a, query_b, VARIANTS)
