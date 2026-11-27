"""Map-side combining - ``reduceByKey`` / ``aggregateByKey`` vs Catalyst ``groupBy().agg()``.

``count`` and ``sum`` are *algebraic* aggregates: the per-key state
``(n, s)`` can be merged with an associative and commutative operator
``(n1, s1) ⊕ (n2, s2) = (n1 + n2, s1 + s2)``. Spark therefore pre-aggregates
inside every map task (the *combiner*) and ships at most ONE record per
(key, map task) through the shuffle instead of one record per event.

Three implementations are provided:

* ``rdd_reduce``    - ``reduceByKey`` on ``(1, price)`` pairs.
* ``rdd_aggregate`` - ``aggregateByKey`` with an explicit zero value,
                      ``seqOp`` (fold a price into the state) and
                      ``combOp`` (merge two states).
* ``dataframe``     - ``groupBy().agg()``; Catalyst plans
                      ``HashAggregate(partial) -> Exchange -> HashAggregate(final)``
                      running in the JVM on UnsafeRows (no Python round trip).

Usage:
    python -m src.jobs.combiner_pipeline --variant dataframe [--aqe]
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import TOP_K
from src.jobs.common import (dec, enc, PRODUCT_AGG_SCHEMA, QUERY_A_KEYS, QUERY_A_SCHEMA,
                             QUERY_B_KEYS, purchases, rank_top_k, rdd_to_df)
from src.jobs.runner import num_partitions, run_cli

IMPLS = ("rdd_reduce", "rdd_aggregate", "dataframe")


# Associative & commutative merge of (count, sum) states.
def _merge(a: tuple[int, float], b: tuple[int, float]) -> tuple[int, float]:
    return a[0] + b[0], a[1] + b[1]


def _seq(acc: tuple[int, float], price: float) -> tuple[int, float]:
    return acc[0] + 1, acc[1] + price


def _aggregate_pairs(spark: SparkSession, pairs, impl: str):
    """pairs: RDD[(key, price)] -> RDD[(key, (count, sum))] with map-side combine."""
    n = num_partitions(spark)
    if impl == "rdd_reduce":
        return pairs.mapValues(lambda p: (1, p)).reduceByKey(_merge, numPartitions=n)
    if impl == "rdd_aggregate":
        return pairs.aggregateByKey((0, 0.0), _seq, _merge, numPartitions=n)
    raise ValueError(impl)


def query_a(spark: SparkSession, silver: DataFrame, impl: str = "dataframe") -> DataFrame:
    if impl == "dataframe":
        return (silver.groupBy(*QUERY_A_KEYS)
                .agg(F.count(F.lit(1)).alias("event_count"), F.sum("price").alias("revenue"))
                .select(*QUERY_A_SCHEMA.fieldNames()))
    pairs = (silver.select(*QUERY_A_KEYS, "price").rdd
             .map(lambda r: ((r[0], r[1], enc(r[2])), r[3])))
    agg = _aggregate_pairs(spark, pairs, impl)
    return rdd_to_df(spark, agg.map(lambda kv: (kv[0][0], kv[0][1], dec(kv[0][2]), *kv[1])), QUERY_A_SCHEMA)


def product_purchases(spark: SparkSession, silver: DataFrame, impl: str = "dataframe") -> DataFrame:
    buys = purchases(silver)
    if impl == "dataframe":
        return (buys.groupBy(*QUERY_B_KEYS)
                .agg(F.count(F.lit(1)).alias("purchase_count"),
                     F.sum("price").alias("purchase_revenue")))
    pairs = buys.select(*QUERY_B_KEYS, "price").rdd.map(lambda r: ((r[0], r[1]), r[2]))
    agg = _aggregate_pairs(spark, pairs, impl)
    return rdd_to_df(spark, agg.map(lambda kv: (*kv[0], *kv[1])), PRODUCT_AGG_SCHEMA)


def query_b(spark: SparkSession, silver: DataFrame, impl: str = "dataframe", k: int = TOP_K) -> DataFrame:
    return rank_top_k(product_purchases(spark, silver, impl), k)


VARIANTS = {
    "dataframe": {"impl": "dataframe"},
    "rdd_reduceByKey": {"impl": "rdd_reduce"},
    "rdd_aggregateByKey": {"impl": "rdd_aggregate"},
}

if __name__ == "__main__":
    run_cli("combiner", query_a, query_b, VARIANTS)
