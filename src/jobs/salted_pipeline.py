"""Two-phase *salted* aggregation for skewed keys.

Phase 1 - aggregate on ``(key, salt)`` with ``salt ∈ [0, N)``: the hot key is
          split into N sub-keys that hash to (up to) N different reduce tasks.
Phase 2 - drop the salt and merge the N partial states per key.

This is correct only because the partial state ``(count, sum)`` is algebraic
(associative + commutative merge) - see README "Engineering trade-offs".

Implementations
---------------
* ``rdd``        - phase 1 uses ``groupByKey`` (i.e. the *naive* pipeline +
                   salting) so the effect of salting is isolated from the
                   effect of map-side combining.
* ``dataframe``  - phase 1/2 are ``groupBy().agg()`` (combiner pipeline +
                   salting). Salt = hash of record fields (deterministic).
* ``dataframe`` with ``mode="hot"`` - *selective* salting: only keys whose
                   sampled share exceeds ``1 / shuffle_partitions`` get salted;
                   cold keys keep salt 0 and avoid the fan-out cost.

Query B: phase-1/2 salted aggregation of purchases per (country, product),
followed by the two-phase salted Top-K (``common.salted_rank_top_k``) so the
hot country is not funnelled into a single window task either.

Usage:
    python -m src.jobs.salted_pipeline --variant dataframe            # AQE off
    python -m src.jobs.salted_pipeline --variant dataframe --aqe      # AQE on
"""
from __future__ import annotations

import random

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import SALT_FACTOR, TOP_K
from src.jobs.common import (dec, enc, PRODUCT_AGG_SCHEMA, QUERY_A_KEYS, QUERY_A_SCHEMA,
                             QUERY_B_KEYS, purchases, rdd_to_df,
                             salted_rank_top_k)
from src.jobs.runner import num_partitions, run_cli

_NULL_TOKEN = "\u0000"


# --------------------------------------------------------------------------- #
# Salt expressions
# --------------------------------------------------------------------------- #
def _record_salt(salt_factor: int) -> Column:
    """Deterministic per-record salt in [0, salt_factor)."""
    return F.pmod(F.xxhash64("user_id", "event_time", "product_id", "user_session"),
                  F.lit(salt_factor)).cast("int")


def _key_string(keys: tuple[str, ...]) -> Column:
    return F.concat_ws("\u0001", *[F.coalesce(F.col(k).cast("string"), F.lit(_NULL_TOKEN)) for k in keys])


def detect_hot_keys(df: DataFrame, keys: tuple[str, ...], threshold_share: float,
                    fraction: float = 0.01, seed: int = 11) -> list[str]:
    """Keys whose share in a Bernoulli sample exceeds ``threshold_share``."""
    sample = df.sample(fraction=fraction, seed=seed).select(_key_string(keys).alias("_k"))
    total = sample.count()
    if total == 0:
        return []
    rows = (sample.groupBy("_k").count()
                  .filter(F.col("count") >= threshold_share * total).collect())
    return [r["_k"] for r in rows]


def add_salt(df: DataFrame, keys: tuple[str, ...], salt_factor: int, mode: str,
             spark: SparkSession) -> DataFrame:
    if mode == "all":
        return df.withColumn("_salt", _record_salt(salt_factor))
    if mode == "hot":
        hot = detect_hot_keys(df, keys, threshold_share=1.0 / num_partitions(spark))
        if not hot:
            return df.withColumn("_salt", F.lit(0))
        return df.withColumn(
            "_salt", F.when(_key_string(keys).isin(hot), _record_salt(salt_factor)).otherwise(F.lit(0)))
    raise ValueError(mode)


# --------------------------------------------------------------------------- #
# Generic two-phase aggregation
# --------------------------------------------------------------------------- #
def _two_phase_dataframe(df: DataFrame, keys: tuple[str, ...], count_name: str,
                         sum_name: str, salt_factor: int, mode: str,
                         spark: SparkSession) -> DataFrame:
    needed = list(dict.fromkeys([*keys, "price", "user_id", "event_time", "product_id", "user_session"]))
    salted = add_salt(df.select(*needed), keys, salt_factor, mode, spark)
    phase1 = (salted.groupBy(*keys, "_salt")
                    .agg(F.count(F.lit(1)).alias("_n"), F.sum("price").alias("_s")))
    return (phase1.groupBy(*keys)
                  .agg(F.sum("_n").cast("long").alias(count_name), F.sum("_s").alias(sum_name)))


def _salted_partition_mapper(salt_factor: int):
    def mapper(index, rows):
        rng = random.Random(index)          # reproducible per partition
        for key, price in rows:
            yield (key, rng.randrange(salt_factor)), price
    return mapper


def _partial(kv):
    (key, _salt), values = kv
    n, s = 0, 0.0
    for v in values:
        n += 1
        s += v
    return key, (n, s)


def _two_phase_rdd(spark: SparkSession, pairs, salt_factor: int):
    """pairs: RDD[(key, price)] -> RDD[(key, (count, sum))]."""
    n = num_partitions(spark)
    phase1 = (pairs.mapPartitionsWithIndex(_salted_partition_mapper(salt_factor))
                   .groupByKey(numPartitions=n)          # no combiner: isolate salting
                   .map(_partial))
    return phase1.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]), numPartitions=n)


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #
def query_a(spark: SparkSession, silver: DataFrame, impl: str = "dataframe",
            salt_factor: int = SALT_FACTOR, mode: str = "all") -> DataFrame:
    if impl == "dataframe":
        return _two_phase_dataframe(silver, QUERY_A_KEYS, "event_count", "revenue",
                                    salt_factor, mode, spark).select(*QUERY_A_SCHEMA.fieldNames())
    pairs = silver.select(*QUERY_A_KEYS, "price").rdd.map(lambda r: ((r[0], r[1], enc(r[2])), r[3]))
    agg = _two_phase_rdd(spark, pairs, salt_factor)
    return rdd_to_df(spark, agg.map(lambda kv: (kv[0][0], kv[0][1], dec(kv[0][2]), *kv[1])), QUERY_A_SCHEMA)


def query_b(spark: SparkSession, silver: DataFrame, impl: str = "dataframe",
            salt_factor: int = SALT_FACTOR, mode: str = "all", k: int = TOP_K) -> DataFrame:
    buys = purchases(silver)
    if impl == "dataframe":
        product_agg = _two_phase_dataframe(buys, QUERY_B_KEYS, "purchase_count",
                                           "purchase_revenue", salt_factor, mode, spark)
    else:
        pairs = buys.select(*QUERY_B_KEYS, "price").rdd.map(lambda r: ((r[0], r[1]), r[2]))
        agg = _two_phase_rdd(spark, pairs, salt_factor)
        product_agg = rdd_to_df(spark, agg.map(lambda kv: (*kv[0], *kv[1])), PRODUCT_AGG_SCHEMA)
    return salted_rank_top_k(product_agg, k, salt_factor)


VARIANTS = {
    "dataframe": {"impl": "dataframe", "mode": "all"},
    "dataframe_hot": {"impl": "dataframe", "mode": "hot"},
    "rdd": {"impl": "rdd"},
}

if __name__ == "__main__":
    run_cli("salted", query_a, query_b, VARIANTS)
