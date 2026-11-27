"""Stage 3 - Sessionization, Conversion Funnel & User-level ML Feature Store (Gold).

Outputs (``data/gold/``):

* ``sessions/``       one row per reconstructed session (30-min inactivity rule)
* ``funnel/``         View -> Cart -> Purchase conversion per (country, category)
* ``user_features/``  one row per ``user_id`` - model-ready feature table
* ``user_training_set/`` (only with ``--label-cutoff``) features computed on
  events *before* the cutoff + label ``purchased_after_cutoff`` computed on
  events *after* it - a leakage-free supervised set.

Sessionization
--------------
Kaggle's ``user_session`` id is ignored on purpose: sessions are rebuilt from
behaviour. For each user, events are ordered by time and
``gap = event_time - lag(event_time)``; a new session starts when the gap is
NULL (first event) or strictly greater than 30 minutes. A running
``sum(new_session_flag)`` over the same window gives the session sequence.

Funnel definition
-----------------
Per (session, country, category_code) we flag the presence of view / cart /
purchase events. Stages are *nested* so that rates are in [0, 1]:

    viewed    = has_view
    carted    = has_view AND has_cart
    purchased = has_view AND has_cart AND has_purchase

    view_to_cart_rate     = carted / viewed
    cart_to_purchase_rate = purchased / carted

Loose (non-nested) session counts are kept as extra columns because the
real dataset contains purchases without a logged cart event.

Usage:
    python -m src.analytics_and_features [--label-cutoff 2019-10-24]
"""
from __future__ import annotations

import argparse
import time

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.config import GOLD_DIR, SESSION_TIMEOUT_SECONDS, SILVER_DIR, get_spark

UNKNOWN_CATEGORY = "unknown"


# --------------------------------------------------------------------------- #
# Sessionization
# --------------------------------------------------------------------------- #
def sessionize(events: DataFrame, timeout_seconds: int = SESSION_TIMEOUT_SECONDS) -> DataFrame:
    """Add ``session_seq`` and ``session_id`` to every event."""
    w = Window.partitionBy("user_id").orderBy("event_time", "event_type", "product_id")
    ts = F.col("event_time").cast("long")
    gap = ts - F.lag(ts).over(w)
    flagged = events.withColumn(
        "_new_session", F.when(gap.isNull() | (gap > timeout_seconds), 1).otherwise(0))
    w_cum = w.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    return (flagged
            .withColumn("session_seq", F.sum("_new_session").over(w_cum).cast("int"))
            .withColumn("session_id", F.concat_ws("-", F.col("user_id").cast("string"),
                                                  F.col("session_seq").cast("string")))
            .drop("_new_session"))


def build_sessions(sessionized: DataFrame) -> DataFrame:
    """One row per session with duration and event-type counts."""
    is_ = lambda t: F.when(F.col("event_type") == t, 1).otherwise(0)  # noqa: E731
    return (sessionized.groupBy("user_id", "session_seq", "session_id")
            .agg(F.first("country").alias("country"),
                 F.min("event_time").alias("session_start"),
                 F.max("event_time").alias("session_end"),
                 F.count(F.lit(1)).alias("n_events"),
                 F.sum(is_("view")).alias("n_views"),
                 F.sum(is_("cart")).alias("n_carts"),
                 F.sum(is_("purchase")).alias("n_purchases"),
                 F.sum(F.when(F.col("event_type") == "purchase", F.col("price"))).alias("session_revenue"))
            .withColumn("duration_seconds",
                        F.col("session_end").cast("long") - F.col("session_start").cast("long")))


# --------------------------------------------------------------------------- #
# Conversion funnel
# --------------------------------------------------------------------------- #
def build_funnel(sessionized: DataFrame) -> DataFrame:
    flags = (sessionized
             .withColumn("category", F.coalesce("category_code", F.lit(UNKNOWN_CATEGORY)))
             .groupBy("session_id", "country", "category")
             .agg(F.max(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("v"),
                  F.max(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("c"),
                  F.max(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("p")))
    funnel = (flags.groupBy("country", "category")
              .agg(F.sum("v").alias("sessions_viewed"),
                   F.sum(F.col("v") * F.col("c")).alias("sessions_carted"),
                   F.sum(F.col("v") * F.col("c") * F.col("p")).alias("sessions_purchased"),
                   F.sum("c").alias("sessions_with_cart_any"),
                   F.sum("p").alias("sessions_with_purchase_any")))
    return (funnel
            .withColumn("view_to_cart_rate",
                        F.round(F.col("sessions_carted") / F.nullif(F.col("sessions_viewed"), F.lit(0)), 6))
            .withColumn("cart_to_purchase_rate",
                        F.round(F.col("sessions_purchased") / F.nullif(F.col("sessions_carted"), F.lit(0)), 6))
            .withColumn("view_to_purchase_rate",
                        F.round(F.col("sessions_purchased") / F.nullif(F.col("sessions_viewed"), F.lit(0)), 6)))


# --------------------------------------------------------------------------- #
# User-level feature store
# --------------------------------------------------------------------------- #
def favorite_category(events: DataFrame) -> DataFrame:
    """Most frequent non-null category per user (ties -> alphabetical)."""
    counts = (events.filter(F.col("category_code").isNotNull())
              .groupBy("user_id", "category_code").agg(F.count(F.lit(1)).alias("_n")))
    w = Window.partitionBy("user_id").orderBy(F.desc("_n"), F.asc("category_code"))
    return (counts.withColumn("_r", F.row_number().over(w)).filter("_r = 1")
                  .select("user_id", F.col("category_code").alias("favorite_category")))


def build_user_features(events: DataFrame, sessions: DataFrame) -> DataFrame:
    view, cart, buy = (F.col("event_type") == t for t in ("view", "cart", "purchase"))
    as_of = events.agg(F.max("event_time")).first()[0]
    ev = (events.groupBy("user_id")
          .agg(F.first("country").alias("country"),
               F.sum(view.cast("int")).alias("total_views"),
               F.sum(cart.cast("int")).alias("total_carts"),
               F.sum(buy.cast("int")).alias("total_purchases"),
               F.avg(F.when(view, F.col("price"))).alias("avg_viewed_price"),
               F.max(F.when(view, F.col("price"))).alias("max_viewed_price"),
               F.sum(F.when(buy, F.col("price"))).alias("total_spend"),
               F.countDistinct("product_id").alias("distinct_products"),
               F.countDistinct("category_code").alias("distinct_categories"),
               F.min("event_time").alias("first_seen"),
               F.max("event_time").alias("last_seen")))
    sess = (sessions.groupBy("user_id")
            .agg(F.count(F.lit(1)).alias("n_sessions"),
                 F.avg("duration_seconds").alias("avg_session_duration_seconds"),
                 F.avg("n_events").alias("avg_events_per_session")))
    fav = favorite_category(events)
    features = (ev.join(sess, "user_id", "left").join(fav, "user_id", "left")
                .withColumn("cart_to_view_ratio",
                            F.col("total_carts") / F.nullif(F.col("total_views"), F.lit(0)))
                .withColumn("recency_days",
                            (F.lit(as_of).cast("long") - F.col("last_seen").cast("long")) / 86400.0)
                .withColumn("total_spend", F.coalesce("total_spend", F.lit(0.0))))
    ordered = ["user_id", "country", "total_views", "total_carts", "total_purchases",
               "cart_to_view_ratio", "avg_viewed_price", "max_viewed_price", "total_spend",
               "n_sessions", "avg_session_duration_seconds", "avg_events_per_session",
               "favorite_category", "distinct_products", "distinct_categories",
               "first_seen", "last_seen", "recency_days"]
    return features.select(*ordered)


def build_training_set(silver: DataFrame, cutoff: str) -> DataFrame:
    """Features from [start, cutoff) + label = purchased in [cutoff, end)."""
    cutoff_ts = F.to_timestamp(F.lit(cutoff))
    history = silver.filter(F.col("event_time") < cutoff_ts)
    future_buyers = (silver.filter((F.col("event_time") >= cutoff_ts) & (F.col("event_type") == "purchase"))
                     .select("user_id").distinct().withColumn("purchased_after_cutoff", F.lit(1)))
    hist_sessions = build_sessions(sessionize(history))
    return (build_user_features(history, hist_sessions)
            .join(future_buyers, "user_id", "left")
            .withColumn("purchased_after_cutoff", F.coalesce("purchased_after_cutoff", F.lit(0))))


# --------------------------------------------------------------------------- #
def run(spark, silver_path: str = str(SILVER_DIR), label_cutoff: str | None = None) -> dict:
    silver = spark.read.parquet(silver_path)
    timings = {}

    t0 = time.perf_counter()
    sessionized = sessionize(silver).persist()
    sessions = build_sessions(sessionized)
    sessions.write.mode("overwrite").parquet(str(GOLD_DIR / "sessions"))
    timings["sessions"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    build_funnel(sessionized).write.mode("overwrite").parquet(str(GOLD_DIR / "funnel"))
    timings["funnel"] = time.perf_counter() - t0
    sessionized.unpersist()

    t0 = time.perf_counter()
    sessions_gold = spark.read.parquet(str(GOLD_DIR / "sessions"))
    build_user_features(silver, sessions_gold).write.mode("overwrite").parquet(str(GOLD_DIR / "user_features"))
    timings["user_features"] = time.perf_counter() - t0

    if label_cutoff:
        t0 = time.perf_counter()
        build_training_set(silver, label_cutoff).write.mode("overwrite").parquet(
            str(GOLD_DIR / "user_training_set"))
        timings["user_training_set"] = time.perf_counter() - t0
    return {k: round(v, 1) for k, v in timings.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--silver", default=str(SILVER_DIR))
    parser.add_argument("--label-cutoff", default=None,
                        help="e.g. 2019-10-24: also build a leakage-free training set")
    args = parser.parse_args()
    spark = get_spark("analytics-and-features", aqe=True)
    timings = run(spark, args.silver, args.label_cutoff)
    print(f"[gold] written to {GOLD_DIR}: {timings}")

    funnel = spark.read.parquet(str(GOLD_DIR / "funnel"))
    print("[gold] funnel (top 10 categories by viewed sessions):")
    funnel.orderBy(F.desc("sessions_viewed")).select(
        "country", "category", "sessions_viewed", "view_to_cart_rate", "cart_to_purchase_rate").show(10, False)
    print("[gold] user_features sample:")
    spark.read.parquet(str(GOLD_DIR / "user_features")).show(5, False)
    spark.stop()


if __name__ == "__main__":
    main()
