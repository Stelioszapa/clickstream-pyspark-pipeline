"""Synthetic generator for the *eCommerce Behavior Data* (Kaggle, REES46) format.

The real dataset (``2019-Oct.csv`` ~42M rows, ``2019-Nov.csv`` ~67M rows) is
not redistributable, so this script produces CSV files with the *same header,
types and formatting* to make the whole repository runnable end-to-end:

    event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session
    2019-10-01 00:00:00 UTC,view,44600062,2103807459595387724,,shiseido,35.79,541312140,72d76fde-...

Distributional properties mimic the real data where it matters for the
benchmarks: heavy-tailed user activity, Zipf product popularity, ~30% missing
``category_code``, sessions with short intra-session gaps, plus a small rate of
*natural* anomalies (price 0, malformed numeric fields) - exactly the kind of
noise the real file contains. Controlled skew (country) and controlled defect
injection happen later in ``src/ingestion.py`` so they apply to the real data too.

Usage:
    python -m src.generate_synthetic --rows 10000000 --files 8
"""
from __future__ import annotations

import argparse
import shutil
import time

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import RAW_DIR, get_spark

CATEGORY_CODES = [
    "electronics.smartphone", "electronics.audio.headphone", "electronics.video.tv",
    "electronics.clocks", "electronics.tablet", "electronics.camera.video",
    "computers.notebook", "computers.desktop", "computers.peripherals.printer",
    "computers.components.videocards", "appliances.kitchen.refrigerators",
    "appliances.kitchen.washer", "appliances.environment.vacuum",
    "appliances.kitchen.microwave", "appliances.iron", "apparel.shoes",
    "apparel.shoes.keds", "apparel.trousers", "furniture.living_room.sofa",
    "furniture.bedroom.bed", "auto.accessories.player", "construction.tools.drill",
    "sport.bicycle", "kids.toys", "accessories.bag", "country_yard.cultivator",
    "medicine.tools.tonometer", "stationery.cartrige",
]
N_CATEGORY_SLOTS = 40          # 28 real codes + 12 slots that map to NULL (~30%)
BRANDS = [
    "samsung", "apple", "xiaomi", "huawei", "lucente", "lg", "bosch", "sony",
    "oppo", "lenovo", "acer", "hp", "artel", "respect", "indesit", "cordiant",
    "elenberg", "beko", "asus", "philips",
]
N_BRAND_SLOTS = 26             # 20 brands + 6 NULL slots (~23%)
MONTH_START_EPOCH = 1569888000  # 2019-10-01 00:00:00 UTC
MONTH_SECONDS = 31 * 86400


def _pick(values: list[str], idx: Column) -> Column:
    """Map an integer column to a value of ``values`` (NULL if out of range)."""
    arr = F.array(*[F.lit(v) for v in values])
    return F.when(idx < len(values), F.element_at(arr, (idx + 1).cast("int")))


def generate(
    spark: SparkSession,
    n_rows: int,
    n_users: int | None = None,
    n_products: int | None = None,
    seed: int = 42,
    natural_zero_price_rate: float = 0.001,
    malformed_rate: float = 0.0002,
) -> DataFrame:
    """Return a DataFrame of *string* columns in the Kaggle CSV layout."""
    n_users = n_users or max(1_000, n_rows // 18)
    n_products = n_products or max(500, n_rows // 200)

    df = spark.range(0, n_rows, numPartitions=max(4, n_rows // 1_000_000))
    df = (
        df
        # heavy-tailed user activity: low indices are "power users"
        .withColumn("user_idx", F.floor(F.pow(F.rand(seed + 1), 2.2) * n_users).cast("long"))
        .withColumn("slot", F.floor(F.rand(seed + 2) * 7).cast("int"))
        .withColumn("session_start",
                    F.pmod(F.xxhash64("user_idx", "slot"), F.lit(MONTH_SECONDS - 7200)))
        # intra-session offset: exponential, mean ~5 min, capped at 1h
        .withColumn("offset", F.least(-F.log(1 - F.rand(seed + 3)) * 300, F.lit(3600.0)))
        .withColumn("ts", (F.lit(MONTH_START_EPOCH) + F.col("session_start") + F.col("offset")).cast("long"))
        .withColumn("r_evt", F.rand(seed + 4))
        .withColumn("event_type",
                    F.when(F.col("r_evt") < 0.92, "view")
                     .when(F.col("r_evt") < 0.97, "cart")
                     .otherwise("purchase"))
        # Zipf-like product popularity
        .withColumn("product_idx", F.floor(F.pow(F.rand(seed + 5), 3.0) * n_products).cast("long"))
        .withColumn("cat_idx", F.pmod(F.xxhash64("product_idx", F.lit(7)), F.lit(N_CATEGORY_SLOTS)))
        .withColumn("brand_idx", F.pmod(F.xxhash64("product_idx", F.lit(11)), F.lit(N_BRAND_SLOTS)))
        .withColumn("price_u", F.pmod(F.xxhash64("product_idx", F.lit(13)), F.lit(10_000)) / 10_000.0)
        .withColumn("price", F.round(F.exp(F.lit(1.2) + F.col("price_u") * 5.6), 2))
        .withColumn("r_noise", F.rand(seed + 6))
    )

    sess_hex = F.md5(F.concat_ws("-", F.col("user_idx"), F.col("slot")))
    price_str = (
        F.when(F.col("r_noise") < malformed_rate, F.lit("N/A"))               # malformed numeric
         .when(F.col("r_noise") < malformed_rate + natural_zero_price_rate, F.lit("0.00"))
         .otherwise(F.format_number("price", 2).cast("string"))
    )
    out = df.select(
        F.concat(F.from_unixtime("ts", "yyyy-MM-dd HH:mm:ss"), F.lit(" UTC")).alias("event_time"),
        F.col("event_type"),
        (F.lit(1_000_000) + F.col("product_idx")).cast("string").alias("product_id"),
        (F.lit(2053013552000000000) + F.col("cat_idx") * 1_000_003).cast("string").alias("category_id"),
        _pick(CATEGORY_CODES, F.col("cat_idx")).alias("category_code"),
        _pick(BRANDS, F.col("brand_idx")).alias("brand"),
        F.regexp_replace(price_str, ",", "").alias("price"),
        (F.lit(500_000_000) + F.col("user_idx")).cast("string").alias("user_id"),
        F.concat_ws("-", F.substring(sess_hex, 1, 8), F.substring(sess_hex, 9, 4),
                    F.substring(sess_hex, 13, 4), F.substring(sess_hex, 17, 4),
                    F.substring(sess_hex, 21, 12)).alias("user_session"),
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--files", type=int, default=8, help="number of CSV part files")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(RAW_DIR))
    args = parser.parse_args()

    spark = get_spark("generate-synthetic")
    t0 = time.perf_counter()
    shutil.rmtree(args.output, ignore_errors=True)
    (generate(spark, args.rows, seed=args.seed)
        .repartition(args.files)
        .write.mode("overwrite").option("header", True).option("emptyValue", "")
        .csv(args.output))
    print(f"[generate] wrote {args.rows:,} rows to {args.output} in {time.perf_counter() - t0:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()
