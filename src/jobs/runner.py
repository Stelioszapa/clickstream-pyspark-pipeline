"""Small shared CLI used by every pipeline module (``python -m src.jobs.<name>``)."""
from __future__ import annotations

import argparse
import time
from typing import Callable, Mapping

from pyspark.sql import DataFrame, SparkSession

from src.config import GOLD_DIR, SILVER_DIR, get_spark


def num_partitions(spark: SparkSession) -> int:
    """Reduce-side partitions for RDD shuffles = spark.sql.shuffle.partitions,
    so RDD and DataFrame variants are compared with the same parallelism."""
    return int(spark.conf.get("spark.sql.shuffle.partitions"))


def run_cli(name: str, query_a: Callable, query_b: Callable,
            variants: Mapping[str, dict]) -> None:
    parser = argparse.ArgumentParser(description=f"Run the {name} pipeline (Query A + Query B).")
    parser.add_argument("--variant", choices=list(variants), default=list(variants)[0])
    parser.add_argument("--aqe", action="store_true", help="enable Adaptive Query Execution")
    parser.add_argument("--silver", default=str(SILVER_DIR))
    args = parser.parse_args()

    spark = get_spark(f"{name}-{args.variant}", aqe=args.aqe)
    silver = spark.read.parquet(args.silver)
    kwargs = variants[args.variant]
    out_root = GOLD_DIR / "benchmarks"
    for qname, fn in (("query_a", query_a), ("query_b", query_b)):
        t0 = time.perf_counter()
        df: DataFrame = fn(spark, silver, **kwargs)
        target = out_root / f"{qname}_{name}_{args.variant}"
        df.write.mode("overwrite").parquet(str(target))
        print(f"[{name}/{args.variant}] {qname}: {time.perf_counter() - t0:.1f}s -> {target}")
    spark.stop()
