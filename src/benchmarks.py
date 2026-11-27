"""Stage 4 - Benchmark harness: runs every pipeline variant and harvests the
same metrics the Spark UI shows, straight from the Spark **event log**.

For every (variant, repeat) a *fresh* SparkContext is created with the event
log enabled, so runs are isolated (no shared shuffle files / cache) and the
AQE setting is fixed per run. Each query runs inside its own job group
(``sc.setJobGroup``) and is materialised with the ``noop`` sink, so we
measure the computation - not result I/O.

Metrics per (variant, query, repeat) - all from ``SparkListenerTaskEnd``:

* ``wall_s``               driver-side wall time of the action
* ``shuffle_write_bytes``  Σ "Shuffle Bytes Written"       (Spark UI: Shuffle Write)
* ``shuffle_read_bytes``   Σ local + remote bytes read     (Spark UI: Shuffle Read)
* ``memory_spill_bytes``   Σ "Memory Bytes Spilled"        (Spark UI: Spill (Memory))
* ``disk_spill_bytes``     Σ "Disk Bytes Spilled"          (Spark UI: Spill (Disk))
* ``max_task_s``           longest task of the query       (straggler)
* ``straggler_ratio``      max / median task duration in the most skewed
                           shuffle-read stage (1.0 = perfectly balanced)

Outputs (``benchmarks/results/``):
    runs_<tag>.csv      one row per (variant, query, repeat)
    summary_<tag>.csv   median over repeats
    tasks_<tag>.csv     task-level timeline of the last repeat (Event Timeline plots)

Usage:
    python -m src.benchmarks --repeats 3                    # skewed data (Zipf country)
    python -m src.benchmarks --skew uniform --repeats 3     # control: no skew
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import BENCHMARK_DIR, COUNTRIES, EVENT_LOG_DIR, SILVER_DIR, get_spark
from src.ingestion import assign_country
from src.jobs import combiner_pipeline, naive_pipeline, salted_pipeline


@dataclass(frozen=True)
class Variant:
    name: str
    module: object
    kwargs: dict = field(default_factory=dict)
    aqe: bool = False


VARIANTS: list[Variant] = [
    Variant("naive/rdd_groupByKey", naive_pipeline),
    Variant("combiner/rdd_reduceByKey", combiner_pipeline, {"impl": "rdd_reduce"}),
    Variant("combiner/rdd_aggregateByKey", combiner_pipeline, {"impl": "rdd_aggregate"}),
    Variant("combiner/dataframe", combiner_pipeline, {"impl": "dataframe"}),
    Variant("combiner/dataframe+AQE", combiner_pipeline, {"impl": "dataframe"}, aqe=True),
    Variant("salted/rdd_groupByKey", salted_pipeline, {"impl": "rdd"}),
    Variant("salted/dataframe", salted_pipeline, {"impl": "dataframe", "mode": "all"}),
    Variant("salted/dataframe+AQE", salted_pipeline, {"impl": "dataframe", "mode": "all"}, aqe=True),
    Variant("salted/dataframe_hot_keys", salted_pipeline, {"impl": "dataframe", "mode": "hot"}),
]
QUERIES: dict[str, str] = {"query_a": "query_a", "query_b": "query_b"}


# --------------------------------------------------------------------------- #
# Event-log parsing
# --------------------------------------------------------------------------- #
def parse_event_log(path: Path) -> tuple[dict[str, set[int]], list[dict]]:
    """Return ({job_group: {stage ids}}, [task records])."""
    group_stages: dict[str, set[int]] = {}
    tasks: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            ev = json.loads(line)
            kind = ev.get("Event")
            if kind == "SparkListenerJobStart":
                group = (ev.get("Properties") or {}).get("spark.jobGroup.id")
                if group:
                    group_stages.setdefault(group, set()).update(ev.get("Stage IDs", []))
            elif kind == "SparkListenerTaskEnd":
                info, m = ev["Task Info"], ev.get("Task Metrics") or {}
                if ev.get("Task End Reason", {}).get("Reason") != "Success":
                    continue
                sw, sr = m.get("Shuffle Write Metrics", {}), m.get("Shuffle Read Metrics", {})
                tasks.append({
                    "stage_id": ev["Stage ID"],
                    "task_id": info["Task ID"],
                    "executor": info.get("Executor ID"),
                    "launch_ms": info["Launch Time"],
                    "finish_ms": info["Finish Time"],
                    "duration_ms": info["Finish Time"] - info["Launch Time"],
                    "shuffle_write_bytes": sw.get("Shuffle Bytes Written", 0),
                    "shuffle_write_records": sw.get("Shuffle Records Written", 0),
                    "shuffle_read_bytes": sr.get("Remote Bytes Read", 0) + sr.get("Local Bytes Read", 0),
                    "shuffle_read_records": sr.get("Total Records Read", 0),
                    "memory_spill_bytes": m.get("Memory Bytes Spilled", 0),
                    "disk_spill_bytes": m.get("Disk Bytes Spilled", 0),
                })
    return group_stages, tasks


def summarise(tasks: list[dict]) -> dict:
    if not tasks:
        return {}
    df = pd.DataFrame(tasks)
    reduce_stages = df[df.shuffle_read_bytes > 0].groupby("stage_id")["duration_ms"]
    ratio, stage_max, stage_median = 1.0, 0.0, 0.0
    for _, durations in reduce_stages:
        if len(durations) < 2:
            continue
        med = max(statistics.median(durations), 1.0)
        if durations.max() > stage_max:
            stage_max, stage_median, ratio = durations.max(), med, durations.max() / med
    return {
        "n_stages": df.stage_id.nunique(),
        "n_tasks": len(df),
        "shuffle_write_bytes": int(df.shuffle_write_bytes.sum()),
        "shuffle_write_records": int(df.shuffle_write_records.sum()),
        "shuffle_read_bytes": int(df.shuffle_read_bytes.sum()),
        "memory_spill_bytes": int(df.memory_spill_bytes.sum()),
        "disk_spill_bytes": int(df.disk_spill_bytes.sum()),
        "max_task_s": round(df.duration_ms.max() / 1000, 3),
        "straggler_stage_max_s": round(stage_max / 1000, 3),
        "straggler_stage_median_s": round(stage_median / 1000, 3),
        "straggler_ratio": round(ratio, 2),
    }


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_variant(variant: Variant, silver_path: str, skew: str, repeat: int,
                extra_conf: dict[str, str]) -> tuple[list[dict], list[dict]]:
    app = f"bench-{variant.name.replace('/', '-')}-r{repeat}"
    spark = get_spark(app, aqe=variant.aqe, event_log=True, extra_conf=extra_conf)
    sc = spark.sparkContext
    app_id = sc.applicationId
    silver = spark.read.parquet(silver_path)
    if skew == "uniform":  # control experiment: same data, countries uniform
        silver = assign_country(silver.drop("country"), top_share=1.0 / len(COUNTRIES))

    sc.setJobGroup("warmup", "warm-up scan")
    silver.write.format("noop").mode("overwrite").save()

    walls: dict[str, float] = {}
    for qname, fn_name in QUERIES.items():
        fn: Callable = getattr(variant.module, fn_name)
        sc.setJobGroup(qname, f"{variant.name} {qname}")
        t0 = time.perf_counter()
        fn(spark, silver, **variant.kwargs).write.format("noop").mode("overwrite").save()
        walls[qname] = time.perf_counter() - t0
    spark.stop()

    log = EVENT_LOG_DIR / app_id
    for _ in range(50):  # the listener bus flushes asynchronously on stop()
        if log.exists():
            break
        time.sleep(0.2)
    group_stages, tasks = parse_event_log(log)

    rows, task_rows = [], []
    for qname in QUERIES:
        q_tasks = [t for t in tasks if t["stage_id"] in group_stages.get(qname, set())]
        rows.append({"variant": variant.name, "query": qname, "repeat": repeat, "aqe": variant.aqe,
                     "skew": skew, "wall_s": round(walls[qname], 3), "app_id": app_id,
                     **summarise(q_tasks)})
        task_rows += [{"variant": variant.name, "query": qname, **t} for t in q_tasks]
    return rows, task_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--silver", default=str(SILVER_DIR))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skew", choices=["zipf", "uniform"], default="zipf")
    parser.add_argument("--variants", nargs="*", default=None,
                        help="subset of variant names (default: all)")
    parser.add_argument("--python-worker-memory", default=None,
                        help="override spark.python.worker.memory (spill threshold of RDD aggregations)")
    parser.add_argument("--tag", default=None, help="suffix of the output files (default: --skew)")
    args = parser.parse_args()

    selected = [v for v in VARIANTS if not args.variants or v.name in args.variants]
    extra = {"spark.python.worker.memory": args.python_worker_memory} if args.python_worker_memory else {}
    tag = args.tag or args.skew
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    all_rows, last_tasks = [], []
    for variant in selected:
        for r in range(1, args.repeats + 1):
            rows, task_rows = run_variant(variant, args.silver, args.skew, r, extra)
            all_rows += rows
            if r == args.repeats:
                last_tasks += task_rows
            for row in rows:
                print(f"[bench:{tag}] {row['variant']:<30} {row['query']} r{r}: "
                      f"{row['wall_s']:7.2f}s  shuffle_w={row.get('shuffle_write_bytes', 0) / 2**20:9.2f} MiB  "
                      f"spill_disk={row.get('disk_spill_bytes', 0) / 2**20:8.2f} MiB  "
                      f"max_task={row.get('max_task_s', 0):6.2f}s  straggler×{row.get('straggler_ratio', 0)}",
                      flush=True)
            pd.DataFrame(all_rows).to_csv(BENCHMARK_DIR / f"runs_{tag}.csv", index=False)

    runs = pd.DataFrame(all_rows)
    metrics = ["wall_s", "shuffle_write_bytes", "shuffle_write_records", "shuffle_read_bytes",
               "memory_spill_bytes", "disk_spill_bytes", "max_task_s", "straggler_stage_max_s",
               "straggler_stage_median_s", "straggler_ratio", "n_tasks"]
    order = {v.name: i for i, v in enumerate(VARIANTS)}
    summary = (runs.groupby(["variant", "query", "aqe", "skew"], as_index=False)[metrics].median()
                   .sort_values(["query", "variant"], key=lambda s: s.map(order) if s.name == "variant" else s))
    summary.to_csv(BENCHMARK_DIR / f"summary_{tag}.csv", index=False)
    pd.DataFrame(last_tasks).to_csv(BENCHMARK_DIR / f"tasks_{tag}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
