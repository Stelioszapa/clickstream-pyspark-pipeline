"""naive, combiner and salted pipelines must produce identical results."""
import math

import pandas as pd
import pytest

from src.jobs import combiner_pipeline, naive_pipeline, salted_pipeline

NULL = "<NULL>"

# (label, module, kwargs, aqe)
IMPLEMENTATIONS = [
    ("combiner/dataframe", combiner_pipeline, {"impl": "dataframe"}, False),
    ("combiner/dataframe+AQE", combiner_pipeline, {"impl": "dataframe"}, True),
    ("combiner/rdd_reduceByKey", combiner_pipeline, {"impl": "rdd_reduce"}, False),
    ("combiner/rdd_aggregateByKey", combiner_pipeline, {"impl": "rdd_aggregate"}, False),
    ("salted/dataframe", salted_pipeline, {"impl": "dataframe", "mode": "all"}, False),
    ("salted/dataframe+AQE", salted_pipeline, {"impl": "dataframe", "mode": "all"}, True),
    ("salted/dataframe_hot", salted_pipeline, {"impl": "dataframe", "mode": "hot"}, False),
    ("salted/rdd", salted_pipeline, {"impl": "rdd"}, False),
    ("salted/rdd_N=3", salted_pipeline, {"impl": "rdd", "salt_factor": 3}, False),
]


def _to_pandas(df, keys):
    pdf = df.toPandas()
    for k in keys:
        pdf[k] = pdf[k].astype(object).where(pdf[k].notna(), NULL)
    return pdf.sort_values(list(keys)).reset_index(drop=True)


def _assert_frames_equal(left: pd.DataFrame, right: pd.DataFrame, exact, approx):
    assert len(left) == len(right), f"row count differs: {len(left)} vs {len(right)}"
    for col in exact:
        assert (left[col].astype(str).values == right[col].astype(str).values).all(), col
    for col in approx:  # floating-point sums depend on summation order
        for a, b in zip(left[col], right[col]):
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6), (col, a, b)


@pytest.fixture(scope="module")
def naive_results(spark, silver):
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    a = _to_pandas(naive_pipeline.query_a(spark, silver), ["country", "event_type", "category_code"])
    b = _to_pandas(naive_pipeline.query_b(spark, silver), ["country", "product_id"])
    return a, b


def test_naive_sanity(silver, naive_results):
    a, b = naive_results
    assert a["event_count"].sum() == silver.count()
    assert set(a["event_type"]) <= {"view", "cart", "purchase"}
    assert b["rank"].max() <= 10 and b["rank"].min() == 1


@pytest.mark.parametrize("label,module,kwargs,aqe", IMPLEMENTATIONS, ids=[i[0] for i in IMPLEMENTATIONS])
def test_query_a_equivalence(spark, silver, naive_results, label, module, kwargs, aqe):
    spark.conf.set("spark.sql.adaptive.enabled", str(aqe).lower())
    got = _to_pandas(module.query_a(spark, silver, **kwargs), ["country", "event_type", "category_code"])
    _assert_frames_equal(naive_results[0], got,
                         exact=["country", "event_type", "category_code", "event_count"],
                         approx=["revenue"])


@pytest.mark.parametrize("label,module,kwargs,aqe", IMPLEMENTATIONS, ids=[i[0] for i in IMPLEMENTATIONS])
def test_query_b_equivalence(spark, silver, naive_results, label, module, kwargs, aqe):
    spark.conf.set("spark.sql.adaptive.enabled", str(aqe).lower())
    got = _to_pandas(module.query_b(spark, silver, **kwargs), ["country", "product_id"])
    _assert_frames_equal(naive_results[1], got,
                         exact=["country", "product_id", "purchase_count", "rank"],
                         approx=["purchase_revenue"])


def test_salted_top_k_handles_ties(spark):
    """Two-phase salted Top-K must equal single-phase dense_rank, ties included."""
    from src.jobs.common import rank_top_k, salted_rank_top_k
    rows = [("GR", pid, cnt, float(cnt)) for pid, cnt in
            enumerate([50, 50, 40, 40, 40, 30, 20, 20, 10, 9, 8, 7, 6, 5, 5, 4, 3, 2, 1, 1])]
    rows += [("DE", 1000 + i, 1, 1.0) for i in range(5)]
    df = spark.createDataFrame(rows, "country string, product_id long, purchase_count long, purchase_revenue double")
    keys = ["country", "product_id"]
    expected = _to_pandas(rank_top_k(df, 10), keys)
    for n in (1, 2, 7, 16):
        got = _to_pandas(salted_rank_top_k(df, 10, salt_factor=n), keys)
        _assert_frames_equal(expected, got, exact=keys + ["purchase_count", "rank"], approx=["purchase_revenue"])
    assert len(expected[expected.country == "GR"]) > 10  # ties produce > K rows with dense_rank


def test_rdd_pipelines_survive_python_spill(spark, silver):
    """Regression: PySpark's ExternalMerger sorts keys when it spills; a NULL
    category inside a key tuple used to raise TypeError (None < str).
    ``spark.python.worker.memory`` is read on the driver when the RDD is built,
    so a tiny budget forces the spill path."""
    keys = ["country", "event_type", "category_code"]
    expected = _to_pandas(combiner_pipeline.query_a(spark, silver, impl="dataframe"), keys)
    conf = spark.sparkContext._conf
    previous = conf.get("spark.python.worker.memory", "512m")
    conf.set("spark.python.worker.memory", "1m")
    try:
        for fn, kw in [(naive_pipeline.query_a, {}),
                       (combiner_pipeline.query_a, {"impl": "rdd_reduce"}),
                       (salted_pipeline.query_a, {"impl": "rdd"})]:
            got = _to_pandas(fn(spark, silver, **kw), keys)
            _assert_frames_equal(expected, got, exact=keys + ["event_count"], approx=["revenue"])
    finally:
        conf.set("spark.python.worker.memory", previous)
