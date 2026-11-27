"""Validation rules and Dead-Letter-Queue routing."""
from datetime import datetime

import pytest
from pyspark.sql import functions as F

from src.ingestion import (BUSINESS_COLUMNS, RAW_SCHEMA, apply_quality_gate,
                           assign_country, inject_defects, read_raw_csv,
                           zipf_probabilities)

TS = datetime(2019, 10, 1, 12, 0, 0)


def _row(**overrides):
    base = dict(event_time=TS, event_type="view", product_id=1, category_id=10,
                category_code="electronics.smartphone", brand="apple", price=9.99,
                user_id=100, user_session="s1", _corrupt_record=None)
    base.update(overrides)
    return tuple(base[f.name] for f in RAW_SCHEMA.fields)


CASES = [
    ("valid", _row(), None),
    ("valid_purchase", _row(event_type="purchase"), None),
    ("valid_null_category", _row(category_code=None, brand=None), None),
    ("null_user", _row(user_id=None), "null_user_id"),
    ("null_product", _row(product_id=None), "null_product_id"),
    ("zero_price", _row(price=0.0), "non_positive_price"),
    ("negative_price", _row(price=-5.0), "non_positive_price"),
    ("null_price", _row(price=None), "non_positive_price"),
    ("bad_event_type", _row(event_type="remove_from_cart"), "invalid_event_type"),
    ("uppercase_event_type", _row(event_type="VIEW"), "invalid_event_type"),
    ("null_event_type", _row(event_type=None), "invalid_event_type"),
    ("null_time", _row(event_time=None), "null_event_time"),
    ("multi", _row(user_id=None, price=-1.0), "null_user_id;non_positive_price"),
    ("malformed", _row(price=None, _corrupt_record="x,view,1,,abc"), "malformed_row;non_positive_price"),
]


@pytest.fixture(scope="module")
def gated(spark):
    rows = [(name,) + r for name, r, _ in CASES]
    schema = "case string, " + ", ".join(f"{f.name} {f.dataType.simpleString()}" for f in RAW_SCHEMA.fields)
    bronze = spark.createDataFrame(rows, schema)
    valid, quarantine = apply_quality_gate(bronze)
    return bronze, valid, quarantine


def test_partition_is_exhaustive_and_disjoint(gated):
    bronze, valid, quarantine = gated
    assert valid.count() + quarantine.count() == bronze.count()
    assert valid.count() == sum(1 for _, _, r in CASES if r is None)


def test_valid_rows_have_business_schema_only(gated):
    _, valid, _ = gated
    assert valid.columns == BUSINESS_COLUMNS
    assert valid.filter("price <= 0 OR user_id IS NULL OR product_id IS NULL").count() == 0
    assert {r[0] for r in valid.select("event_type").distinct().collect()} <= {"view", "cart", "purchase"}


@pytest.mark.parametrize("name,expected", [(n, r) for n, _, r in CASES if r is not None])
def test_error_reason(gated, name, expected):
    _, _, quarantine = gated
    rows = quarantine.filter(F.col("case") == name).select("error_reason", "primary_reason").collect()
    assert len(rows) == 1
    assert rows[0]["error_reason"] == expected
    assert rows[0]["primary_reason"] == expected.split(";")[0]


def test_quarantine_keeps_original_payload(gated):
    _, _, quarantine = gated
    row = quarantine.filter(F.col("case") == "malformed").first()
    assert row["_corrupt_record"] == "x,view,1,,abc"
    assert "quarantined_at" in quarantine.columns


def test_csv_schema_enforcement_routes_malformed_lines(spark, tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n"
        "2019-10-01 00:00:00 UTC,view,44600062,2103807459595387724,,shiseido,35.79,541312140,a\n"
        "2019-10-01 00:00:01 UTC,cart,3900821,2053013552326770905,appliances.environment.water_heater,aqua,33.20,554748717,b\n"
        "2019-10-01 00:00:02 UTC,view,17200506,2053013559792632471,,,N/A,543272936,c\n"      # bad price
        "not-a-date,view,1307067,2053013558920217191,computers.notebook,lenovo,251.74,550050854,d\n"  # bad ts
        "2019-10-01 00:00:04 UTC,purchase,1004237\n"                                          # truncated
        "2019-10-01 00:00:05 UTC,purchase,1004237,2053013555631882655,electronics.smartphone,apple,0,535871217,e\n"
    )
    valid, quarantine = apply_quality_gate(read_raw_csv(spark, csv).cache())
    assert valid.count() == 2
    reasons = {r["user_session"]: r["error_reason"] for r in quarantine.collect()}
    assert reasons["c"].startswith("malformed_row")
    assert "null_event_time" in reasons["d"]
    assert reasons["e"] == "non_positive_price"
    assert any(v.startswith("malformed_row") and k is None for k, v in reasons.items())  # truncated row


def test_injected_defects_are_all_caught(spark, silver):
    """Every row that received an injected defect must be quarantined."""
    clean = silver.drop("country")
    dirty = inject_defects(clean, rate=0.1, seed=99)
    schema_cols = [c for c in RAW_SCHEMA.fieldNames() if c != "_corrupt_record"]
    dirty = dirty.select(*schema_cols, "_injected_defect").withColumn("_corrupt_record", F.lit(None).cast("string"))
    valid, quarantine = apply_quality_gate(dirty)
    n_injected = dirty.filter(F.col("_injected_defect").isNotNull()).count()
    assert n_injected > 0
    assert quarantine.count() == n_injected
    assert valid.count() == clean.count() - n_injected


def test_zipf_country_skew(spark, silver):
    probs = zipf_probabilities(20, 0.68)
    assert abs(probs[0] - 0.68) < 1e-6 and abs(sum(probs) - 1) < 1e-9
    assert probs == sorted(probs, reverse=True)
    users = silver.select("user_id").distinct()
    shares = assign_country(users, 0.68).groupBy("country").count().toPandas()
    top = shares["count"].max() / shares["count"].sum()
    assert 0.63 < top < 0.73
    # deterministic: same user -> same country across calls
    a = assign_country(users, 0.68).orderBy("user_id").limit(200).collect()
    b = assign_country(users, 0.68).orderBy("user_id").limit(200).collect()
    assert a == b
