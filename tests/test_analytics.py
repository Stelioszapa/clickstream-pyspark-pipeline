"""Sessionization (30-min rule), funnel rates and user features."""
from datetime import datetime, timedelta

import pytest

from src.analytics_and_features import (build_funnel, build_sessions,
                                        build_training_set, build_user_features,
                                        sessionize)

T0 = datetime(2019, 10, 1, 10, 0, 0)
SCHEMA = ("event_time timestamp, event_type string, product_id long, category_code string, "
          "price double, user_id long, country string")


def ev(minutes, etype, pid, cat, price, user, country="GR"):
    return (T0 + timedelta(minutes=minutes), etype, pid, cat, price, user, country)


@pytest.fixture(scope="module")
def events(spark):
    rows = [
        # user 1, session 1: view -> cart -> purchase phone (gaps <= 30 min)
        ev(0, "view", 1, "phone", 100.0, 1),
        ev(10, "cart", 1, "phone", 100.0, 1),
        ev(40, "purchase", 1, "phone", 100.0, 1),       # gap exactly 30 min -> same session
        # user 1, session 2: gap 30m01s -> new session
        (T0 + timedelta(minutes=70, seconds=1), "view", 2, "tv", 500.0, 1, "GR"),
        ev(75, "view", 3, "tv", 300.0, 1),
        # user 2: one session, view + cart on tv, view phone
        ev(0, "view", 3, "tv", 300.0, 2, "DE"),
        ev(1, "cart", 3, "tv", 300.0, 2, "DE"),
        ev(2, "view", 1, "phone", 100.0, 2, "DE"),
        # user 3: 3 single-event sessions, 2 hours apart
        ev(0, "view", 4, None, 10.0, 3),
        ev(120, "view", 4, None, 10.0, 3),
        ev(240, "view", 5, "phone", 20.0, 3),
    ]
    return spark.createDataFrame(rows, SCHEMA)


def test_sessionization_30_minute_rule(events):
    s = {(r.user_id, r.session_seq): r.n_events for r in build_sessions(sessionize(events)).collect()}
    assert s == {(1, 1): 3, (1, 2): 2, (2, 1): 3, (3, 1): 1, (3, 2): 1, (3, 3): 1}


def test_session_duration_and_counts(events):
    s = build_sessions(sessionize(events)).filter("user_id = 1 AND session_seq = 1").first()
    assert s.duration_seconds == 40 * 60
    assert (s.n_views, s.n_carts, s.n_purchases, s.session_revenue) == (1, 1, 1, 100.0)


def test_funnel_rates(events):
    f = {(r.country, r.category): r for r in build_funnel(sessionize(events)).collect()}
    gr_phone = f[("GR", "phone")]  # sessions: u1s1 (v,c,p), u3s3 (v)
    assert (gr_phone.sessions_viewed, gr_phone.sessions_carted, gr_phone.sessions_purchased) == (2, 1, 1)
    assert gr_phone.view_to_cart_rate == 0.5 and gr_phone.cart_to_purchase_rate == 1.0
    de_tv = f[("DE", "tv")]
    assert (de_tv.view_to_cart_rate, de_tv.cart_to_purchase_rate) == (1.0, 0.0)
    assert f[("GR", "unknown")].sessions_viewed == 2      # NULL category -> "unknown"
    assert f[("GR", "tv")].cart_to_purchase_rate is None  # no carts -> undefined, not 0


def test_user_features(events):
    sessions = build_sessions(sessionize(events))
    u = {r.user_id: r for r in build_user_features(events, sessions).collect()}
    assert (u[1].total_views, u[1].total_carts, u[1].total_purchases) == (3, 1, 1)
    assert u[1].cart_to_view_ratio == pytest.approx(1 / 3)
    assert u[1].avg_viewed_price == pytest.approx(300.0) and u[1].max_viewed_price == 500.0
    assert u[1].n_sessions == 2 and u[1].total_spend == 100.0
    assert u[1].avg_session_duration_seconds == pytest.approx((2400 + 299) / 2)
    assert u[1].favorite_category == "phone"     # phone 3 events vs tv 2
    assert u[2].favorite_category == "tv" and u[2].total_spend == 0.0
    assert u[3].favorite_category == "phone"     # NULL categories ignored
    assert u[3].n_sessions == 3 and u[3].country == "GR"


def test_training_set_has_no_label_leakage(events):
    cutoff = (T0 + timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S")
    ts = {r.user_id: r for r in build_training_set(events, cutoff).collect()}
    assert ts[1].purchased_after_cutoff == 1 and ts[1].total_purchases == 0  # purchase is in the future
    assert ts[2].purchased_after_cutoff == 0
    assert ts[1].last_seen < datetime.strptime(cutoff, "%Y-%m-%d %H:%M:%S")
