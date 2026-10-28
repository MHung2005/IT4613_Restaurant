"""Build the processed Parquet tables for the chosen metro (Phase 1).

Outputs in ``data/processed/``:

* ``restaurants.parquet``  one row per restaurant, parsed attributes/hours (D7, D8)
* ``reviews.parquet``      every review of the metro (no text), local time
* ``interactions.parquet`` one row per (user, restaurant): latest review kept (D2), local time
* ``reviews_text.parquet`` every review text of the metro (content model input, filtered by date later)
* ``tips.parquet``         tips of the metro (implicit signal, ablation only)
* ``checkin_hist.parquet`` check-ins per restaurant x local weekday x hour
* ``users.parquet``        display name and join date of the metro's users

Usage: ``python -m recsys.data.etl [--rebuild-db]``
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from recsys.config import LOCAL_TZ, METRO, PROCESSED
from recsys.data.parsing import parse_attributes, parse_hours
from recsys.data.raw_db import assign_metros, connect, raw


def to_local(ts: pd.Series) -> pd.Series:
    """Raw timestamps are UTC (D7); return naive local wall-clock time."""
    return pd.to_datetime(ts).dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)


def build(rebuild_db: bool = False) -> None:
    t0 = time.time()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    con = connect(rebuild=rebuild_db)
    if "name" not in con.sql("DESCRIBE users").df().column_name.tolist():
        con.close()
        con = connect(rebuild=True)

    metros = assign_metros(con)
    con.register("metros_df", metros[metros.metro == METRO][["business_id"]])
    con.sql("""
        CREATE OR REPLACE TEMP TABLE resto AS
        SELECT b.* FROM business b JOIN metros_df USING (business_id)
        WHERE list_contains(b.cat_list, 'Restaurants')
    """)

    # ---- restaurants
    b = con.sql("SELECT * FROM resto ORDER BY business_id").df()
    attrs = pd.DataFrame([parse_attributes(a if isinstance(a, dict) else None) for a in b.attributes])
    hours = [parse_hours(h if isinstance(h, dict) else None) for h in b.hours]
    rest = pd.DataFrame({
        "business_id": b.business_id, "name": b.name, "address": b.address, "city": b.city.str.strip(),
        "state": b.state, "postal_code": b.postal_code, "latitude": b.latitude, "longitude": b.longitude,
        "yelp_stars": b.stars, "yelp_review_count": b.review_count, "is_open": b.is_open.astype(bool),
        "categories": [[c for c in (lst if lst is not None else []) if c not in ("Restaurants", "Food")]
                       for lst in b.cat_list],
        "hours_json": [json.dumps(h) if h is not None else None for h in hours],
    })
    rest = pd.concat([rest, attrs], axis=1)
    rest.to_parquet(PROCESSED / "restaurants.parquet", index=False)
    print(f"restaurants: {len(rest):,}", flush=True)

    # ---- interactions (latest review per pair; drop reviews of unknown users, D11)
    rv = con.sql("""
        SELECT r.review_id, r.user_id, r.business_id, r.stars, r.date, r.useful, r.text_len
        FROM review r JOIN resto x USING (business_id) SEMI JOIN users u USING (user_id)
    """).df()
    rv["date"] = to_local(rv.date)
    n_raw = len(rv)
    # every review (repeat visits included): splits deduplicate within their own fit period
    rv.sort_values(["user_id", "date"]).to_parquet(PROCESSED / "reviews.parquet", index=False)
    inter = rv.sort_values(["date", "review_id"]).drop_duplicates(["user_id", "business_id"], keep="last")
    inter = inter.sort_values(["user_id", "date"]).reset_index(drop=True)
    inter.to_parquet(PROCESSED / "interactions.parquet", index=False)
    print(f"interactions: {len(inter):,} (from {n_raw:,} reviews)", flush=True)

    # ---- review text for the content model
    con.sql(f"""
        COPY (
            SELECT r.review_id, r.user_id, r.business_id, r.stars::TINYINT AS stars,
                   timezone('{LOCAL_TZ}', r.date::TIMESTAMP AT TIME ZONE 'UTC')::TIMESTAMP AS date, r.text
            FROM read_json('{raw("review")}', format='newline_delimited', columns={{
                review_id:'VARCHAR', user_id:'VARCHAR', business_id:'VARCHAR', stars:'DOUBLE',
                text:'VARCHAR', date:'TIMESTAMP'}}) r
            SEMI JOIN resto x USING (business_id)
        ) TO '{(PROCESSED / "reviews_text.parquet").as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    print("reviews_text written", flush=True)

    # ---- tips
    tips = con.sql(f"""
        SELECT t.user_id, t.business_id, t.date, t.text
        FROM read_json('{raw("tip")}', format='newline_delimited', columns={{
            user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR', date:'TIMESTAMP'}}) t
        SEMI JOIN resto x USING (business_id)
    """).df()
    tips["date"] = to_local(tips.date)
    tips.to_parquet(PROCESSED / "tips.parquet", index=False)
    print(f"tips: {len(tips):,}", flush=True)

    # ---- check-in histogram in local time
    ck = con.sql("SELECT c.business_id, c.ts FROM checkin c SEMI JOIN resto x USING (business_id)").df()
    ck["ts"] = to_local(ck.ts)
    hist = (ck.assign(weekday=ck.ts.dt.weekday, hour=ck.ts.dt.hour)
              .groupby(["business_id", "weekday", "hour"]).size().rename("n").reset_index())
    hist.to_parquet(PROCESSED / "checkin_hist.parquet", index=False)
    print(f"checkins: {len(ck):,}", flush=True)

    # ---- users of the metro (display only; snapshot stats are NOT features, D5)
    con.register("metro_users", inter[["user_id"]].drop_duplicates())
    users = con.sql("SELECT user_id, name, yelping_since FROM users SEMI JOIN metro_users USING (user_id)").df()
    users.to_parquet(PROCESSED / "users.parquet", index=False)
    print(f"users: {len(users):,}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-db", action="store_true")
    build(ap.parse_args().rebuild_db)
