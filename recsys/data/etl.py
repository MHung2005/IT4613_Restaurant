"""Build the four processed tables of the project from the raw Yelp JSON files.

Outputs in ``data/processed/``:

* ``restaurants.parquet``  one row per restaurant of the metro: location, Yelp stars, parsed attributes/hours (D7, D8);
                           ``state`` is taken from the ZIP code when it implies one; plus the review/tip counts, mean
                           review stars and 3 review snippets written before ``CUTOFF`` (shown on the restaurant page)
* ``users.parquet``        users with at least one review in ``interactions``: id and display name
* ``interactions.parquet`` every review before ``TEST_END`` (user, restaurant, stars, date) in local time, without text,
                           minus reviews submitted twice (same user, restaurant and timestamp);
                           the temporal split deduplicates repeat visits within its own fit period (D2, D4)
* ``item_text.parquet``    per-restaurant review document and tip document written before ``CUTOFF`` (ST-HFT topics)

The pruned schema and the role of every field are documented in ``docs/SCHEMA.md`` (D12).

Usage: ``python -m recsys.data.etl``
"""

from __future__ import annotations

import json
import time
from collections import Counter

import duckdb
import numpy as np
import pandas as pd

from recsys.config import CUTOFF, LOCAL_TZ, METRO, PROCESSED, RAW, TABLES, TEST_END
from recsys.data.parsing import parse_attributes, parse_hours, state_from_zip

REVIEWS_PER_DOC = 30  # most recent reviews concatenated into a restaurant's review document
TIPS_PER_DOC = 30
SNIPPETS = 3
CONTEXT_COLS = ["n_reviews", "n_tips", "avg_review_stars", "snippets"]  # item_context -> restaurants
TEXT_COLS = ["review_doc", "tip_doc"]  # -> item_text


def raw(name: str) -> str:
    return (RAW / f"yelp_academic_dataset_{name}.json").as_posix()


def local_ts(col: str) -> str:
    """SQL expression: raw UTC timestamp (D7) -> naive local wall-clock time."""
    return f"timezone('{LOCAL_TZ}', {col} AT TIME ZONE 'UTC')::TIMESTAMP"


def assign_metros(b: pd.DataFrame) -> pd.Series:
    """Data-driven metro areas: connected components of dense 0.5° lat/lon cells (D1)."""
    cell = list(zip(np.floor(b.latitude / 0.5).astype(int), np.floor(b.longitude / 0.5).astype(int), strict=True))
    cell = pd.Series(cell, index=b.index)
    counts = cell.value_counts()
    dense = set(counts[counts >= 50].index)
    comp: dict[tuple, int] = {}
    for start in sorted(dense):
        if start in comp:
            continue
        cid, stack = len(set(comp.values())), [start]
        comp[start] = cid
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb in dense and nb not in comp:
                        comp[nb] = cid
                        stack.append(nb)
    metro_id = cell.map(comp).fillna(-1).astype(int)
    names = {}
    for mid, g in b[metro_id >= 0].groupby(metro_id[metro_id >= 0]):
        city, state = Counter(zip(g.city.str.strip().str.title(), g.state, strict=True)).most_common(1)[0][0]
        names[mid] = f"{city}, {state}"
    return metro_id.map(names).fillna("")


def build_restaurants(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    b = con.sql(f"""
        SELECT *, string_split(categories, ', ') AS cat_list
        FROM read_json_auto('{raw("business")}', sample_size=-1) ORDER BY business_id
    """).df()
    b["cat_list"] = b.cat_list.apply(lambda c: list(c) if isinstance(c, (list, np.ndarray)) else [])
    b = b[(assign_metros(b) == METRO) & b.cat_list.apply(lambda c: "Restaurants" in c)].reset_index(drop=True)
    attrs = pd.DataFrame([parse_attributes(a if isinstance(a, dict) else None) for a in b.attributes])
    hours = [parse_hours(h if isinstance(h, dict) else None) for h in b.hours]
    rest = pd.DataFrame({
        "business_id": b.business_id, "name": b.name, "address": b.address, "city": b.city.str.strip(),
        "state": b.postal_code.map(state_from_zip).fillna(b.state),  # the ZIP code overrides state typos
        "postal_code": b.postal_code, "latitude": b.latitude, "longitude": b.longitude,
        "yelp_stars": b.stars, "yelp_review_count": b.review_count, "is_open": b.is_open.astype(bool),
        "categories": [[c for c in lst if c not in ("Restaurants", "Food")] for lst in b.cat_list],
        "hours_json": [json.dumps(h) if h is not None else None for h in hours],
    })
    return pd.concat([rest, attrs], axis=1)


def build_item_context(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Review/tip features per restaurant, using only text written before ``CUTOFF`` (no leakage into the test)."""
    rv = con.sql(f"""
        SELECT business_id, stars, date, text FROM review_text WHERE date < TIMESTAMP '{CUTOFF}'
        ORDER BY business_id, date DESC
    """).df()
    tp = con.sql(f"""
        SELECT business_id, date, text FROM tip_text WHERE date < TIMESTAMP '{CUTOFF}'
        ORDER BY business_id, date DESC
    """).df()
    g = rv.groupby("business_id", sort=False)
    ctx = pd.DataFrame({"n_reviews": g.size(), "avg_review_stars": g.stars.mean()})
    ctx["review_doc"] = g.head(REVIEWS_PER_DOC).groupby("business_id").text.apply(" ".join)
    snip = g.head(SNIPPETS).assign(text=lambda d: d.text.str.slice(0, 320).str.replace(r"\s+", " ", regex=True),
                                   date=lambda d: d.date.dt.strftime("%Y-%m-%d"),
                                   stars=lambda d: d.stars.astype(float))
    ctx["snippets"] = snip.groupby("business_id")[["stars", "date", "text"]].apply(
        lambda d: d.to_dict(orient="records"))
    t = tp.groupby("business_id", sort=False)
    tips = pd.DataFrame({"n_tips": t.size(), "tip_doc": t.head(TIPS_PER_DOC).groupby("business_id").text.apply(
        " ".join)})
    ctx = ctx.join(tips, how="outer")
    rest_ids = con.sql("SELECT business_id FROM resto").df().business_id
    ctx = ctx.reindex(rest_ids)
    ctx[["n_reviews", "n_tips"]] = ctx[["n_reviews", "n_tips"]].fillna(0).astype(int)
    ctx[["review_doc", "tip_doc"]] = ctx[["review_doc", "tip_doc"]].fillna("")
    ctx["snippets"] = ctx.snippets.apply(lambda s: s if isinstance(s, list) else [])
    ctx = ctx.rename_axis("business_id").reset_index()
    return ctx[["business_id", "n_reviews", "avg_review_stars", "n_tips", "review_doc", "tip_doc", "snippets"]]


def build() -> None:
    t0 = time.time()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tmp = (PROCESSED / "_duckdb_tmp").as_posix()
    con = duckdb.connect()
    con.sql(f"SET memory_limit='8GB'; SET temp_directory='{tmp}'")

    # ---- restaurants (written below, once the review/tip context is known)
    rest = build_restaurants(con)
    con.register("resto", rest[["business_id"]])

    # ---- raw reviews and tips of the metro's restaurants (one pass over each JSON file)
    con.sql(f"""
        CREATE TEMP TABLE review_text AS
        SELECT r.review_id, r.user_id, r.business_id, r.stars::TINYINT AS stars, {local_ts('r.date')} AS date, r.text
        FROM read_json('{raw("review")}', format='newline_delimited', columns={{
            review_id:'VARCHAR', user_id:'VARCHAR', business_id:'VARCHAR', stars:'DOUBLE',
            text:'VARCHAR', date:'TIMESTAMP'}}) r
        SEMI JOIN resto USING (business_id)
        -- a few reviews were submitted twice (same user, restaurant and second, new review_id): keep one
        QUALIFY row_number() OVER (PARTITION BY r.user_id, r.business_id, r.date ORDER BY r.review_id) = 1
    """)
    con.sql(f"""
        CREATE TEMP TABLE tip_text AS
        SELECT t.user_id, t.business_id, {local_ts('t.date')} AS date, t.text
        FROM read_json('{raw("tip")}', format='newline_delimited', columns={{
            user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR', date:'TIMESTAMP'}}) t
        SEMI JOIN resto USING (business_id)
    """)

    # ---- users: id and name of those who reviewed a metro restaurant before TEST_END (snapshot stats and the join
    # date are NOT kept, D5/D12)
    users = con.sql(f"""
        SELECT u.user_id, u.name
        FROM read_json('{raw("user")}', format='newline_delimited', maximum_object_size=100000000,
                       columns={{user_id:'VARCHAR', name:'VARCHAR'}}) u
        SEMI JOIN (SELECT user_id FROM review_text WHERE date < TIMESTAMP '{TEST_END}') f USING (user_id)
        ORDER BY u.user_id
    """).df()
    users.to_parquet(TABLES["users"], index=False)
    print(f"users: {len(users):,}", flush=True)

    # ---- interactions: every review before TEST_END of a known user (D11, D12), no text
    con.register("known_users", users[["user_id"]])
    inter = con.sql(f"""
        SELECT review_id, user_id, business_id, stars, date FROM review_text SEMI JOIN known_users USING (user_id)
        WHERE date < TIMESTAMP '{TEST_END}'
        ORDER BY user_id, date, review_id
    """).df()
    inter.to_parquet(TABLES["interactions"], index=False)
    print(f"interactions: {len(inter):,} (before {TEST_END})", flush=True)

    # ---- review/tip context (before CUTOFF): display fields -> restaurants, text documents -> item_text
    ctx = build_item_context(con)
    rest = rest.merge(ctx[["business_id", *CONTEXT_COLS]], on="business_id", how="left", validate="one_to_one")
    rest.to_parquet(TABLES["restaurants"], index=False)
    print(f"restaurants: {len(rest):,} x {rest.shape[1]} columns", flush=True)
    ctx[["business_id", *TEXT_COLS]].to_parquet(TABLES["item_text"], index=False)
    print(f"item_text: {len(ctx):,} restaurants (text before {CUTOFF})  [{time.time() - t0:.0f}s]", flush=True)
    con.close()


if __name__ == "__main__":
    build()
