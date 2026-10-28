"""Load the raw Yelp NDJSON files once into a DuckDB database (``data/interim/yelp.duckdb``).

Review/tip text is replaced by its length here; the text of the chosen metro is extracted
separately by :mod:`recsys.data.etl` to keep the database small.
"""

from __future__ import annotations

import time
from collections import Counter

import duckdb
import numpy as np
import pandas as pd

from recsys.config import INTERIM, RAW

DB_PATH = INTERIM / "yelp.duckdb"


def raw(name: str) -> str:
    return (RAW / f"yelp_academic_dataset_{name}.json").as_posix()


def connect(rebuild: bool = False, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    fresh = rebuild or not DB_PATH.exists()
    con = duckdb.connect(DB_PATH.as_posix(), read_only=read_only and not fresh)
    con.sql(f"SET memory_limit='8GB'; SET temp_directory='{(INTERIM / 'tmp').as_posix()}'")
    if fresh:
        build_db(con)
    return con


def build_db(con: duckdb.DuckDBPyConnection) -> None:
    t0 = time.time()
    con.sql(f"""
        CREATE OR REPLACE TABLE business AS
        SELECT *, string_split(categories, ', ') AS cat_list
        FROM read_json_auto('{raw("business")}', sample_size=-1)
    """)
    con.sql(f"""
        CREATE OR REPLACE TABLE review AS
        SELECT review_id, user_id, business_id, stars::TINYINT AS stars,
               useful, funny, cool, date, length(text) AS text_len
        FROM read_json('{raw("review")}', format='newline_delimited', columns={{
            review_id:'VARCHAR', user_id:'VARCHAR', business_id:'VARCHAR', stars:'DOUBLE',
            useful:'BIGINT', funny:'BIGINT', cool:'BIGINT', text:'VARCHAR', date:'TIMESTAMP'}})
    """)
    con.sql(f"""
        CREATE OR REPLACE TABLE tip AS
        SELECT user_id, business_id, date, compliment_count, length(text) AS text_len
        FROM read_json('{raw("tip")}', format='newline_delimited', columns={{
            user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR', date:'TIMESTAMP',
            compliment_count:'BIGINT'}})
    """)
    con.sql(f"""
        CREATE OR REPLACE TABLE users AS
        SELECT user_id, name, review_count, yelping_since, useful, funny, cool, fans, average_stars,
               elite,
               CASE WHEN friends IS NULL OR friends = 'None' THEN 0
                    ELSE len(string_split(friends, ', ')) END AS n_friends
        FROM read_json('{raw("user")}', format='newline_delimited', maximum_object_size=100000000,
            columns={{user_id:'VARCHAR', name:'VARCHAR', review_count:'BIGINT', yelping_since:'TIMESTAMP',
                     useful:'BIGINT', funny:'BIGINT', cool:'BIGINT', elite:'VARCHAR',
                     friends:'VARCHAR', fans:'BIGINT', average_stars:'DOUBLE'}})
    """)
    con.sql(f"""
        CREATE OR REPLACE TABLE checkin AS
        SELECT business_id, strptime(trim(ts), '%Y-%m-%d %H:%M:%S') AS ts
        FROM (SELECT business_id, unnest(string_split(date, ',')) AS ts
              FROM read_json('{raw("checkin")}', format='newline_delimited',
                             maximum_object_size=100000000,
                             columns={{business_id:'VARCHAR', date:'VARCHAR'}}))
    """)
    print(f"database built in {time.time() - t0:.0f}s", flush=True)


def assign_metros(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Data-driven metro areas: connected components of dense 0.5° lat/lon cells (D1)."""
    b = con.sql("SELECT business_id, city, state, latitude, longitude FROM business ORDER BY business_id").df()
    b["cell"] = list(zip(np.floor(b.latitude / 0.5).astype(int), np.floor(b.longitude / 0.5).astype(int),
                         strict=True))
    counts = b.cell.value_counts()
    dense = sorted(counts[counts >= 50].index)
    dense_set = set(dense)
    comp: dict[tuple, int] = {}
    for start in dense:
        if start in comp:
            continue
        cid, stack = len(set(comp.values())), [start]
        comp[start] = cid
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb in dense_set and nb not in comp:
                        comp[nb] = cid
                        stack.append(nb)
    b["metro_id"] = b.cell.map(comp).fillna(-1).astype(int)
    names = {}
    for mid, g in b[b.metro_id >= 0].groupby("metro_id"):
        city, state = Counter(zip(g.city.str.strip().str.title(), g.state, strict=True)).most_common(1)[0][0]
        names[mid] = f"{city}, {state}"
    b["metro"] = b.metro_id.map(names).fillna("(rải rác)")
    return b[["business_id", "metro", "state", "city"]]


def kcore(pairs: pd.DataFrame, u_min: int, i_min: int) -> pd.DataFrame:
    """Iteratively drop users with < u_min and items with < i_min interactions."""
    df = pairs
    while True:
        uc = df.groupby("user_id")["user_id"].transform("size")
        ic = df.groupby("business_id")["business_id"].transform("size")
        keep = (uc >= u_min) & (ic >= i_min)
        if keep.all():
            return df
        df = df[keep]
