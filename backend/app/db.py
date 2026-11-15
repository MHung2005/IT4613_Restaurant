"""Application database (SQLite, ``data/app.db``): registered accounts and the ratings they give on the website.

This is separate from the four Yelp tables of ``data/processed``: an account's signup form (``profile``) and
ratings are what the recommenders use for a customer who has no Yelp history.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from recsys.config import DATA

DB_PATH = Path(os.environ.get("APP_DB", DATA / "app.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id            INTEGER PRIMARY KEY,
    email         TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    yelp_user_id  TEXT,              -- set for the demo accounts of sample Yelp users
    profile       TEXT NOT NULL,     -- JSON answers of the signup form
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account_ratings (
    account_id  INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    business_id TEXT NOT NULL,
    stars       REAL NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (account_id, business_id)
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.executescript(SCHEMA)


def get_db() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def create_account(con: sqlite3.Connection, email: str, name: str, password_hash: str, profile: dict,
                   yelp_user_id: str | None = None) -> int:
    cur = con.execute("INSERT INTO accounts (email, name, password_hash, yelp_user_id, profile, created_at) "
                      "VALUES (?, ?, ?, ?, ?, ?)", (email, name, password_hash, yelp_user_id, json.dumps(profile),
                                                     now()))
    return int(cur.lastrowid)


def get_account(con: sqlite3.Connection, *, account_id: int | None = None, email: str | None = None) -> dict | None:
    row = con.execute("SELECT * FROM accounts WHERE id = ? OR email = ?", (account_id, email)).fetchone()
    return None if row is None else dict(row) | {"profile": json.loads(row["profile"])}


def set_profile(con: sqlite3.Connection, account_id: int, profile: dict) -> None:
    con.execute("UPDATE accounts SET profile = ? WHERE id = ?", (json.dumps(profile), account_id))


def ratings(con: sqlite3.Connection, account_id: int) -> list[tuple[str, float]]:
    rows = con.execute("SELECT business_id, stars FROM account_ratings WHERE account_id = ? ORDER BY created_at",
                       (account_id,)).fetchall()
    return [(r["business_id"], float(r["stars"])) for r in rows]


def ratings_timed(con: sqlite3.Connection, account_id: int) -> list[tuple[str, float, str]]:
    """Like :func:`ratings` plus the time each rating was last given (ISO, UTC)."""
    rows = con.execute("SELECT business_id, stars, created_at FROM account_ratings WHERE account_id = ? "
                       "ORDER BY created_at", (account_id,)).fetchall()
    return [(r["business_id"], float(r["stars"]), r["created_at"]) for r in rows]


def set_rating(con: sqlite3.Connection, account_id: int, business_id: str, stars: float | None) -> None:
    if stars is None:
        con.execute("DELETE FROM account_ratings WHERE account_id = ? AND business_id = ?", (account_id, business_id))
    else:
        con.execute("INSERT INTO account_ratings VALUES (?, ?, ?, ?) ON CONFLICT (account_id, business_id) "
                    "DO UPDATE SET stars = excluded.stars, created_at = excluded.created_at",
                    (account_id, business_id, stars, now()))
