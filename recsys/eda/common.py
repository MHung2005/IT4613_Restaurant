"""Shared helpers for the EDA notebooks in ``notebooks/eda/``.

Every number quoted in ``docs/eda_v2/EDA_REPORT.md`` comes from ``stats.json``, written here by
:func:`record_stat`; figures and tables go to ``docs/eda_v2/figures`` and ``docs/eda_v2/tables``.
"""

from __future__ import annotations

import json
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recsys.config import DOCS, TABLES

OUT = DOCS / "eda_v2"
FIGURES = OUT / "figures"
TABLES_OUT = OUT / "tables"
STATS = OUT / "stats.json"

for _d in (FIGURES, TABLES_OUT):
    _d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def _load(name: str, columns: tuple[str, ...] | None) -> pd.DataFrame:
    return pd.read_parquet(TABLES[name], columns=list(columns) if columns else None)


def load(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """One of ``restaurants``, ``users``, ``interactions``, ``item_text`` (cached; returns a copy)."""
    return _load(name, tuple(columns) if columns else None).copy()


CONTEXT_COLS = ["n_reviews", "n_tips", "avg_review_stars", "snippets"]


def load_context(columns: list[str] | None = None) -> pd.DataFrame:
    """Review/tip context per restaurant (restaurants-table order): the counts, mean stars and snippets stored in
    ``restaurants`` joined with the ``review_doc``/``tip_doc`` of ``item_text`` (docs/SCHEMA.md). ``columns`` selects
    a subset; ``business_id`` is always included."""
    ctx = load("restaurants", ["business_id", *CONTEXT_COLS]).merge(load("item_text"), on="business_id", how="left",
                                                                    validate="one_to_one")
    if columns:
        ctx = ctx[["business_id", *[c for c in columns if c != "business_id"]]]
    return ctx


def setup_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
        "axes.titlesize": 12, "axes.titleweight": "bold", "font.size": 10,
    })
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 80)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(TABLES_OUT / f"{name}.csv", index=index, encoding="utf-8")


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(v))
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def record_stat(section: str, values: dict) -> None:
    """Merge ``values`` into ``stats.json[section]`` (re-running a notebook overwrites its own keys)."""
    stats = json.loads(STATS.read_text(encoding="utf-8")) if STATS.exists() else {}
    stats.setdefault(section, {}).update(_jsonable(values))
    STATS.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


class Checks:
    """Collects pass/fail data-quality checks into a scorecard."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, table: str, check: str, passed: bool, detail: str = "") -> None:
        self.rows.append({"table": table, "check": check, "passed": bool(passed), "detail": detail})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)
