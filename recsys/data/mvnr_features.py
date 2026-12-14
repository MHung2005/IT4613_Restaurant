"""Item feature builder shared by MVNR and ST-MVNR (inputs of the multi-view item encoder).

Three views per restaurant, every matrix aligned to the **CF item index space** (row ``j`` = ``split.items[j]``):

* ``cat``  binary multi-hot over Yelp categories (vocabulary: categories with document frequency >= ``MIN_DF_CAT``
           over *all* restaurants of the table, counted once per restaurant)
* ``attr`` one-hot attributes and price from :func:`recsys.models.content.attribute_matrix` (unknown value -> 0)
* ``txt``  frozen Sentence-BERT vectors of the review/tip text, taken from a **precomputed** embedding table

This module never runs Sentence-BERT and never reads review text: producing the embedding table is a separate,
separately approved step. A :class:`TextManifest` travels with the table and records the cutoff the text was built for;
:func:`build_features` raises if that cutoff is later than ``split.fit_end`` (text written after the end of the fit
period would leak the target period into the item representation).

Index spaces: the ``restaurants`` table and the embedding table are indexed by ``business_id``; they are mapped to CF
columns through ``split.items``. A CF item missing from either table raises: nothing is dropped or filled in.
It deliberately does not use :class:`recsys.models.content.ContentIndex`, whose constructor always loads
``item_context`` (review/tip text before the global cutoff).

Limitation (provenance): categories, attributes and price come from the untimestamped Yelp ``business`` snapshot.
Their values at an earlier cutoff (e.g. the 2019-01-01 validation cutoff) cannot be verified, so they are treated as
static, exactly as the existing content-based model does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.data.dataset import Split, load_restaurants
from recsys.data.parsing import BOOL_ATTRS, DICT_ATTRS, ENUM_ATTRS
from recsys.models.content import attribute_matrix

MIN_DF_CAT = 2  # a category must occur in at least this many restaurants to get a column (same rule as ContentIndex)
TEXT_DIM = 384  # all-MiniLM-L6-v2


@dataclass(frozen=True)
class TextManifest:
    """Provenance of an embedding table. ``cutoff``: all embedded text was written strictly before this timestamp."""

    cutoff: pd.Timestamp
    reviews_per_doc: int | None = None
    tips_per_doc: int | None = None
    text_start: pd.Timestamp | None = None  # earliest / latest text date that went into the documents (if known)
    text_end: pd.Timestamp | None = None
    source_hash: str = ""  # hash of the text source the table was built from
    model: str = "all-MiniLM-L6-v2"
    dim: int = TEXT_DIM


@dataclass(frozen=True)
class ItemFeatures:
    """Feature matrices aligned to the CF item index space (float32, dense)."""

    items: np.ndarray  # business_id per row, a copy of ``split.items``
    cat: np.ndarray  # (N, V) binary multi-hot
    cat_vocab: tuple[str, ...]
    attr: np.ndarray  # (N, A)
    attr_names: tuple[str, ...]
    txt: np.ndarray  # (N, dim) frozen text embeddings
    manifest: TextManifest

    @property
    def n_items(self) -> int:
        return len(self.items)

    def assert_matches(self, split: Split) -> None:
        """Raise unless the rows are exactly the items of ``split`` in the same order."""
        if len(split.items) != self.n_items or not np.array_equal(split.items, self.items):
            raise ValueError("item features are not aligned with the CF items of this split")


def _required_columns() -> list[str]:
    cols = ["business_id", "categories", "price"]
    cols += list(BOOL_ATTRS.values())
    cols += [col for col, _ in ENUM_ATTRS.values()]
    cols += [f"{prefix}_{k}" for prefix, keys in DICT_ATTRS.values() for k in keys]
    return cols


def _category_sets(rest: pd.DataFrame) -> list[frozenset[str]]:
    out = []
    for bid, cats in zip(rest.business_id, rest.categories, strict=True):
        if not isinstance(cats, (list, tuple, np.ndarray)):
            raise ValueError(f"categories of business {bid!r} must be a list of strings, got {type(cats).__name__}")
        out.append(frozenset(str(c) for c in cats))
    return out


def category_vocabulary(cat_sets: list[frozenset[str]], min_df: int = MIN_DF_CAT) -> tuple[str, ...]:
    """Sorted categories that occur in at least ``min_df`` restaurants (each restaurant counts once)."""
    df: dict[str, int] = {}
    for s in cat_sets:
        for c in s:
            df[c] = df.get(c, 0) + 1
    return tuple(sorted(c for c, n in df.items() if n >= min_df))


def _rows_of(ids: pd.Series | np.ndarray, items: np.ndarray, what: str) -> np.ndarray:
    index = pd.Index(ids)
    if not index.is_unique:
        raise ValueError(f"{what}: business_id is not unique ({int(index.duplicated().sum())} duplicates)")
    rows = index.get_indexer(items)
    missing = np.flatnonzero(rows < 0)
    if len(missing):
        example = list(items[missing[:5]])
        raise ValueError(f"{what}: {len(missing)} of {len(items)} CF items are missing, e.g. {example}")
    return rows


def build_features(text_table: pd.DataFrame, manifest: TextManifest, split: Split,
                   restaurants: pd.DataFrame | None = None) -> ItemFeatures:
    """Build the item features of ``split``.

    ``text_table``: columns ``business_id`` and ``embedding`` (one vector of length ``manifest.dim`` per row), built
    from text written before ``manifest.cutoff``. ``restaurants`` defaults to the processed restaurants table.
    """
    if pd.Timestamp(manifest.cutoff) > pd.Timestamp(split.fit_end):
        raise ValueError(f"text cutoff {pd.Timestamp(manifest.cutoff)} is after the end of the fit period "
                         f"{pd.Timestamp(split.fit_end)}: the text would leak the target period")
    rest = load_restaurants() if restaurants is None else restaurants
    absent = [c for c in _required_columns() if c not in rest.columns]
    if absent:
        raise ValueError(f"restaurants table lacks the columns {absent}")
    for col in ("business_id", "embedding"):
        if col not in text_table.columns:
            raise ValueError(f"text table lacks the column {col!r}")

    items = np.asarray(split.items)
    rrows = _rows_of(rest.business_id, items, "restaurants table")
    trows = _rows_of(text_table.business_id, items, "text table")

    cat_sets = _category_sets(rest)  # vocabulary over every restaurant of the table, not only the CF universe
    vocab = category_vocabulary(cat_sets)
    if not vocab:
        raise ValueError(f"no category occurs in at least {MIN_DF_CAT} restaurants")
    col = {c: k for k, c in enumerate(vocab)}
    cat = np.zeros((len(items), len(vocab)), dtype=np.float32)
    for i, r in enumerate(rrows):
        for c in cat_sets[r]:
            if c in col:
                cat[i, col[c]] = 1.0

    A, attr_names = attribute_matrix(rest)
    attr = A[rrows].toarray().astype(np.float32)

    emb = text_table.embedding.iloc[trows]
    if any(np.ndim(v) != 1 or len(v) != manifest.dim for v in emb):
        raise ValueError(f"every embedding must be a vector of length {manifest.dim}")
    txt = np.stack([np.asarray(v, dtype=np.float32) for v in emb])
    if not np.isfinite(txt).all():
        raise ValueError("text embeddings contain NaN or infinite values")

    return ItemFeatures(items=items.copy(), cat=cat, cat_vocab=vocab, attr=attr, attr_names=tuple(attr_names),
                        txt=txt, manifest=manifest)
