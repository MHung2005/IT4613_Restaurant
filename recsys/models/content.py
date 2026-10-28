"""Content-based recommendation.

Item representation, built for *all* restaurants of the metro (so restaurants outside the CF universe are covered):

* ``cats``  TF-IDF over Yelp categories (``restaurants`` table)
* ``attrs`` one-hot of parsed attributes: price, alcohol, noise, ambience, meals, ... (``restaurants`` table)
* ``text``  TF-IDF (1-2 grams) over the restaurant's recent reviews + tips (``item_context`` table,
            text written before the cutoff only)

User profile per block = sum_i w_ui * v_i with w_ui = stars - 2.5 (dislikes push away);
score = sum_b weight_b * cos(profile_b, v_i).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.dataset import Split, load_item_context, load_restaurants
from recsys.data.parsing import BOOL_ATTRS, DICT_ATTRS, ENUM_ATTRS
from recsys.models.base import Recommender


def _as_list(cats) -> list[str]:
    """Analyzer for the category vectorizer (module-level so the index can be pickled)."""
    return list(cats)


def attribute_matrix(rest: pd.DataFrame) -> tuple[sp.csr_matrix, list[str]]:
    cols: dict[str, np.ndarray] = {}
    for col in BOOL_ATTRS.values():
        v = rest[col]
        cols[f"{col}=yes"] = (v == True).to_numpy(float)  # noqa: E712  (None/NaN = unknown -> 0)
        cols[f"{col}=no"] = (v == False).to_numpy(float)  # noqa: E712
    for col, allowed in ENUM_ATTRS.values():
        for val in sorted(set(allowed.values())):
            cols[f"{col}={val}"] = (rest[col] == val).to_numpy(float)
    for prefix, keys in DICT_ATTRS.values():
        for k in keys:
            cols[f"{prefix}_{k}"] = (rest[f"{prefix}_{k}"] == True).to_numpy(float)  # noqa: E712
    for p in (1, 2, 3, 4):
        cols[f"price={p}"] = (rest["price"] == p).to_numpy(float)
    names = list(cols)
    return sp.csr_matrix(np.column_stack([cols[n] for n in names])), names


class ContentIndex:
    """L2-normalised feature blocks for all restaurants (row order = restaurants table)."""

    def __init__(self, verbose: bool = True):
        t0 = time.time()
        rest = load_restaurants()
        self.business_ids = rest.business_id.to_numpy()
        self.pos = pd.Index(self.business_ids)
        blocks: dict[str, sp.csr_matrix] = {}

        self.cat_vectorizer = TfidfVectorizer(analyzer=_as_list, min_df=2)
        blocks["cats"] = self.cat_vectorizer.fit_transform(rest.categories.apply(list))
        A, self.attr_names = attribute_matrix(rest)
        blocks["attrs"] = A

        ctx = load_item_context().set_index("business_id").reindex(self.business_ids)
        docs = (ctx.review_doc.fillna("") + " " + ctx.tip_doc.fillna("")).to_numpy()
        self.text_vectorizer = TfidfVectorizer(max_features=40000, min_df=5, max_df=0.5, ngram_range=(1, 2),
                                               stop_words="english", sublinear_tf=True, dtype=np.float32)
        blocks["text"] = self.text_vectorizer.fit_transform(docs)
        self.text_vectorizer.stop_words_ = None  # pruned-term set is huge and only needed for inspection
        self.blocks = {k: sp.csr_matrix(normalize(v)).astype(np.float32) for k, v in blocks.items()}
        if verbose:
            print(f"  content index ready [{time.time() - t0:.0f}s]", flush=True)

    def similarity(self, row: int, weights: dict[str, float]) -> np.ndarray:
        """Weighted cosine similarity of restaurant ``row`` to every restaurant."""
        total = np.zeros(len(self.business_ids), dtype=np.float32)
        for b, w in weights.items():
            V = self.blocks[b]
            total += w * np.asarray((V @ V[row].T).todense()).ravel()
        return total / max(sum(weights.values()), 1e-9)


DEFAULT_WEIGHTS = {"cats": 1.0, "attrs": 0.3, "text": 1.0}


class ContentBased(Recommender):
    name = "Content"

    def __init__(self, index: ContentIndex | None = None, weights: dict[str, float] | None = None):
        self.index, self.weights = index, dict(weights or DEFAULT_WEIGHTS)

    def fit(self, split: Split) -> ContentBased:
        super().fit(split)
        self.attach(self.index or ContentIndex())
        return self

    def attach(self, index: ContentIndex) -> ContentBased:
        """(Re)bind the feature index, e.g. after unpickling a model saved without it."""
        self.index = index
        rows = index.pos.get_indexer(self.split.items)
        self.V = {b: m[rows] for b, m in index.blocks.items() if self.weights.get(b, 0) > 0}
        return self

    @staticmethod
    def profile_weights(H: sp.csr_matrix) -> sp.csr_matrix:
        W = H.copy().astype(np.float32)
        W.data = W.data - 2.5
        return W

    def score_history(self, H: sp.csr_matrix) -> np.ndarray:
        W = self.profile_weights(H)
        out = np.zeros((H.shape[0], self.split.n_items), dtype=np.float32)
        for b, V in self.V.items():
            P = normalize(sp.csr_matrix(W @ V))
            out += self.weights[b] * (P @ V.T).toarray()
        return out
