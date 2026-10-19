"""Content-based recommendation.

Item representation (built for *all* restaurants of the metro, so new/rare restaurants are covered):

* ``cats``  TF-IDF over Yelp categories
* ``attrs`` one-hot of parsed attributes (price, alcohol, noise, ambience, meals, ...)
* ``text``  TF-IDF (1-2 grams) over the restaurant's most recent reviews + tips *before the fit cutoff*
* ``emb``   sentence embedding (all-MiniLM-L6-v2 through fastembed/ONNX) of the 3 most recent reviews

User profile per block = sum_i w_ui * v_i with w_ui = stars - 2.5 (dislikes push away);
score = sum_b weight_b * cos(profile_b, v_i).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.config import ARTIFACTS, PROCESSED
from recsys.data.dataset import Split, load_restaurants
from recsys.data.parsing import BOOL_ATTRS, DICT_ATTRS, ENUM_ATTRS
from recsys.models.base import Recommender

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_REVIEWS_PER_ITEM = 30
EMB_REVIEWS_PER_ITEM = 3
EMB_CHARS = 700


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


def load_item_texts(cutoff: pd.Timestamp, per_item: int) -> pd.DataFrame:
    """Most recent ``per_item`` reviews (+ tips) per restaurant strictly before ``cutoff``."""
    rv = pd.read_parquet(PROCESSED / "reviews_text.parquet", columns=["business_id", "date", "text"])
    tp = pd.read_parquet(PROCESSED / "tips.parquet", columns=["business_id", "date", "text"])
    allt = pd.concat([rv, tp], ignore_index=True)
    allt = allt[allt.date < cutoff].sort_values("date", ascending=False)
    return allt.groupby("business_id", sort=False).head(per_item)


class ContentIndex:
    """Feature blocks for all restaurants as of ``cutoff`` (row order = restaurants.parquet)."""

    def __init__(self, cutoff: pd.Timestamp, use_embeddings: bool = True, verbose: bool = True):
        t0 = time.time()
        self.cutoff = pd.Timestamp(cutoff)
        rest = load_restaurants()
        self.business_ids = rest.business_id.to_numpy()
        self.pos = pd.Index(self.business_ids)
        blocks: dict[str, sp.csr_matrix | np.ndarray] = {}

        self.cat_vectorizer = TfidfVectorizer(analyzer=_as_list, min_df=2)
        blocks["cats"] = self.cat_vectorizer.fit_transform(rest.categories.apply(list))
        A, self.attr_names = attribute_matrix(rest)
        blocks["attrs"] = sp.csr_matrix(normalize(A))

        texts = load_item_texts(self.cutoff, TEXT_REVIEWS_PER_ITEM)
        doc = texts.groupby("business_id").text.apply(" ".join)
        docs = doc.reindex(self.business_ids).fillna("").to_numpy()
        self.text_vectorizer = TfidfVectorizer(max_features=40000, min_df=5, max_df=0.5, ngram_range=(1, 2),
                                               stop_words="english", sublinear_tf=True, dtype=np.float32)
        blocks["text"] = self.text_vectorizer.fit_transform(docs)
        self.text_vectorizer.stop_words_ = None  # pruned-term set is huge and only needed for inspection
        if verbose:
            print(f"  content tf-idf blocks ready [{time.time() - t0:.0f}s]", flush=True)
        if use_embeddings:
            blocks["emb"] = self._embeddings(texts)
            if verbose:
                print(f"  content embeddings ready [{time.time() - t0:.0f}s]", flush=True)
        self.blocks = {k: (normalize(v) if sp.issparse(v) else normalize(v)).astype(np.float32)
                       for k, v in blocks.items()}
        self.blocks = {k: (sp.csr_matrix(v) if sp.issparse(v) else v) for k, v in self.blocks.items()}

    def _embeddings(self, texts: pd.DataFrame) -> np.ndarray:
        key = hashlib.md5(f"{EMB_MODEL}|{self.cutoff}|{EMB_REVIEWS_PER_ITEM}|{EMB_CHARS}".encode()).hexdigest()[:10]
        cache = ARTIFACTS / "cache" / f"emb_{key}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            if np.array_equal(z["ids"], self.business_ids):
                return z["emb"]
        from fastembed import TextEmbedding

        # one short document per restaurant (CPU budget): its most recent reviews, cut to ~150 tokens
        sub = texts.groupby("business_id", sort=False).head(EMB_REVIEWS_PER_ITEM)
        docs = sub.groupby("business_id").text.apply(lambda t: " ".join(x[:300] for x in t)[:EMB_CHARS])
        docs = docs[docs.str.len() > 0]
        model = TextEmbedding(EMB_MODEL, cache_dir=str(ARTIFACTS / "models"))
        vecs = np.vstack(list(model.embed(docs.tolist(), batch_size=64)))
        emb = pd.DataFrame(vecs, index=docs.index).reindex(self.business_ids).fillna(0).to_numpy(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, ids=self.business_ids, emb=emb)
        return emb

    def embed_query(self, text: str) -> np.ndarray:
        from fastembed import TextEmbedding

        if not hasattr(self, "_q"):
            self._q = TextEmbedding(EMB_MODEL, cache_dir=str(ARTIFACTS / "models"))
        v = np.asarray(next(iter(self._q.embed([text]))), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


DEFAULT_WEIGHTS = {"cats": 1.0, "attrs": 0.3, "text": 1.0, "emb": 1.0}


class ContentBased(Recommender):
    def __init__(self, index: ContentIndex | None = None, weights: dict[str, float] | None = None,
                 use_embeddings: bool = True, name: str = "Content"):
        self.index, self.weights, self.use_embeddings, self.name = index, dict(weights or DEFAULT_WEIGHTS), \
            use_embeddings, name

    def fit(self, split: Split) -> ContentBased:
        super().fit(split)
        if self.index is None or self.index.cutoff != split.fit_end:
            self.index = ContentIndex(split.fit_end, use_embeddings=self.use_embeddings)
        self.attach(self.index)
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

    def score_history(self, H: sp.csr_matrix, ctx: dict | None = None) -> np.ndarray:
        W = self.profile_weights(H)
        out = np.zeros((H.shape[0], self.split.n_items), dtype=np.float32)
        for b, V in self.V.items():
            P = W @ V
            P = P.toarray() if sp.issparse(P) else np.asarray(P)
            P = normalize(P)
            s = V @ P.T
            out += self.weights[b] * (s.T if not sp.issparse(s) else s.toarray().T)
        return out

    def item_vectors(self, block: str = "cats") -> np.ndarray:
        V = self.V.get(block, self.index.blocks[block][self.index.pos.get_indexer(self.split.items)])
        return V.toarray() if sp.issparse(V) else V
