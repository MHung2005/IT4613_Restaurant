"""Build the Sentence-BERT item-text embedding artifact consumed by ``recsys.experiments.run_mvnr`` (``--text PREFIX``).

Output (the contract read by ``run_mvnr.read_text_artifact`` and ``mvnr_features.build_features``):

* ``PREFIX.parquet``        columns ``business_id`` and ``embedding`` (float32 vector of length ``dim``), sorted by id
* ``PREFIX.manifest.json``  the fields of :class:`recsys.data.mvnr_features.TextManifest`

Two kinds, each with a fixed text cutoff (the approved validation protocol):

* ``validation``  text written strictly before ``2019-01-01``
* ``final``       text written strictly before ``2019-07-01``

The text comes from the raw Yelp review and tip JSON files, not from ``item_context.parquet``: that table only holds
text before the global cutoff (2019-07-01), so it cannot serve the validation protocol. Timestamps are converted
from UTC to local time (``America/New_York``) exactly as the ETL does, and the cutoff is compared in local time.

Document of a restaurant = its ``reviews_per_doc`` most recent reviews followed by its ``tips_per_doc`` most recent tips
(before the cutoff), each part joined with a single space; ties in time are broken by ``review_id`` (reviews) or
``user_id`` and text (tips) so the output is deterministic. Reviews submitted twice (same user, restaurant, timestamp)
count once, as in the ETL. Whitespace-only texts are excluded; a null text raises.

A restaurant with no usable text before the cutoff gets **no row** (nothing is substituted or filled in with zeros): the
feature builder then raises for every CF item that is missing, which is the intended failure.

The encoder is injected (``encode(list[str]) -> (n, dim) array``); Sentence-BERT is imported lazily and only by
:func:`load_sbert_encoder`, which needs the optional ``mvnr-embed`` dependency group. Importing this module never loads
a model.

Usage (separate approval needed for real data / real weights)::

    uv run --group mvnr-embed python -m recsys.data.embed_text --kind validation --out data/text/val
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import recsys  # noqa: F401  (before numpy-heavy imports in entry points: BLAS thread settings)
from recsys.config import LOCAL_TZ, RAW
from recsys.data.etl import REVIEWS_PER_DOC, TIPS_PER_DOC, local_ts
from recsys.data.mvnr_features import TEXT_DIM, TextManifest

TEXT_CUTOFFS = {"validation": "2019-01-01", "final": "2019-07-01"}
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 64

Encoder = Callable[[list[str]], np.ndarray]


# ---- reading the raw text ----------------------------------------------------------------------------------------

def _sql_cutoff(cutoff: pd.Timestamp) -> str:
    return cutoff.strftime("%Y-%m-%d %H:%M:%S")


def load_text_sources(raw_dir: str | Path, business_ids: list[str], cutoff: pd.Timestamp,
                      reviews_per_doc: int = REVIEWS_PER_DOC, tips_per_doc: int = TIPS_PER_DOC,
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reviews and tips of ``business_ids`` written strictly before ``cutoff`` (local time).

    Only the ``*_per_doc`` most recent rows per restaurant are returned.
    Reviews: ``business_id, review_id, date, text``. Tips: ``business_id, user_id, date, text``.
    ``date`` is naive local wall-clock time.
    """
    raw_dir = Path(raw_dir)
    review_file = (raw_dir / "yelp_academic_dataset_review.json").as_posix()
    tip_file = (raw_dir / "yelp_academic_dataset_tip.json").as_posix()
    for f in (review_file, tip_file):
        if not Path(f).is_file():
            raise FileNotFoundError(f)
    cut = _sql_cutoff(cutoff)
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"business_id": list(business_ids)}))
    reviews = con.sql(f"""
        SELECT business_id, review_id, date, text FROM (
            SELECT *, row_number() OVER (PARTITION BY business_id ORDER BY date DESC, review_id) AS rk FROM (
                SELECT r.business_id, r.review_id, {local_ts('r.date')} AS date, r.text, r.user_id
                FROM read_json('{review_file}', format='newline_delimited', columns={{
                    review_id:'VARCHAR', user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR',
                    date:'TIMESTAMP'}}) r
                SEMI JOIN ids USING (business_id)
            ) WHERE date < TIMESTAMP '{cut}' AND coalesce(trim(text), 'x') <> ''  -- null passes: raised later
            QUALIFY row_number() OVER (PARTITION BY user_id, business_id, date ORDER BY review_id) = 1
        ) WHERE rk <= {int(reviews_per_doc)}
        ORDER BY business_id, date DESC, review_id
    """).df()
    tips = con.sql(f"""
        SELECT business_id, user_id, date, text FROM (
            SELECT *, row_number() OVER (PARTITION BY business_id ORDER BY date DESC, user_id, text) AS rk FROM (
                SELECT t.business_id, t.user_id, {local_ts('t.date')} AS date, t.text
                FROM read_json('{tip_file}', format='newline_delimited', columns={{
                    user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR', date:'TIMESTAMP'}}) t
                SEMI JOIN ids USING (business_id)
            ) WHERE date < TIMESTAMP '{cut}' AND coalesce(trim(text), 'x') <> ''
        ) WHERE rk <= {int(tips_per_doc)}
        ORDER BY business_id, date DESC, user_id, text
    """).df()
    con.close()
    return reviews, tips


# ---- documents ---------------------------------------------------------------------------------------------------

def _latest(df: pd.DataFrame, sort_cols: list[str], n: int, cutoff: pd.Timestamp, what: str) -> pd.DataFrame:
    """The ``n`` most recent usable rows per restaurant, after checking the temporal and text invariants."""
    if df.empty:
        return df
    if df.text.isna().any():
        raise ValueError(f"{what}: {int(df.text.isna().sum())} rows have a null text")
    if (pd.to_datetime(df.date) >= cutoff).any():
        raise ValueError(f"{what}: text written at or after the cutoff {cutoff} reached the embedding step")
    df = df[df.text.str.strip() != ""]
    df = df.sort_values(["business_id", "date", *sort_cols], ascending=[True, False, *[True] * len(sort_cols)],
                        kind="mergesort")
    return df.groupby("business_id", sort=False).head(n)


def build_documents(reviews: pd.DataFrame, tips: pd.DataFrame, cutoff: str | pd.Timestamp,
                    reviews_per_doc: int = REVIEWS_PER_DOC, tips_per_doc: int = TIPS_PER_DOC,
                    ) -> tuple[pd.DataFrame, dict]:
    """One document per restaurant that has usable text. Returns ``(docs, meta)``.

    ``docs``: ``business_id, document`` sorted by ``business_id``. ``meta``: ``text_start``, ``text_end`` (earliest and
    latest date of the texts that actually went into the documents) and ``source_hash`` (SHA-256 over the sorted
    ``(business_id, document)`` pairs, i.e. over exactly the text that is embedded).
    """
    cutoff = pd.Timestamp(cutoff)
    if reviews_per_doc < 0 or tips_per_doc < 0 or reviews_per_doc + tips_per_doc == 0:
        raise ValueError("reviews_per_doc and tips_per_doc must be >= 0 and not both 0")
    rv = _latest(reviews, ["review_id"], reviews_per_doc, cutoff, "reviews")
    tp = _latest(tips, ["user_id", "text"], tips_per_doc, cutoff, "tips")
    rdoc = rv.groupby("business_id").text.apply(" ".join) if len(rv) else pd.Series(dtype=str)
    tdoc = tp.groupby("business_id").text.apply(" ".join) if len(tp) else pd.Series(dtype=str)
    ids = sorted(set(rdoc.index) | set(tdoc.index))
    if not ids:
        raise ValueError("no restaurant has any text before the cutoff")
    docs = pd.DataFrame({"business_id": ids,
                         "document": [" ".join(p for p in (rdoc.get(b, ""), tdoc.get(b, "")) if p) for b in ids]})
    used = pd.to_datetime(pd.concat([rv.date, tp.date]))
    h = hashlib.sha256()
    for b, d in zip(docs.business_id, docs.document, strict=True):
        h.update(b.encode("utf-8") + b"\0" + d.encode("utf-8") + b"\0")
    return docs, {"text_start": used.min(), "text_end": used.max(), "source_hash": h.hexdigest()}


# ---- embedding and validation ------------------------------------------------------------------------------------

def validate_table(table: pd.DataFrame, dim: int) -> None:
    """Raise unless ids are non-empty strings and unique, and every embedding is a finite vector of length ``dim``."""
    for col in ("business_id", "embedding"):
        if col not in table.columns:
            raise ValueError(f"embedding table lacks the column {col!r}")
    if len(table) == 0:
        raise ValueError("embedding table is empty")
    ids = table.business_id
    if not all(isinstance(b, str) and b for b in ids):
        raise ValueError("business_id must be non-empty strings")
    if not ids.is_unique:
        raise ValueError(f"business_id is not unique ({int(ids.duplicated().sum())} duplicates)")
    for b, v in zip(ids, table.embedding, strict=True):
        if np.ndim(v) != 1 or len(v) != dim:
            raise ValueError(f"embedding of {b!r} must be a vector of length {dim}")
    if not np.isfinite(np.stack([np.asarray(v, dtype=np.float32) for v in table.embedding])).all():
        raise ValueError("embeddings contain NaN or infinite values")


def embed_documents(docs: pd.DataFrame, encode: Encoder, dim: int = TEXT_DIM,
                    batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """Encode ``docs.document`` in order, in fixed batches; returns ``business_id, embedding`` (float32)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    texts = docs.document.tolist()
    parts = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        out = np.asarray(encode(chunk))
        if out.shape != (len(chunk), dim):
            raise ValueError(f"encoder returned shape {out.shape}, expected {(len(chunk), dim)}")
        parts.append(out.astype(np.float32, copy=False))
    mat = np.concatenate(parts) if parts else np.zeros((0, dim), dtype=np.float32)
    table = pd.DataFrame({"business_id": docs.business_id.to_numpy(), "embedding": list(mat)})
    validate_table(table, dim)
    return table


def build_manifest(cutoff: str | pd.Timestamp, meta: dict, reviews_per_doc: int, tips_per_doc: int,
                   model: str = MODEL_NAME, dim: int = TEXT_DIM) -> TextManifest:
    cutoff = pd.Timestamp(cutoff)
    if pd.Timestamp(meta["text_end"]) >= cutoff:
        raise ValueError("latest text date is not strictly before the cutoff")
    return TextManifest(cutoff=cutoff, reviews_per_doc=reviews_per_doc, tips_per_doc=tips_per_doc,
                        text_start=pd.Timestamp(meta["text_start"]), text_end=pd.Timestamp(meta["text_end"]),
                        source_hash=meta["source_hash"], model=model, dim=dim)


# ---- writing -----------------------------------------------------------------------------------------------------

def write_artifact(table: pd.DataFrame, manifest: TextManifest, prefix: str | Path, overwrite: bool = False) -> None:
    """Write ``PREFIX.parquet`` and ``PREFIX.manifest.json``. Refuses to replace existing files unless ``overwrite``."""
    validate_table(table, manifest.dim)
    prefix = str(prefix)
    pq, mf = Path(f"{prefix}.parquet"), Path(f"{prefix}.manifest.json")
    if not overwrite and (pq.exists() or mf.exists()):
        raise FileExistsError(f"{pq} or {mf} already exists (pass overwrite=True / --overwrite to replace it)")
    pq.parent.mkdir(parents=True, exist_ok=True)
    raw = {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in asdict(manifest).items()}
    # write both to temporary files in the target directory, then rename: no half-written artifact under the final name
    with tempfile.TemporaryDirectory(dir=pq.parent) as tmp:
        t_pq, t_mf = Path(tmp) / "t.parquet", Path(tmp) / "t.json"
        table.sort_values("business_id", kind="mergesort").to_parquet(t_pq, index=False)
        t_mf.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(t_pq, pq)
        os.replace(t_mf, mf)


def build_artifact(kind: str, raw_dir: str | Path, business_ids: list[str], encode: Encoder, prefix: str | Path,
                   overwrite: bool = False, reviews_per_doc: int = REVIEWS_PER_DOC, tips_per_doc: int = TIPS_PER_DOC,
                   batch_size: int = BATCH_SIZE, model: str = MODEL_NAME, dim: int = TEXT_DIM) -> TextManifest:
    """The whole step: raw text -> documents -> embeddings -> artifact. ``encode`` is injected (stub in tests)."""
    if kind not in TEXT_CUTOFFS:
        raise ValueError(f"kind must be one of {sorted(TEXT_CUTOFFS)}")
    ids = list(dict.fromkeys(business_ids))
    if len(ids) != len(business_ids):
        raise ValueError("business_ids contains duplicates")
    if not ids:
        raise ValueError("no business ids given")
    cutoff = pd.Timestamp(TEXT_CUTOFFS[kind])
    prefix = str(prefix)
    if not overwrite and (Path(f"{prefix}.parquet").exists() or Path(f"{prefix}.manifest.json").exists()):
        raise FileExistsError(f"artifact {prefix!r} already exists (pass overwrite=True / --overwrite to replace it)")
    reviews, tips = load_text_sources(raw_dir, ids, cutoff, reviews_per_doc, tips_per_doc)
    docs, meta = build_documents(reviews, tips, cutoff, reviews_per_doc, tips_per_doc)
    table = embed_documents(docs, encode, dim, batch_size)
    manifest = build_manifest(cutoff, meta, reviews_per_doc, tips_per_doc, model, dim)
    write_artifact(table, manifest, prefix, overwrite)
    return manifest


# ---- real encoder (lazy, optional dependency; never called by the tests) -----------------------------------------

def load_sbert_encoder(model: str = MODEL_NAME, dim: int = TEXT_DIM) -> Encoder:
    """Sentence-BERT on CPU. Needs the ``mvnr-embed`` group; this is where the weights are downloaded/loaded."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError("sentence-transformers is not installed; use `uv run --group mvnr-embed ...`") from e
    st = SentenceTransformer(f"sentence-transformers/{model}", device="cpu")
    if st.get_sentence_embedding_dimension() != dim:
        raise ValueError(f"{model} produces {st.get_sentence_embedding_dimension()}-d vectors, expected {dim}")

    def encode(texts: list[str]) -> np.ndarray:
        return st.encode(texts, batch_size=len(texts), convert_to_numpy=True, show_progress_bar=False)

    return encode


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--kind", required=True, choices=sorted(TEXT_CUTOFFS))
    p.add_argument("--out", required=True, help="output prefix (PREFIX.parquet + PREFIX.manifest.json)")
    p.add_argument("--raw", default=str(RAW), help="directory with the raw Yelp JSON files")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    from recsys.data.dataset import load_restaurants

    ids = load_restaurants().business_id.tolist()
    manifest = build_artifact(args.kind, args.raw, ids, load_sbert_encoder(), args.out, args.overwrite,
                              batch_size=args.batch_size)
    print(f"{args.out}: kind={args.kind} cutoff={manifest.cutoff} text {manifest.text_start} .. {manifest.text_end} "
          f"(local time {LOCAL_TZ}) hash={manifest.source_hash[:12]}")


if __name__ == "__main__":
    main()
