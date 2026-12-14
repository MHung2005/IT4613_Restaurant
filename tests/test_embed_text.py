"""Embedding-artifact script: synthetic raw JSON and a stub encoder only (no Sentence-BERT, no real data)."""

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from recsys.data import embed_text
from recsys.data.embed_text import (
    build_artifact,
    build_documents,
    build_manifest,
    embed_documents,
    load_text_sources,
    validate_table,
    write_artifact,
)
from recsys.data.mvnr_features import TextManifest

DIM = 8
VAL_CUT = pd.Timestamp("2019-01-01")


def stub_encoder(texts):
    """Deterministic fake encoder: a vector derived from the text hash."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        digest = hashlib.sha256(t.encode()).digest()
        out[i] = np.frombuffer(digest[: DIM * 1], dtype=np.uint8).astype(np.float32) / 255.0
    return out


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    rv = lambda rid, uid, bid, text, date: {"review_id": rid, "user_id": uid, "business_id": bid, "text": text,  # noqa: E731
                                            "date": date, "stars": 4}
    _write_jsonl(d / "yelp_academic_dataset_review.json", [
        rv("r1", "u1", "A", "old one", "2018-01-01 12:00:00"),
        rv("r2", "u2", "A", "newer", "2018-06-01 12:00:00"),
        rv("r3", "u3", "A", "newest", "2018-12-01 12:00:00"),
        rv("r4", "u4", "A", "first half of 2019", "2019-03-01 12:00:00"),  # after the validation cutoff
        # UTC/local boundary (America/New_York is UTC-5 in winter)
        rv("r5", "u5", "B", "local 2018-12-31 23:59:59", "2019-01-01 04:59:59"),  # before the cutoff in local time
        rv("r6", "u6", "B", "local 2019-01-01 00:00:00", "2019-01-01 05:00:00"),  # exactly the cutoff: excluded
        # submitted twice (same user, restaurant, timestamp): counts once
        rv("r7", "u7", "C", "dup text", "2018-05-05 10:00:00"),
        rv("r8", "u7", "C", "dup text", "2018-05-05 10:00:00"),
        rv("r9", "u8", "C", "   ", "2018-05-06 10:00:00"),  # whitespace only: excluded
        rv("r10", "u9", "Z", "not in the id list", "2018-05-06 10:00:00"),
        rv("r11", "u1", "D", "mid 2019 only", "2019-05-06 10:00:00"),  # D has no text before the validation cutoff
        rv("r12", "u1", "A", "after the final cutoff", "2019-08-01 10:00:00"),
    ])
    _write_jsonl(d / "yelp_academic_dataset_tip.json", [
        {"user_id": "u1", "business_id": "A", "text": "tip a", "date": "2018-11-11 09:00:00", "compliment_count": 0},
        {"user_id": "u2", "business_id": "A", "text": "tip after", "date": "2019-02-02 09:00:00",
         "compliment_count": 0},
        {"user_id": "u3", "business_id": "T", "text": "tip only", "date": "2018-03-03 09:00:00",
         "compliment_count": 0},
    ])
    return d


IDS = ["A", "B", "C", "D", "T"]


# ---- reading and cutoff ------------------------------------------------------------------------------------------

def test_sources_are_strictly_before_cutoff_in_local_time(raw_dir):
    rv, tp = load_text_sources(raw_dir, IDS, VAL_CUT)
    assert set(rv.business_id) == {"A", "B", "C"}
    assert (rv.date < VAL_CUT).all() and (tp.date < VAL_CUT).all()
    assert "local 2018-12-31 23:59:59" in set(rv.text)
    assert "local 2019-01-01 00:00:00" not in set(rv.text)  # exactly at the cutoff
    assert "first half of 2019" not in set(rv.text) and "tip after" not in set(tp.text)


def test_final_cutoff_includes_text_validation_excludes(raw_dir):
    rv, _ = load_text_sources(raw_dir, IDS, pd.Timestamp("2019-07-01"))
    assert {"first half of 2019", "mid 2019 only"} <= set(rv.text)
    assert "after the final cutoff" not in set(rv.text)


def test_dedup_blank_and_unknown_business(raw_dir):
    rv, _ = load_text_sources(raw_dir, IDS, VAL_CUT)
    assert (rv.business_id == "C").sum() == 1  # duplicate counted once, blank text excluded
    assert "Z" not in set(rv.business_id)


def test_per_doc_limit_keeps_most_recent(raw_dir):
    rv, _ = load_text_sources(raw_dir, IDS, VAL_CUT, reviews_per_doc=2, tips_per_doc=1)
    assert rv[rv.business_id == "A"].text.tolist() == ["newest", "newer"]


def test_missing_raw_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_text_sources(tmp_path, IDS, VAL_CUT)


# ---- documents ---------------------------------------------------------------------------------------------------

def test_documents_order_and_meta(raw_dir):
    rv, tp = load_text_sources(raw_dir, IDS, VAL_CUT)
    docs, meta = build_documents(rv, tp, VAL_CUT)
    assert docs.business_id.tolist() == ["A", "B", "C", "T"]  # D has no text: no row, nothing substituted
    # reviews newest-first, then tips
    assert docs.set_index("business_id").document["A"] == "newest newer old one tip a"
    assert meta["text_start"] == pd.Timestamp("2018-01-01 07:00:00")  # 12:00 UTC -> 07:00 local
    assert meta["text_end"] < VAL_CUT
    assert len(meta["source_hash"]) == 64


def test_documents_are_deterministic_under_input_shuffle(raw_dir):
    rv, tp = load_text_sources(raw_dir, IDS, VAL_CUT)
    a, ma = build_documents(rv, tp, VAL_CUT)
    b, mb = build_documents(rv.sample(frac=1, random_state=1), tp.sample(frac=1, random_state=2), VAL_CUT)
    pd.testing.assert_frame_equal(a, b)
    assert ma["source_hash"] == mb["source_hash"]


def test_hash_changes_with_text(raw_dir):
    rv, tp = load_text_sources(raw_dir, IDS, VAL_CUT)
    _, m1 = build_documents(rv, tp, VAL_CUT)
    rv2 = rv.copy()
    rv2.loc[rv2.index[0], "text"] += "!"
    assert build_documents(rv2, tp, VAL_CUT)[1]["source_hash"] != m1["source_hash"]


def test_documents_reject_text_at_or_after_cutoff():
    rv = pd.DataFrame({"business_id": ["A"], "review_id": ["r"], "date": [VAL_CUT], "text": ["x"]})
    tp = pd.DataFrame(columns=["business_id", "user_id", "date", "text"])
    with pytest.raises(ValueError, match="at or after the cutoff"):
        build_documents(rv, tp, VAL_CUT)


def test_documents_reject_null_text():
    rv = pd.DataFrame({"business_id": ["A"], "review_id": ["r"], "date": [pd.Timestamp("2018-01-01")], "text": [None]})
    tp = pd.DataFrame(columns=["business_id", "user_id", "date", "text"])
    with pytest.raises(ValueError, match="null text"):
        build_documents(rv, tp, VAL_CUT)


def test_documents_without_any_text_raise():
    empty_r = pd.DataFrame(columns=["business_id", "review_id", "date", "text"])
    empty_t = pd.DataFrame(columns=["business_id", "user_id", "date", "text"])
    with pytest.raises(ValueError, match="no restaurant has any text"):
        build_documents(empty_r, empty_t, VAL_CUT)


# ---- embedding and validation ------------------------------------------------------------------------------------

def _docs():
    return pd.DataFrame({"business_id": ["A", "B", "C"], "document": ["a", "b", "c"]})


def test_embed_is_batched_identically():
    t1 = embed_documents(_docs(), stub_encoder, DIM, batch_size=1)
    t3 = embed_documents(_docs(), stub_encoder, DIM, batch_size=3)
    assert np.array_equal(np.stack(t1.embedding), np.stack(t3.embedding))
    assert np.stack(t1.embedding).dtype == np.float32


@pytest.mark.parametrize("bad", [
    lambda texts: np.zeros((len(texts), DIM + 1)),  # wrong dimension
    lambda texts: np.zeros((len(texts) - 1, DIM)),  # wrong row count
    lambda texts: np.full((len(texts), DIM), np.nan),  # NaN
    lambda texts: np.full((len(texts), DIM), np.inf),  # inf
])
def test_embed_rejects_bad_encoder_output(bad):
    with pytest.raises(ValueError):
        embed_documents(_docs(), bad, DIM)


def test_validate_table_rejects_duplicates_and_bad_ids():
    emb = [np.zeros(DIM, dtype=np.float32)] * 2
    with pytest.raises(ValueError, match="not unique"):
        validate_table(pd.DataFrame({"business_id": ["A", "A"], "embedding": emb}), DIM)
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_table(pd.DataFrame({"business_id": ["A", ""], "embedding": emb}), DIM)
    with pytest.raises(ValueError, match="lacks the column"):
        validate_table(pd.DataFrame({"business_id": ["A"]}), DIM)
    with pytest.raises(ValueError, match="empty"):
        validate_table(pd.DataFrame({"business_id": [], "embedding": []}), DIM)


def test_manifest_rejects_text_end_at_cutoff():
    meta = {"text_start": pd.Timestamp("2018-01-01"), "text_end": VAL_CUT, "source_hash": "h"}
    with pytest.raises(ValueError, match="strictly before"):
        build_manifest(VAL_CUT, meta, 30, 30)


# ---- artifact ----------------------------------------------------------------------------------------------------

def _build(raw_dir, prefix, **kw):
    return build_artifact("validation", raw_dir, IDS, stub_encoder, prefix, dim=DIM, **kw)


def test_artifact_roundtrip_matches_runner_contract(raw_dir, tmp_path):
    prefix = tmp_path / "out" / "val"
    m = _build(raw_dir, prefix)
    table = pd.read_parquet(f"{prefix}.parquet")
    assert list(table.columns) == ["business_id", "embedding"]
    assert table.business_id.tolist() == ["A", "B", "C", "T"]
    assert all(len(v) == DIM for v in table.embedding)
    raw = json.loads((tmp_path / "out" / "val.manifest.json").read_text(encoding="utf-8"))
    assert set(raw) == {f.name for f in dataclasses.fields(TextManifest)}
    for key in ("cutoff", "text_start", "text_end"):  # same parsing as run_mvnr.read_text_artifact
        raw[key] = pd.Timestamp(raw[key])
    loaded = TextManifest(**raw)
    assert loaded == dataclasses.replace(m, dim=DIM) and loaded.cutoff == VAL_CUT
    assert loaded.reviews_per_doc == 30 and loaded.tips_per_doc == 30 and loaded.model == "all-MiniLM-L6-v2"


def test_artifact_is_reproducible(raw_dir, tmp_path):
    _build(raw_dir, tmp_path / "a")
    _build(raw_dir, tmp_path / "b")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a.parquet"), pd.read_parquet(tmp_path / "b.parquet"),
                                  check_exact=True)
    assert (tmp_path / "a.manifest.json").read_text() == (tmp_path / "b.manifest.json").read_text()


def test_artifact_refuses_to_overwrite(raw_dir, tmp_path):
    prefix = tmp_path / "val"
    _build(raw_dir, prefix)
    before = (tmp_path / "val.parquet").read_bytes()
    with pytest.raises(FileExistsError):
        _build(raw_dir, prefix)
    assert (tmp_path / "val.parquet").read_bytes() == before
    _build(raw_dir, prefix, overwrite=True)


def test_artifact_unknown_kind_and_duplicate_ids(raw_dir, tmp_path):
    with pytest.raises(ValueError, match="kind"):
        build_artifact("test", raw_dir, IDS, stub_encoder, tmp_path / "x", dim=DIM)
    with pytest.raises(ValueError, match="duplicates"):
        build_artifact("validation", raw_dir, ["A", "A"], stub_encoder, tmp_path / "x", dim=DIM)


def test_failed_build_leaves_no_files(raw_dir, tmp_path):
    bad = lambda texts: np.full((len(texts), DIM), np.nan)  # noqa: E731
    with pytest.raises(ValueError):
        build_artifact("validation", raw_dir, IDS, bad, tmp_path / "val", dim=DIM)
    assert not (tmp_path / "val.parquet").exists() and not (tmp_path / "val.manifest.json").exists()


def test_kinds_use_the_approved_cutoffs(raw_dir, tmp_path):
    assert embed_text.TEXT_CUTOFFS == {"validation": "2019-01-01", "final": "2019-07-01"}
    m = build_artifact("final", raw_dir, IDS, stub_encoder, tmp_path / "fin", dim=DIM)
    assert m.cutoff == pd.Timestamp("2019-07-01") and m.text_end >= VAL_CUT  # text of 2019-03 is in the final table


def test_write_artifact_validates_before_writing(tmp_path):
    table = pd.DataFrame({"business_id": ["A"], "embedding": [np.zeros(DIM + 1, dtype=np.float32)]})
    with pytest.raises(ValueError):
        write_artifact(table, TextManifest(cutoff=VAL_CUT, dim=DIM), tmp_path / "x")
    assert not (tmp_path / "x.parquet").exists()


def test_import_does_not_load_sentence_transformers():
    import sys

    assert "sentence_transformers" not in sys.modules
