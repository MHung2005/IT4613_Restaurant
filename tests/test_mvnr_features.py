import zlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.data import mvnr_features as mf
from recsys.data.dataset import Split
from recsys.data.mvnr_features import MIN_DF_CAT, TEXT_DIM, TextManifest, build_features, category_vocabulary
from recsys.data.parsing import BOOL_ATTRS, DICT_ATTRS, ENUM_ATTRS
from recsys.models.content import attribute_matrix

FIT_END = pd.Timestamp("2019-01-01")
IDS = [f"b{i:02d}" for i in range(12)]
CATS = {  # 'Pizza' x3, 'Sushi' x2 (b03 is outside the CF items), 'Vegan' x1 (b05 only), 'Diner' x1 (b06 only)
    "b00": ["Pizza", "Italian"], "b01": ["Pizza"], "b02": ["Italian", "Pizza", "Pizza"], "b03": ["Sushi"],
    "b04": ["Sushi", "Italian"], "b05": ["Vegan"], "b06": ["Diner"], "b07": [], "b08": ["Italian"],
    "b09": [], "b10": [], "b11": [],
}
CF_ITEMS = ["b08", "b00", "b04", "b02", "b05", "b01"]  # shuffled w.r.t. the table order, b03/b06/b07.. not in CF


def stub_embeddings(ids, dim: int = TEXT_DIM) -> pd.DataFrame:
    """Deterministic fake Sentence-BERT vectors: one seeded vector per business id."""
    vecs = [np.random.default_rng(zlib.crc32(b.encode())).normal(size=dim).astype(np.float32) for b in ids]
    return pd.DataFrame({"business_id": list(ids), "embedding": vecs})


def make_rest(ids=IDS) -> pd.DataFrame:
    n = len(ids)
    rng = np.random.default_rng(0)
    cols: dict[str, object] = {"business_id": list(ids), "categories": [CATS[i] for i in ids],
                               "price": rng.choice([1.0, 2.0, 3.0, 4.0, np.nan], n)}
    for col in BOOL_ATTRS.values():
        cols[col] = pd.Series(rng.choice([True, False, None], n), dtype=object)
    for col, allowed in ENUM_ATTRS.values():
        cols[col] = pd.Series(rng.choice([*sorted(set(allowed.values())), None], n), dtype=object)
    for prefix, keys in DICT_ATTRS.values():
        for k in keys:
            cols[f"{prefix}_{k}"] = pd.Series(rng.choice([True, False, None], n), dtype=object)
    return pd.DataFrame(cols)


def make_split(items=CF_ITEMS, fit_end=FIT_END) -> Split:
    n = len(items)
    X = sp.csr_matrix(np.ones((3, n), dtype=np.float32))
    return Split(fit_end=fit_end, target_end=pd.Timestamp("2019-07-01"), target=pd.DataFrame(),
                 users=np.arange(3).astype(str), items=np.array(items), X=X,
                 item_lat=np.full(n, 39.95), item_lon=np.full(n, -75.16), T=X.copy())


def manifest(cutoff=FIT_END) -> TextManifest:
    return TextManifest(cutoff=cutoff, reviews_per_doc=30, tips_per_doc=30, source_hash="stub")


@pytest.fixture
def rest() -> pd.DataFrame:
    return make_rest()


def test_features_are_aligned_to_cf_item_order(rest):
    split = make_split()
    f = build_features(stub_embeddings(IDS), manifest(), split, restaurants=rest)
    assert f.n_items == len(CF_ITEMS) and (f.items == np.array(CF_ITEMS)).all()
    f.assert_matches(split)
    pos = {b: i for i, b in enumerate(IDS)}
    A, names = attribute_matrix(rest)
    for j, b in enumerate(CF_ITEMS):  # row j describes split.items[j], whatever its row in the table
        np.testing.assert_array_equal(f.attr[j], A[pos[b]].toarray().ravel())
        np.testing.assert_array_equal(f.txt[j], stub_embeddings([b]).embedding[0])
        got = {f.cat_vocab[k] for k in np.flatnonzero(f.cat[j])}
        assert got == {c for c in CATS[b] if c in f.cat_vocab}
    assert f.attr_names == tuple(names)
    assert all(m.dtype == np.float32 for m in (f.cat, f.attr, f.txt))
    assert f.cat.shape == (len(CF_ITEMS), len(f.cat_vocab)) and f.txt.shape == (len(CF_ITEMS), TEXT_DIM)
    with pytest.raises(ValueError, match="not aligned"):
        f.assert_matches(make_split(items=CF_ITEMS[::-1]))


def test_category_vocabulary_min_df_counts_every_restaurant_once(rest):
    sets = [frozenset(c) for c in CATS.values()]
    vocab = category_vocabulary(sets)
    # Pizza: b00, b01, b02 (b02 lists it twice but counts once). Sushi: b03 + b04, and b03 is not a CF item.
    # Italian: b00, b02, b04, b08. Vegan and Diner occur once -> dropped.
    assert vocab == ("Italian", "Pizza", "Sushi")
    assert MIN_DF_CAT == 2
    f = build_features(stub_embeddings(IDS), manifest(), make_split(), restaurants=rest)
    assert f.cat_vocab == vocab
    assert f.cat.max() == 1.0  # binary, not counts: b02 lists Pizza twice
    row = {b: f.cat[j] for j, b in enumerate(CF_ITEMS)}
    assert row["b05"].sum() == 0  # its only category (Vegan) is below min_df: an all-zero row, not an error
    assert row["b02"].sum() == 2  # Italian + Pizza


def test_attributes_and_price_reuse_attribute_matrix_with_unknown_as_zero(rest):
    f = build_features(stub_embeddings(IDS), manifest(), make_split(), restaurants=rest)
    price_cols = [k for k, n in enumerate(f.attr_names) if n.startswith("price=")]
    assert len(price_cols) == 4
    pos = {b: i for i, b in enumerate(IDS)}
    for j, b in enumerate(CF_ITEMS):
        p = rest.price.iloc[pos[b]]
        expected = np.zeros(4) if np.isnan(p) else np.eye(4)[int(p) - 1]
        np.testing.assert_array_equal(f.attr[j, price_cols], expected)
    yes, no = f.attr_names.index("takeout=yes"), f.attr_names.index("takeout=no")
    unknown = rest.takeout.isna().to_numpy()
    for j, b in enumerate(CF_ITEMS):
        if unknown[pos[b]]:
            assert f.attr[j, yes] == 0 and f.attr[j, no] == 0


def test_manifest_cutoff_guard(rest):
    emb = stub_embeddings(IDS)
    with pytest.raises(ValueError, match="leak"):
        build_features(emb, manifest(FIT_END + pd.Timedelta(days=1)), make_split(), restaurants=rest)
    with pytest.raises(ValueError, match="leak"):  # the final-fit text cannot be used for the validation fit
        build_features(emb, manifest(pd.Timestamp("2019-07-01")), make_split(), restaurants=rest)
    build_features(emb, manifest(FIT_END), make_split(), restaurants=rest)  # equal cutoff: text is before fit_end
    build_features(emb, manifest(FIT_END - pd.Timedelta(days=30)), make_split(), restaurants=rest)
    final = make_split(fit_end=pd.Timestamp("2019-07-01"))  # a later fit period accepts the earlier text
    build_features(emb, manifest(FIT_END), final, restaurants=rest)


def test_unmapped_items_raise_instead_of_being_dropped(rest):
    emb = stub_embeddings(IDS)
    split = make_split(items=CF_ITEMS + ["zzz", "yyy"])
    with pytest.raises(ValueError, match=r"restaurants table: 2 of 8 CF items are missing"):
        build_features(emb, manifest(), split, restaurants=rest)
    with pytest.raises(ValueError, match=r"text table: 1 of 6 CF items are missing"):
        build_features(emb[emb.business_id != "b04"], manifest(), make_split(), restaurants=rest)
    with pytest.raises(ValueError, match="not unique"):
        build_features(pd.concat([emb, emb.iloc[:1]]), manifest(), make_split(), restaurants=rest)
    with pytest.raises(ValueError, match="not unique"):
        build_features(emb, manifest(), make_split(), restaurants=pd.concat([rest, rest.iloc[:1]]))


def test_input_validation_errors(rest):
    emb = stub_embeddings(IDS)
    with pytest.raises(ValueError, match="lacks the columns"):
        build_features(emb, manifest(), make_split(), restaurants=rest.drop(columns=["price", "alcohol"]))
    with pytest.raises(ValueError, match="lacks the column 'embedding'"):
        build_features(emb.drop(columns=["embedding"]), manifest(), make_split(), restaurants=rest)
    with pytest.raises(ValueError, match="vector of length 384"):
        build_features(stub_embeddings(IDS, dim=16), manifest(), make_split(), restaurants=rest)
    bad = emb.copy()
    bad.at[IDS.index("b00"), "embedding"] = np.full(TEXT_DIM, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="NaN"):
        build_features(bad, manifest(), make_split(), restaurants=rest)
    wrong = rest.copy()
    wrong["categories"] = ["Pizza"] * len(wrong)  # a bare string instead of a list of categories
    with pytest.raises(ValueError, match="list of strings"):
        build_features(emb, manifest(), make_split(), restaurants=wrong)
    single = rest.copy()
    single["categories"] = [[f"Cat{i}"] for i in range(len(single))]  # every category occurs once
    with pytest.raises(ValueError, match="no category occurs"):
        build_features(emb, manifest(), make_split(), restaurants=single)


def test_deterministic_and_independent_of_table_order_and_extra_rows(rest):
    emb = stub_embeddings(IDS + ["extra1", "extra2"])  # embeddings of restaurants outside the CF universe are ignored
    a = build_features(emb, manifest(), make_split(), restaurants=rest)
    b = build_features(emb.sample(frac=1, random_state=1).reset_index(drop=True), manifest(), make_split(),
                       restaurants=rest.sample(frac=1, random_state=2).reset_index(drop=True))
    for name in ("cat", "attr", "txt", "items"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.cat_vocab == b.cat_vocab and a.attr_names == b.attr_names


def test_builder_does_not_use_content_index_or_item_context(rest, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("must not be called")

    import recsys.data.dataset as dataset
    import recsys.models.content as content

    monkeypatch.setattr(content.ContentIndex, "__init__", boom)
    monkeypatch.setattr(content, "load_item_context", boom)
    monkeypatch.setattr(dataset, "load_item_context", boom)
    monkeypatch.setattr(mf, "load_restaurants", boom)  # restaurants were passed in: the table is not read from disk
    assert not hasattr(mf, "ContentIndex")
    build_features(stub_embeddings(IDS), manifest(), make_split(), restaurants=rest)
