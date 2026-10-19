"""Fit the served models and write them to ``artifacts/serving``.

The served models are fitted on everything before ``SERVING_CUTOFF`` (= the fit period of the main
test protocol) with the hyper-parameters chosen on validation, so the web "Lab" page can show which
recommendations a Yelp user really visited afterwards. Requires ``experiments/results/best_params.json``,
``hybrid_params.json`` and ``ltr_ranker.pkl`` (produced by ``python -m recsys.experiments.run``).

Usage: ``python -m recsys.serving.build``
"""

from __future__ import annotations

import json
import pickle
import shutil
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import ARTIFACTS, COLD_USER_MAX, LIKE_THRESHOLD, PROCESSED, RESULTS, SEED, SERVING_CUTOFF
from recsys.data.dataset import load_reviews, make_split
from recsys.experiments.run import HYBRID_SOURCES, build
from recsys.models.content import ContentIndex
from recsys.models.knn import prune_topk_dense
from recsys.models.session import SKNN, build_sessions

OUT = ARTIFACTS / "serving"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_personas(split, n_per_group: int = 6) -> pd.DataFrame:
    """Yelp users the lecturer can log in as: they have a history and liked restaurants in the test period."""
    t = split.target[(split.target.uidx >= 0) & (split.target.iidx >= 0) & (split.target.stars >= LIKE_THRESHOLD)]
    seen = np.asarray(split.X[t.uidx.to_numpy(), t.iidx.to_numpy()]).ravel()
    t = t[seen == 0]
    cnt = split.user_counts()
    stats = t.groupby("uidx").size().rename("test_likes").reset_index()
    stats["n_hist"] = cnt[stats.uidx]
    users = pd.read_parquet(PROCESSED / "users.parquet").set_index("user_id")
    rng = np.random.default_rng(SEED)
    picks = []
    for label, lo, hi in (("Người dùng mới (1–4 đánh giá)", 2, COLD_USER_MAX), ("Người dùng quen (5–30)", 8, 30),
                          ("Người dùng rất tích cực (>30)", 31, 10_000)):
        g = stats[(stats.n_hist >= lo) & (stats.n_hist <= hi) & (stats.test_likes >= 2)]
        g = g.sample(min(n_per_group, len(g)), random_state=int(rng.integers(1e9)))
        for _, r in g.iterrows():
            uid = split.users[r.uidx]
            picks.append({"yelp_user_id": uid, "name": users.name.get(uid, "Yelp user"), "group": label,
                          "n_history": int(r.n_hist), "n_test_likes": int(r.test_likes)})
    return pd.DataFrame(picks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((RESULTS / "best_params.json").read_text())
    hyb = json.loads((RESULTS / "hybrid_params.json").read_text())
    split = make_split("main", "test")  # fit period ends at SERVING_CUTOFF
    assert str(split.fit_end.date()) == SERVING_CUTOFF
    log(f"serving split {split.X.shape}, nnz={split.X.nnz}")

    content = ContentIndex(split.fit_end)
    log("content index built")
    models = {}
    for f in HYBRID_SOURCES:
        m = build(f, best[f], split)
        if f == "Content":
            m.index = content
        models[f] = m.fit(split)
        models[f].name = f
        log(f"fitted {f}")
    # EASE's dense item-item matrix is ~600 MB; keep the 300 largest weights of each item column.
    models["EASE"].W = prune_topk_dense(models["EASE"].W.T, 300).T.tocsr()

    # session model over all sessions before the cutoff
    rv = load_reviews()
    idx = pd.Index(split.items)
    sessions = build_sessions(rv[rv.date < split.fit_end].assign(iidx=lambda d: idx.get_indexer(d.business_id)))
    sknn = SKNN(decay=True).fit(sessions, split.n_items)
    log(f"session model: {len(sessions)} sessions")

    # trending = reviews in the last 180 days before the cutoff
    recent = rv[(rv.date >= split.fit_end - pd.Timedelta(days=180)) & (rv.date < split.fit_end)]
    trending = recent.groupby("business_id").size()

    personas = pick_personas(split)
    log(f"personas: {len(personas)}")

    # three most recent review snippets per restaurant (before the cutoff) for the detail page
    txt = pd.read_parquet(PROCESSED / "reviews_text.parquet", columns=["business_id", "stars", "date", "text"])
    txt = txt[txt.date < split.fit_end].sort_values("date", ascending=False).groupby("business_id").head(3)
    txt = txt.assign(text=txt.text.str.slice(0, 320).str.replace(r"\s+", " ", regex=True),
                     date=txt.date.dt.strftime("%Y-%m-%d"), stars=txt.stars.astype(float))
    txt.to_parquet(OUT / "snippets.parquet", index=False)
    (OUT / "results").mkdir(exist_ok=True)
    for f in RESULTS.glob("*.csv"):
        shutil.copy(f, OUT / "results" / f.name)

    models["ALS"].U = None  # recomputed by fold-in on demand (saves ~300 MB)
    models["Content"].index, models["Content"].V = None, None  # stored once in content.pkl
    for m in models.values():
        m.split = None
    with open(OUT / "split.pkl", "wb") as fh:
        pickle.dump({"users": split.users, "items": split.items, "X": sp.csr_matrix(split.X),
                     "item_lat": split.item_lat, "item_lon": split.item_lon, "fit_end": split.fit_end,
                     "target": split.target[["user_id", "business_id", "stars", "date", "uidx", "iidx"]]}, fh)
    with open(OUT / "models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    with open(OUT / "content.pkl", "wb") as fh:
        pickle.dump(content, fh)
    with open(OUT / "session.pkl", "wb") as fh:
        pickle.dump(sknn, fh)
    with open(RESULTS / "ltr_ranker.pkl", "rb") as fh:
        ltr = pickle.load(fh)
    with open(OUT / "ltr.pkl", "wb") as fh:
        pickle.dump(ltr, fh)
    trending.to_frame("n").to_parquet(OUT / "trending.parquet")
    personas.to_parquet(OUT / "personas.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps({"cutoff": SERVING_CUTOFF, "hybrid": hyb, "best_params": best,
                                               "n_users": split.n_users, "n_items": split.n_items},
                                              indent=2, default=str))
    log(f"artifacts written to {OUT}")


if __name__ == "__main__":
    main()
