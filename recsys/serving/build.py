"""Fit the served models and write them to ``artifacts/serving``.

The served models are fitted on every interaction before ``CUTOFF`` with the hyper-parameters of
:mod:`recsys.experiments.run`, so the web app can show which recommendations a Yelp user really visited
afterwards (the test period).

Usage: ``python -m recsys.serving.build``
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from recsys.config import ARTIFACTS, COLD_USER_MAX, CUTOFF, LIKE_THRESHOLD, SEED, TABLES
from recsys.data.dataset import make_split
from recsys.experiments.run import PARAMS, build, log
from recsys.models.content import ContentIndex

OUT = ARTIFACTS / "serving"


def pick_personas(split, n_per_group: int = 6) -> pd.DataFrame:
    """Sample Yelp users to browse as: they have a history and liked restaurants in the test period."""
    t = split.target[(split.target.uidx >= 0) & (split.target.iidx >= 0) & (split.target.stars >= LIKE_THRESHOLD)]
    seen = np.asarray(split.X[t.uidx.to_numpy(), t.iidx.to_numpy()]).ravel()
    t = t[seen == 0]
    cnt = split.user_counts()
    stats = t.groupby("uidx").size().rename("test_likes").reset_index()
    stats["n_hist"] = cnt[stats.uidx]
    users = pd.read_parquet(TABLES["users"]).set_index("user_id")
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
    split = make_split()
    log(f"serving split {split.X.shape}, nnz={split.X.nnz}")
    content = ContentIndex()
    models = {}
    for name in PARAMS:  # ST-ALS shares the item factors of the ALS fitted before it
        models[name] = build(name, content, **({"als": models["ALS"]} if name == "STALS" else {})).fit(split)
    log(f"fitted {list(models)}")
    personas = pick_personas(split)
    log(f"personas: {len(personas)}")

    models["ALS"].U = None  # recomputed by fold-in on demand
    models["Content"].index, models["Content"].V = None, None  # stored once in content.pkl
    models["STLightGCN"].compact()  # keeps only item_embeddings and the km plane: no training state, no torch
    models["STALS"].compact()  # its item factors are the ALS ones, re-attached by RecService
    models["STHFT"].compact()  # ST-HFT keeps V, b_i, Psi, topic words and the (x, y) km plane of the items
    for m in models.values():
        m.split = None
    with open(OUT / "split.pkl", "wb") as fh:
        pickle.dump({"users": split.users, "items": split.items, "X": split.X, "T": split.T,
                     "item_lat": split.item_lat, "item_lon": split.item_lon,
                     "fit_end": split.fit_end, "target_end": split.target_end,
                     "target": split.target[["user_id", "business_id", "stars", "date", "uidx", "iidx"]]}, fh)
    with open(OUT / "models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    with open(OUT / "content.pkl", "wb") as fh:
        pickle.dump(content, fh)
    personas.to_parquet(OUT / "personas.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps({"cutoff": CUTOFF, "params": PARAMS, "n_users": split.n_users,
                                               "n_items": split.n_items}, indent=2))
    log(f"artifacts written to {OUT}")


if __name__ == "__main__":
    main()
