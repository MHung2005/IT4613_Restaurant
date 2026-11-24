"""Fit the served models and write them to ``artifacts/serving``.

The served models are fitted on every interaction before ``CUTOFF`` with the hyper-parameters of
:mod:`recsys.models.registry` (the same as the offline evaluation), so the web app can show which recommendations a
Yelp user really visited afterwards (the test period).

Usage: ``python -m recsys.serving.build``
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from recsys import log
from recsys.config import ARTIFACTS, COLD_USER_MAX, CUTOFF, SEED, TABLES
from recsys.data.dataset import make_split
from recsys.models.registry import PARAMS, SERVED, build

OUT = ARTIFACTS / "serving"


def pick_personas(split, n_per_group: int = 6) -> pd.DataFrame:
    """Sample Yelp users to browse as: they have a history and liked restaurants in the test period."""
    t = split.heldout(liked_only=True)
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
    models = {name: build(name).fit(split) for name in SERVED}
    log(f"fitted {list(models)}")
    personas = pick_personas(split)
    log(f"personas: {len(personas)}")

    # compact() drops the split and training-only state: ST-HFT keeps V, b_i, Psi, topic words and the km plane,
    # ST-ALS the ALS item factors (the Gram matrix is recomputed), ST-LightGCN only item_embeddings (no torch)
    models = {name: m.compact() for name, m in models.items()}
    with open(OUT / "split.pkl", "wb") as fh:
        pickle.dump(split.to_artifact(), fh)
    with open(OUT / "models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    personas.to_parquet(OUT / "personas.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps({"cutoff": CUTOFF, "params": PARAMS, "n_users": split.n_users,
                                               "n_items": split.n_items}, indent=2))
    log(f"artifacts written to {OUT}")


if __name__ == "__main__":
    main()
