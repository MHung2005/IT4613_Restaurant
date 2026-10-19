"""Run every experiment of the report (E1-E8, E10) and write CSV/JSON results.

Stages (run in order; each saves its outputs to ``experiments/results``):

* ``tune``    hyper-parameter grids on main/val (E2, E3, E4, tips ablation)
* ``hybrid``  tune weighted/switching hybrids and train the LambdaMART ranker on main/val, then
              evaluate every tuned model + hybrid on main/test (E1, E5, E7, E8, Wilcoxon)
* ``session`` session-based next-item experiments on main/test (E6)
* ``covid``   distribution-shift protocol (E10)

Usage: ``python -m recsys.experiments.run --stages tune hybrid session covid``
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from recsys.config import COLD_USER_MAX, RESULTS, SEED
from recsys.data.dataset import load_reviews, make_split
from recsys.eval.metrics import hits_matrix, intra_list_diversity, ranking_metrics, rmse_mae, topk_from_scores
from recsys.eval.protocol import Evaluator
from recsys.models.baselines import BayesianRating, GeoPopular, Popularity
from recsys.models.content import ContentBased, ContentIndex
from recsys.models.hybrid import LTRHybrid, WeightedHybrid, tune_weights, zscore_rows
from recsys.models.implicit_mf import ALS, BPR
from recsys.models.knn import EASE, ItemKNN, UserKNN
from recsys.models.mf import FunkSVD, SVDpp
from recsys.models.session import SKNN, Markov, SessionPop, build_sessions, evaluate_sessions

RESULTS.mkdir(parents=True, exist_ok=True)
_CONTENT: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def content_index(cutoff) -> ContentIndex:
    key = str(cutoff)
    if key not in _CONTENT:
        _CONTENT[key] = ContentIndex(cutoff)
    return _CONTENT[key]


def make_evaluator(split, max_users=None) -> Evaluator:
    idx = content_index(split.fit_end)
    cats = idx.blocks["cats"][idx.pos.get_indexer(split.items)].toarray()
    return Evaluator(split, item_vecs=cats, max_users=max_users)


def build(family: str, params: dict, split=None):
    if family == "Pop":
        return Popularity()
    if family == "BayesRating":
        return BayesianRating(**params)
    if family == "GeoPop":
        return GeoPopular(**params)
    if family == "ItemKNN":
        return ItemKNN(**params)
    if family == "UserKNN":
        return UserKNN(**params)
    if family == "EASE":
        return EASE(**params)
    if family == "ALS":
        return ALS(**params)
    if family == "BPR":
        return BPR(**params)
    if family == "FunkSVD":
        return FunkSVD(**params)
    if family == "SVD++":
        return SVDpp(**params)
    if family == "Content":
        return ContentBased(content_index(split.fit_end), weights=params.get("weights"),
                            name=params.get("name", "Content"))
    raise ValueError(family)


def rating_eval(model, split) -> tuple[float, float]:
    t = split.target[(split.target.uidx >= 0) & (split.target.iidx >= 0)]
    return rmse_mae(model.predict(t.uidx.to_numpy(), t.iidx.to_numpy()), t.stars.to_numpy())


GRIDS = {
    "Pop": [{}],
    "BayesRating": [{"prior_weight": c} for c in (5, 20, 100)],
    "GeoPop": [{"scale_km": s} for s in (1.0, 2.0, 5.0, 10.0)],
    "ItemKNN": [{"k": k, "shrink": sh, "similarity": "cosine"} for k, sh in product((50, 200, 500), (0, 10, 50))]
    + [{"k": k, "shrink": 10, "similarity": "adjusted"} for k in (50, 200)],
    "UserKNN": [{"k": k, "shrink": 10} for k in (50, 100, 300)],
    "EASE": [{"lam": lam} for lam in (50, 200, 500, 1000, 2000)],
    "ALS": [{"factors": f, "alpha": a, "reg": 0.05} for f, a in product((64, 128, 256), (5, 10, 20, 40))],
    "BPR": [{"factors": f, "lr": lr, "iterations": 100} for f, lr in product((64, 128), (0.01, 0.05))],
    "FunkSVD": [{"factors": 1, "init_std": 0.0, "reg": 0.05}]  # bias-only baseline
    + [{"factors": 64, "reg": r} for r in (0.02, 0.05, 0.1)],
    "SVD++": [{"factors": 64, "reg": r, "epochs": 15} for r in (0.05, 0.1)],
    "Content": [
        {"name": "Content-cats", "weights": {"cats": 1}},
        {"name": "Content-attrs", "weights": {"attrs": 1}},
        {"name": "Content-text", "weights": {"text": 1}},
        {"name": "Content-emb", "weights": {"emb": 1}},
        {"name": "Content-cats+attrs", "weights": {"cats": 1, "attrs": 0.3}},
        {"name": "Content-text+emb", "weights": {"text": 1, "emb": 1}},
        {"name": "Content-all", "weights": {"cats": 1, "attrs": 0.3, "text": 1, "emb": 1}},
        {"name": "Content-all-textheavy", "weights": {"cats": 0.5, "attrs": 0.2, "text": 1.5, "emb": 1}},
    ],
}
RATING_FAMILIES = {"FunkSVD", "SVD++"}


def stage_tune() -> None:
    split = make_split("main", "val")
    ev = make_evaluator(split)
    log(f"tune on main/val: {ev.summary()}")
    rows = []
    for family, grid in GRIDS.items():
        for params in grid:
            t0 = time.time()
            m = build(family, params, split).fit(split)
            fit_s = time.time() - t0
            r, _ = ev.evaluate(m)
            r.update(family=family, params=json.dumps(params), fit_s=fit_s)
            if family in RATING_FAMILIES:
                r["rmse"], r["mae"] = rating_eval(m, split)
            rows.append(r)
            log(f"{family} {params} ndcg@10={r['ndcg@10']:.4f} rmse={r.get('rmse', float('nan')):.4f} "
                f"fit={fit_s:.0f}s")
            pd.DataFrame(rows).to_csv(RESULTS / "tune_val.csv", index=False)
    # tips ablation (D2): ALS with tips as weaker implicit signal
    split_t = make_split("main", "val", with_tips=True)
    best_als = pick_best(pd.DataFrame(rows), "ALS")
    for tw in (0.0, 0.5, 1.0):
        m = ALS(**best_als, tips_weight=tw).fit(split_t)
        r, _ = ev.evaluate(m, f"ALS tips_weight={tw}")
        r.update(family="ALS+tips", params=json.dumps({**best_als, "tips_weight": tw}))
        rows.append(r)
        log(f"ALS tips={tw} ndcg@10={r['ndcg@10']:.4f}")
    pd.DataFrame(rows).to_csv(RESULTS / "tune_val.csv", index=False)
    best = {f: pick_best(pd.DataFrame(rows), f) for f in GRIDS}
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2))


def pick_best(df: pd.DataFrame, family: str) -> dict:
    d = df[df.family == family]
    if family in RATING_FAMILIES:
        d = d[d.params.str.contains('"factors": 64')] if family == "FunkSVD" else d
        row = d.sort_values("rmse").iloc[0]
    else:
        row = d.sort_values("ndcg@10", ascending=False).iloc[0]
    return json.loads(row.params)


SINGLE_ORDER = ["Pop", "BayesRating", "GeoPop", "ItemKNN", "UserKNN", "EASE", "ALS", "BPR", "FunkSVD", "SVD++",
                "Content"]
HYBRID_SOURCES = ["ALS", "EASE", "ItemKNN", "UserKNN", "Content", "GeoPop", "Pop"]


def fit_tuned(split, best: dict, families: list[str]) -> dict:
    out = {}
    for f in families:
        t0 = time.time()
        out[f] = build(f, best[f], split).fit(split)
        out[f].name = f
        log(f"fitted {f} on {split.name} [{time.time() - t0:.0f}s]")
    return out


def score_cache(models: dict, ev: Evaluator, users_pos: np.ndarray) -> dict[str, np.ndarray]:
    u = ev.users[users_pos]
    ctx = {"lat": ev.lat[users_pos], "lon": ev.lon[users_pos]}
    cache = {}
    hist = ev.split.X[u]
    rows = np.repeat(np.arange(len(u)), np.diff(hist.indptr))
    for n, m in models.items():
        Z = zscore_rows(m.score(u, ctx))
        Z[rows, hist.indices] = -1e6
        cache[n] = Z
    return cache


def ndcg_fn(ev: Evaluator, users_pos: np.ndarray):
    rel = [ev.gt.indices[ev.gt.indptr[i]:ev.gt.indptr[i + 1]] for i in users_pos]
    n_rel = ev.n_relevant[users_pos]

    def f(scores):
        topk = topk_from_scores(scores, 10)
        return float(ranking_metrics(hits_matrix(topk, rel), n_rel, 10)["ndcg@10"].mean())
    return f


def mmr_rerank(scores: np.ndarray, vecs: np.ndarray, lam: float, k: int = 10, pool: int = 100) -> np.ndarray:
    """Maximal Marginal Relevance on the top-``pool`` items: lam * rel - (1 - lam) * max sim to chosen."""
    top = topk_from_scores(scores, pool)
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    for r in range(scores.shape[0]):
        cand = top[r]
        rel = scores[r, cand]
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
        V = vecs[cand]
        sim = V @ V.T
        chosen = [0]
        maxsim = sim[0].copy()
        for _ in range(1, k):
            val = lam * rel - (1 - lam) * maxsim
            val[chosen] = -np.inf
            j = int(np.argmax(val))
            chosen.append(j)
            maxsim = np.maximum(maxsim, sim[j])
        out[r] = cand[chosen]
    return out


def stage_hybrid() -> None:
    best = json.loads((RESULTS / "best_params.json").read_text())
    # ---- 1. tune hybrids on validation (sources fitted on train)
    val = make_split("main", "val")
    ev_val = make_evaluator(val)
    src_val = fit_tuned(val, best, HYBRID_SOURCES)
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(ev_val.users), min(4000, len(ev_val.users)), replace=False))
    cache = score_cache(src_val, ev_val, sample)
    init = {"ALS": 1.0, "EASE": 1.0, "ItemKNN": 0.5, "UserKNN": 0.0, "Content": 0.5, "GeoPop": 0.5, "Pop": 0.0}
    w_all, v_all = tune_weights(cache, ndcg_fn(ev_val, sample), init)
    log(f"weighted hybrid weights {w_all} val ndcg@10={v_all:.4f}")
    cold = sample[ev_val.group[sample] == "cold"]
    warm = sample[ev_val.group[sample] == "warm"]
    sub = {n: Z[np.isin(sample, cold)] for n, Z in cache.items()}
    w_cold, v_cold = tune_weights(sub, ndcg_fn(ev_val, cold), w_all)
    sub = {n: Z[np.isin(sample, warm)] for n, Z in cache.items()}
    w_warm, v_warm = tune_weights(sub, ndcg_fn(ev_val, warm), w_all)
    log(f"switching: cold {w_cold} ({v_cold:.4f}) warm {w_warm} ({v_warm:.4f})")
    del cache, sub
    ltr = LTRHybrid({n: src_val[n] for n in HYBRID_SOURCES if n != "Pop"}, prefit=True).fit(val)
    info = ltr.train_ranker(ev_val.users, ev_val.gt, ev_val.lat, ev_val.lon)
    log(f"LTR trained on val: {info}")
    imp = ltr.feature_importance()
    imp.to_csv(RESULTS / "ltr_feature_importance.csv", header=["gain"])
    # LTR ablation rankers (each without one source)
    ablation_rankers = {}
    for drop in [n for n in ltr.sources]:
        a = LTRHybrid({n: m for n, m in ltr.sources.items() if n != drop}, prefit=True).fit(val)
        a.train_ranker(ev_val.users, ev_val.gt, ev_val.lat, ev_val.lon)
        ablation_rankers[drop] = (a.ranker, a.feature_names)
        log(f"LTR ablation ranker without {drop} trained")
    hyb = {"weighted": w_all, "switching_cold": w_cold, "switching_warm": w_warm,
           "val_ndcg": {"weighted": v_all, "cold": v_cold, "warm": v_warm}, "ltr_train": info}
    (RESULTS / "hybrid_params.json").write_text(json.dumps(hyb, indent=2))
    with open(RESULTS / "ltr_ranker.pkl", "wb") as fh:
        pickle.dump({"ranker": ltr.ranker, "features": ltr.feature_names}, fh)
    del src_val, ev_val

    # ---- 2. evaluate everything on test (models refitted on train+val)
    test = make_split("main", "test")
    ev = make_evaluator(test)
    log(f"test evaluator: {ev.summary()}")
    models = fit_tuned(test, best, SINGLE_ORDER)
    rows, per_user = [], {}
    for f in SINGLE_ORDER:
        r, df = ev.evaluate(models[f], f)
        r["params"] = json.dumps(best[f])
        if f in RATING_FAMILIES:
            r["rmse"], r["mae"] = rating_eval(models[f], test)
        rows.append(r)
        per_user[f] = df
        log(f"test {f}: ndcg@10={r['ndcg@10']:.4f}")
    weighted = WeightedHybrid(models, w_all, name="Hybrid-Weighted", prefit=True).fit(test)
    switching = WeightedHybrid(models, w_warm, cold_weights=w_cold, name="Hybrid-Switching", prefit=True).fit(test)
    ltr_t = LTRHybrid({n: models[n] for n in HYBRID_SOURCES if n != "Pop"}, prefit=True).fit(test)
    ltr_t.ranker, ltr_t.feature_names = ltr.ranker, ltr.feature_names
    for m in (weighted, switching, ltr_t):
        r, df = ev.evaluate(m, m.name)
        rows.append(r)
        per_user[m.name] = df
        log(f"test {m.name}: ndcg@10={r['ndcg@10']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "test_main.csv", index=False)
    pu = pd.DataFrame({"uidx": ev.users, "group": ev.group, "n_hist": ev.n_hist})
    for name, df in per_user.items():
        pu[name] = df["ndcg@10"].to_numpy()
    pu.to_csv(RESULTS / "test_per_user_ndcg10.csv", index=False)

    # Wilcoxon signed-rank: best model vs every other
    best_name = res.sort_values("ndcg@10", ascending=False).iloc[0].model
    sig = []
    for name in per_user:
        if name == best_name:
            continue
        a, b = pu[best_name].to_numpy(), pu[name].to_numpy()
        diff = a - b
        p = wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
        sig.append({"best": best_name, "vs": name, "mean_diff": float(diff.mean()), "p_value": float(p)})
    pd.DataFrame(sig).to_csv(RESULTS / "test_significance.csv", index=False)

    # LTR ablation on test
    abl = [{"removed": "(none)", **{k: v for k, v in rows[-1].items() if k.startswith(("ndcg", "recall"))}}]
    for drop, (ranker, feats) in ablation_rankers.items():
        a = LTRHybrid({n: models[n] for n in ltr_t.sources if n != drop}, prefit=True).fit(test)
        a.ranker, a.feature_names = ranker, feats
        r, _ = ev.evaluate(a, f"LTR without {drop}")
        abl.append({"removed": drop, **{k: v for k, v in r.items() if k.startswith(("ndcg", "recall"))}})
        log(f"LTR without {drop}: ndcg@10={r['ndcg@10']:.4f}")
    pd.DataFrame(abl).to_csv(RESULTS / "test_ltr_ablation.csv", index=False)

    # MMR diversity trade-off on the best hybrid
    best_h = max((weighted, switching, ltr_t), key=lambda m: res.set_index("model").loc[m.name, "ndcg@10"])
    vecs = content_index(test.fit_end).blocks["emb"][content_index(test.fit_end).pos.get_indexer(test.items)]
    cats = ev.item_vecs
    rel = [ev.gt.indices[ev.gt.indptr[i]:ev.gt.indptr[i + 1]] for i in range(len(ev.users))]
    trade = []
    for lam in (1.0, 0.9, 0.75, 0.5, 0.25):
        tops = []
        for s in range(0, len(ev.users), 1024):
            u = ev.users[s:s + 1024]
            sc = np.array(best_h.score(u, {"lat": ev.lat[s:s + 1024], "lon": ev.lon[s:s + 1024]}), dtype=np.float32)
            hist = test.X[u]
            sc[np.repeat(np.arange(len(u)), np.diff(hist.indptr)), hist.indices] = -np.inf
            tops.append(topk_from_scores(sc, 10) if lam == 1.0 else mmr_rerank(sc, vecs, lam))
        top = np.vstack(tops)
        m = ranking_metrics(hits_matrix(top, rel), ev.n_relevant, 10)
        trade.append({"model": best_h.name, "lambda": lam, "ndcg@10": m["ndcg@10"].mean(),
                      "recall@10": m["recall@10"].mean(), "ild_cats@10": intra_list_diversity(top, cats).mean(),
                      "coverage@10": len(np.unique(top)) / test.n_items})
        log(f"MMR lambda={lam}: {trade[-1]}")
    pd.DataFrame(trade).to_csv(RESULTS / "test_mmr_tradeoff.csv", index=False)


def stage_session() -> None:
    test = make_split("main", "test")
    rv = load_reviews()
    idx = pd.Index(test.items)
    rows = []
    for gap in (0.25, 1.0, 7.0):
        def sess(df, gap=gap):
            return build_sessions(df.assign(iidx=idx.get_indexer(df.business_id)), gap_days=gap)
        tr = sess(rv[rv.date < test.fit_end])
        te = sess(rv[(rv.date >= test.target_start) & (rv.date < test.target_end)])
        itemknn = ItemKNN(**json.loads((RESULTS / "best_params.json").read_text())["ItemKNN"]).fit(test)

        class ItemKNNPrefix(SessionPop):
            name = "ItemKNN (prefix)"

            def score_sessions(self, prefixes):
                import scipy.sparse as sp
                rows_ = np.repeat(np.arange(len(prefixes)), [len(p) for p in prefixes])
                H = sp.csr_matrix((np.ones(len(rows_), np.float32), (rows_, np.concatenate(prefixes))),
                                  shape=(len(prefixes), test.n_items))
                return self.knn.score_history(H)

        prefix_model = ItemKNNPrefix()
        prefix_model.knn = itemknn
        for m in (SessionPop(), Markov(), SKNN(), SKNN(decay=True), prefix_model):
            m.fit(tr, test.n_items)
            r = evaluate_sessions(m, te)
            r.update(gap_days=gap, train_sessions=len(tr), test_sessions=len(te))
            rows.append(r)
            log(f"session gap={gap} {r}")
        # shuffled-order control: does the order inside sessions carry signal?
        rng = np.random.default_rng(SEED)
        te_shuf = [rng.permutation(s) for s in te]
        for m in (Markov(), SKNN(decay=True)):
            m.fit(tr, test.n_items)
            r = evaluate_sessions(m, te_shuf)
            r.update(model=f"{m.name} (shuffled test order)", gap_days=gap, train_sessions=len(tr),
                     test_sessions=len(te))
            rows.append(r)
            log(f"session gap={gap} {r}")
        pd.DataFrame(rows).to_csv(RESULTS / "test_sessions.csv", index=False)


def stage_covid() -> None:
    best = json.loads((RESULTS / "best_params.json").read_text())
    hyb = json.loads((RESULTS / "hybrid_params.json").read_text())
    split = make_split("covid", "test")
    ev = make_evaluator(split)
    log(f"covid evaluator: {ev.summary()}")
    fams = ["Pop", "GeoPop", "ItemKNN", "EASE", "ALS", "Content", "UserKNN"]
    models = fit_tuned(split, best, fams)
    rows = []
    for f in fams:
        r, _ = ev.evaluate(models[f], f)
        rows.append(r)
    sw = WeightedHybrid(models, hyb["switching_warm"], cold_weights=hyb["switching_cold"],
                        name="Hybrid-Switching", prefit=True).fit(split)
    r, _ = ev.evaluate(sw, sw.name)
    rows.append(r)
    pd.DataFrame(rows).to_csv(RESULTS / "test_covid.csv", index=False)
    log("covid done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["tune", "hybrid", "session", "covid"])
    args = ap.parse_args()
    for st in args.stages:
        log(f"=== stage {st}")
        {"tune": stage_tune, "hybrid": stage_hybrid, "session": stage_session, "covid": stage_covid}[st]()
    log(f"done; cold user threshold = {COLD_USER_MAX}")
