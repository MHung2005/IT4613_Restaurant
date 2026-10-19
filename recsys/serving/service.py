"""Online recommendation service used by the FastAPI backend.

Loads the artifacts written by :mod:`recsys.serving.build` and turns them into the rows the web app
shows. Everything personalised goes through ``score_history`` (fold-in), so a brand-new web user is
personalised from their first like without retraining.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import ARTIFACTS, CITY_CENTER, LIKE_THRESHOLD, LOCAL_TZ, PROCESSED, RESULTS
from recsys.data.dataset import Split
from recsys.data.parsing import is_open_at
from recsys.models.base import haversine_km
from recsys.models.hybrid import LTRHybrid, WeightedHybrid
from recsys.models.kb import Constraint, Context, KnowledgeBase

ART = ARTIFACTS / "serving"
LTR_SOURCES = ["ALS", "EASE", "ItemKNN", "UserKNN", "Content", "GeoPop"]


@dataclass
class Request:
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: datetime | None = None  # local time; default = now in Philadelphia

    def context(self) -> Context:
        t = self.when or datetime.now(ZoneInfo(LOCAL_TZ))
        return Context(self.lat, self.lon, t.weekday(), t.hour * 60 + t.minute)

    def meal(self) -> str:
        m = self.context().minute // 60
        return "breakfast" if 6 <= m < 11 else "lunch" if 11 <= m < 15 else "dinner" if 17 <= m < 22 \
            else "latenight" if (m >= 22 or m < 3) else "dessert"


class RecService:
    def __init__(self, art_dir=ART):
        with open(art_dir / "split.pkl", "rb") as fh:
            s = pickle.load(fh)
        self.split = Split(name="serving", fit_end=s["fit_end"], target_start=s["fit_end"],
                           target_end=s["fit_end"], fit=pd.DataFrame(), target=s["target"], users=s["users"],
                           items=s["items"], X=s["X"], item_lat=s["item_lat"], item_lon=s["item_lon"])
        with open(art_dir / "models.pkl", "rb") as fh:
            self.models = pickle.load(fh)
        for m in self.models.values():
            m.split = self.split
        with open(art_dir / "content.pkl", "rb") as fh:
            self.content = pickle.load(fh)
        self.models["Content"].attach(self.content)
        with open(art_dir / "session.pkl", "rb") as fh:
            self.sknn = pickle.load(fh)
        with open(art_dir / "ltr.pkl", "rb") as fh:
            ltr = pickle.load(fh)
        self.ltr = LTRHybrid({n: self.models[n] for n in LTR_SOURCES}, prefit=True).fit(self.split)
        self.ltr.ranker, self.ltr.feature_names = ltr["ranker"], ltr["features"]
        self.meta = json.loads((art_dir / "meta.json").read_text())
        # Served ranker = switching hybrid (best NDCG@10 on the test period, weights chosen on validation);
        # LambdaMART stays available for comparison on the Lab page.
        hyb = self.meta["hybrid"]
        self.hybrid = WeightedHybrid(self.models, hyb["switching_warm"], cold_weights=hyb["switching_cold"],
                                     name="Hybrid-Switching", prefit=True).fit(self.split)

        self.rest = pd.read_parquet(PROCESSED / "restaurants.parquet").reset_index(drop=True)
        self.rest["hours"] = [json.loads(h) if isinstance(h, str) else None for h in self.rest.hours_json]
        self.rpos = pd.Index(self.rest.business_id)  # row in restaurants / content index
        self.upos = pd.Index(self.split.items)  # column in the CF universe
        self.user_pos = pd.Index(self.split.users)
        self.item_rest_row = self.rpos.get_indexer(self.split.items)
        pop = pd.Series(self.split.item_popularity(), index=self.split.items)
        self.kb = KnowledgeBase(self.rest, popularity=pop)
        self.trending = pd.read_parquet(art_dir / "trending.parquet").n
        self.personas = pd.read_parquet(art_dir / "personas.parquet")
        snip = art_dir / "snippets.parquet"
        self.snippets = pd.read_parquet(snip) if snip.exists() else pd.DataFrame(columns=["business_id", "text"])
        self.users_meta = pd.read_parquet(PROCESSED / "users.parquet").set_index("user_id")
        emb = self.content.blocks.get("emb")
        self.emb = emb if emb is not None else self.content.blocks["cats"].toarray()

    # ------------------------------------------------------------------ helpers
    def yelp_uidx(self, yelp_user_id: str | None) -> int | None:
        if not yelp_user_id:
            return None
        i = self.user_pos.get_indexer([yelp_user_id])[0]
        return int(i) if i >= 0 else None

    def history(self, entries: list[tuple[str, float]], yelp_user_id: str | None = None) -> sp.csr_matrix:
        """1 x n_items star matrix: Yelp history (if linked) overridden by in-app ratings/likes."""
        row = np.zeros(self.split.n_items, dtype=np.float32)
        u = self.yelp_uidx(yelp_user_id)
        if u is not None:
            r = self.split.X[u]
            row[r.indices] = r.data
        for bid, stars in entries:
            j = self.upos.get_indexer([bid])[0]
            if j >= 0:
                row[j] = stars
        return sp.csr_matrix(row)

    def card(self, rrow: int, req: Request, score: float | None = None, reasons: list[str] | None = None) -> dict:
        r = self.rest.iloc[rrow]
        ctx = req.context()
        return {
            "business_id": r.business_id, "name": r["name"], "categories": list(r.categories)[:4],
            "stars": float(r.yelp_stars), "review_count": int(r.yelp_review_count),
            "price": None if pd.isna(r.price) else int(r.price), "address": r.address, "city": r.city,
            "latitude": float(r.latitude), "longitude": float(r.longitude),
            "distance_km": round(float(haversine_km(req.lat, req.lon, r.latitude, r.longitude)), 2),
            "open_now": is_open_at(r.hours, ctx.weekday, ctx.minute), "is_open_business": bool(r.is_open),
            "score": None if score is None else float(score), "reasons": reasons or [],
        }

    def _universe_mask(self, exclude: set[str]) -> np.ndarray:
        mask = self.rest.is_open.to_numpy()[self.item_rest_row].copy()
        if exclude:
            ex = self.upos.get_indexer(list(exclude))
            mask[ex[ex >= 0]] = False
        return mask

    def _mmr(self, cand: np.ndarray, rel: np.ndarray, k: int, lam: float = 0.8) -> np.ndarray:
        if len(cand) <= k:
            return cand
        V = self.emb[self.item_rest_row[cand]]
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
        sim = V @ V.T
        chosen = [0]
        maxsim = sim[0].copy()
        for _ in range(1, k):
            val = lam * rel - (1 - lam) * maxsim
            val[chosen] = -np.inf
            j = int(np.argmax(val))
            chosen.append(j)
            maxsim = np.maximum(maxsim, sim[j])
        return cand[chosen]

    # ------------------------------------------------------------------ explanations
    def reasons(self, j: int, H: sp.csr_matrix, req: Request, als_rank: dict | None = None) -> list[str]:
        out = []
        liked = H.indices[H.data >= LIKE_THRESHOLD]
        if len(liked):
            S = self.models["ItemKNN"].S
            w = np.asarray(S[liked, j].todense()).ravel()
            if w.max(initial=0) > 0:
                src = liked[int(np.argmax(w))]
                out.append(f"Vì bạn thích {self.rest.iloc[self.item_rest_row[src]]['name']}")
            else:
                sims = self.emb[self.item_rest_row[liked]] @ self.emb[self.item_rest_row[j]]
                if sims.max() > 0.55:
                    src = liked[int(np.argmax(sims))]
                    out.append(f"Phong cách giống {self.rest.iloc[self.item_rest_row[src]]['name']}")
        if als_rank and als_rank.get(j, 10**9) < 50:
            out.append("Người có khẩu vị giống bạn đánh giá cao")
        r = self.rest.iloc[self.item_rest_row[j]]
        d = haversine_km(req.lat, req.lon, r.latitude, r.longitude)
        if d < 3:
            out.append(f"Cách bạn {d:.1f} km")
        if r.yelp_stars >= 4.5 and r.yelp_review_count >= 50:
            out.append(f"{r.yelp_stars}★ với {r.yelp_review_count} đánh giá")
        return out[:3]

    # ------------------------------------------------------------------ personalised ranking
    def personal_scores(self, H: sp.csr_matrix, req: Request) -> tuple[np.ndarray, str]:
        ctx = {"lat": np.array([req.lat]), "lon": np.array([req.lon])}
        if H.nnz == 0:
            return self.models["GeoPop"].score_history(H, ctx)[0], "geo-popular (chưa có lịch sử)"
        return self.hybrid.score_history(H, ctx)[0], "hybrid chuyển mạch (CF + content + vị trí)"

    def for_you(self, H, req: Request, exclude: set[str], k: int = 12, open_now_only: bool = False,
                max_km: float = 15.0, personal: tuple[np.ndarray, str] | None = None) -> dict:
        scores, method = personal or self.personal_scores(H, req)
        mask = self._universe_mask(exclude)
        mask[H.indices] = False
        d = haversine_km(req.lat, req.lon, self.split.item_lat, self.split.item_lon)
        mask &= d <= max_km
        if open_now_only:
            ctx = req.context()
            hrs = self.rest.hours.to_numpy()[self.item_rest_row]
            mask &= np.array([is_open_at(h, ctx.weekday, ctx.minute) is not False for h in hrs])
        cand = np.where(mask)[0]
        top = cand[np.argsort(-scores[cand])[:100]]
        pick = self._mmr(top, scores[top], k)
        als = self.models["ALS"].score_history(H, None)[0] if H.nnz else None
        als_rank = {int(j): r for r, j in enumerate(np.argsort(-als)[:200])} if als is not None else None
        items = [self.card(self.item_rest_row[j], req, scores[j], self.reasons(j, H, req, als_rank)) for j in pick]
        return {"key": "for_you", "title": "Dành cho bạn", "method": method, "items": items}

    def nearby_open(self, H, req: Request, exclude: set[str], k: int = 12, radius_km: float = 2.0,
                    personal: tuple[np.ndarray, str] | None = None) -> dict:
        ctx = req.context()
        cons = [Constraint("radius_km", radius_km), Constraint("open_now", True)]
        S = self.kb.satisfied_matrix(cons, ctx)
        mask = self.kb.filter_mask(cons, ctx, S=S)
        if exclude:
            ex = self.rpos.get_indexer(list(exclude))
            mask[ex[ex >= 0]] = False
        util = self.kb.utility(cons, ctx, S=S)
        if H.nnz:
            ps, _ = personal or self.personal_scores(H, req)
            p = np.zeros(len(self.rest))
            p[self.item_rest_row] = (ps - ps.mean()) / (ps.std() + 1e-9)
            util = util + 0.15 * np.clip(p, -3, 3)
        idx = np.where(mask)[0]
        order = idx[np.argsort(-util[idx])][:k]
        items = [self.card(i, req, util[i], ["Đang mở cửa", f"Trong bán kính {radius_km:g} km"]) for i in order]
        return {"key": "nearby_open", "title": f"Gần bạn và đang mở cửa ({radius_km:g} km)",
                "method": "knowledge-based + utility", "items": items}

    def because_you_liked(self, H, req: Request, anchor: str | None, exclude: set[str], k: int = 12) -> dict | None:
        if anchor is None:
            liked = H.indices[H.data >= LIKE_THRESHOLD]
            if not len(liked):
                return None
            anchor = self.split.items[liked[-1]]
        res = self.similar(anchor, req, k=k + len(exclude), exclude=exclude | {anchor})
        name = self.rest.iloc[self.rpos.get_loc(anchor)]["name"]
        items = [it for it in res["items"] if it["business_id"] not in set(self.split.items[H.indices])][:k]
        for it in items:
            it["reasons"] = [f"Vì bạn thích {name}"] + it["reasons"][:1]
        return {"key": "because", "title": f"Vì bạn thích {name}", "method": "item-kNN + content", "items": items}

    def trending_near(self, req: Request, exclude: set[str], k: int = 12) -> dict:
        n = self.trending.reindex(self.rest.business_id).fillna(0).to_numpy()
        d = haversine_km(req.lat, req.lon, self.rest.latitude.to_numpy(), self.rest.longitude.to_numpy())
        score = np.log1p(n) - d / 3.0
        mask = self.rest.is_open.to_numpy() & (n > 0)
        if exclude:
            ex = self.rpos.get_indexer(list(exclude))
            mask[ex[ex >= 0]] = False
        idx = np.where(mask)[0]
        order = idx[np.argsort(-score[idx])][:k]
        items = [self.card(i, req, score[i], [f"{int(n[i])} đánh giá trong 6 tháng gần nhất"]) for i in order]
        return {"key": "trending", "title": "Đang được quan tâm gần bạn",
                "method": "popularity (6 tháng) + khoảng cách", "items": items}

    def session_row(self, session_items: list[str], req: Request, exclude: set[str], k: int = 12) -> dict | None:
        idx = self.upos.get_indexer(session_items)
        idx = idx[idx >= 0]
        if not len(idx):
            return None
        _, first = np.unique(idx, return_index=True)
        prefix = idx[np.sort(first)]
        s = self.sknn.score_session(prefix)
        d = haversine_km(req.lat, req.lon, self.split.item_lat, self.split.item_lon)
        s = s - 0.02 * d
        mask = self._universe_mask(exclude)
        mask[prefix] = False
        cand = np.where(mask)[0]
        top = cand[np.argsort(-s[cand])[:k]]
        last = self.rest.iloc[self.item_rest_row[prefix[-1]]]["name"]
        items = [self.card(self.item_rest_row[j], req, s[j], [f"Hay được xem cùng {last}"]) for j in top]
        return {"key": "session", "title": "Tiếp tục khám phá (theo phiên hiện tại)", "method": "V-SKNN",
                "items": items}

    def home(self, H, req: Request, exclude: set[str], session_items: list[str], anchor: str | None,
             open_now_only: bool = False) -> list[dict]:
        personal = self.personal_scores(H, req)  # computed once per request, shared by the rows
        rows = [self.for_you(H, req, exclude, open_now_only=open_now_only, personal=personal)]
        sess = self.session_row(session_items, req, exclude)
        if sess:
            rows.append(sess)
        rows.append(self.nearby_open(H, req, exclude, personal=personal))
        byl = self.because_you_liked(H, req, anchor, exclude)
        if byl:
            rows.append(byl)
        rows.append(self.trending_near(req, exclude))
        return rows

    # ------------------------------------------------------------------ item pages
    def content_similarity(self, business_id: str) -> np.ndarray:
        r = self.rpos.get_loc(business_id)
        total = np.zeros(len(self.rest), dtype=np.float32)
        for b, w in (("emb", 0.5), ("cats", 0.3), ("text", 0.2)):
            V = self.content.blocks.get(b)
            if V is None:
                continue
            v = V[r]
            s = V @ (v.T if sp.issparse(V) else v)
            total += w * (np.asarray(s.todense()).ravel() if sp.issparse(s) else np.asarray(s).ravel())
        return total

    def similar(self, business_id: str, req: Request, k: int = 12, exclude: set[str] | None = None) -> dict:
        sim = self.content_similarity(business_id)
        mask = self.rest.is_open.to_numpy().copy()
        for b in (exclude or set()) | {business_id}:
            i = self.rpos.get_indexer([b])[0]
            if i >= 0:
                mask[i] = False
        idx = np.where(mask)[0]
        order = idx[np.argsort(-sim[idx])][:k]
        return {"key": "similar", "title": "Nhà hàng tương tự",
                "method": "content-based (embedding + loại món + review)",
                "items": [self.card(i, req, sim[i], [f"Độ tương đồng {sim[i]:.2f}"]) for i in order]}

    def also_liked(self, business_id: str, req: Request, k: int = 12) -> dict | None:
        j = self.upos.get_indexer([business_id])[0]
        if j < 0:
            return None
        nb = self.models["ItemKNN"].neighbours(int(j), n=k * 2)
        items = []
        for jj, w in nb:
            rr = self.item_rest_row[jj]
            if self.rest.is_open.iloc[rr]:
                items.append(self.card(rr, req, w, [f"Cùng được yêu thích (sim {w:.2f})"]))
            if len(items) >= k:
                break
        return {"key": "also_liked", "title": "Người thích quán này cũng thích", "method": "item-kNN", "items": items}

    def detail(self, business_id: str, req: Request) -> dict:
        r = self.rpos.get_loc(business_id)
        row = self.rest.iloc[r]
        attrs = {c: (None if pd.isna(row[c]) else row[c]) for c in self.rest.columns
                 if c not in ("business_id", "name", "address", "city", "state", "postal_code", "latitude",
                              "longitude", "yelp_stars", "yelp_review_count", "is_open", "categories",
                              "hours_json", "hours")}
        snippets = self.snippets[self.snippets.business_id == business_id].to_dict(orient="records")
        return {**self.card(r, req), "all_categories": list(row.categories), "hours": row.hours,
                "attributes": {k: (v.item() if hasattr(v, "item") else v) for k, v in attrs.items()},
                "postal_code": row.postal_code, "state": row.state, "snippets": snippets,
                "in_cf_universe": bool(self.upos.get_indexer([business_id])[0] >= 0)}

    # ------------------------------------------------------------------ knowledge-based search
    def search(self, constraints: list[Constraint], req: Request, H: sp.csr_matrix | None = None,
               query: str | None = None, weights: dict | None = None, k: int = 30) -> dict:
        ctx = req.context()
        S = self.kb.satisfied_matrix(constraints, ctx)
        mask = self.kb.filter_mask(constraints, ctx, S=S)
        score = self.kb.utility(constraints, ctx, weights, S=S)
        if query:
            q = self.content.embed_query(query)
            sem = self.emb @ q
            tv = self.content.text_vectorizer.transform([query])
            txt = np.asarray((self.content.blocks["text"] @ tv.T).todense()).ravel()
            name_hit = self.rest.name.str.contains(query, case=False, regex=False).to_numpy()
            score = score + 1.2 * sem + 0.8 * txt + 1.0 * name_hit
        if H is not None and H.nnz:
            ps, _ = self.personal_scores(H, req)
            p = np.zeros(len(self.rest))
            p[self.item_rest_row] = np.clip((ps - ps.mean()) / (ps.std() + 1e-9), -3, 3)
            score = score + 0.1 * p
        idx = np.where(mask)[0]
        order = idx[np.argsort(-score[idx])][:k]
        items = []
        for i in order:
            ex = self.kb._explain(i, constraints, S, score, ctx)
            reasons = [f"✓ {m}" for m in ex["matched"]][:3] + [f"? chưa rõ: {u}" for u in ex["unknown"]][:1]
            items.append(self.card(i, req, score[i], reasons))
        out = {"total": int(mask.sum()), "items": items, "relaxations": []}
        if out["total"] < 5 and constraints:
            out["relaxations"] = [{"remove": r.remove, "change": r.change, "n_results": r.n_results,
                                   "text": r.describe(constraints)}
                                  for r in self.kb.relaxations(constraints, ctx, 5)]
        return out

    def critique(self, reference: str, direction: str, constraints: list[Constraint], req: Request) -> dict:
        res = self.kb.critique(reference, direction, constraints, req.context(),
                               similarity=self.content_similarity(reference))
        items = [self.card(self.rpos.get_loc(it["business_id"]), req, it["utility"],
                           [f"{res['critique'].capitalize()} so với quán đang xem"]) for it in res["items"]]
        return {"total": res["total"], "critique": res["critique"], "items": items}

    # ------------------------------------------------------------------ onboarding & lab
    def seed_restaurants(self, categories: list[str], price_max: int | None, req: Request, k: int = 18) -> list[dict]:
        """Diverse popular restaurants to rate during onboarding (cold start)."""
        pop = self.kb.logpop
        d = haversine_km(req.lat, req.lon, self.rest.latitude.to_numpy(), self.rest.longitude.to_numpy())
        score = pop - d / 8.0
        mask = self.rest.is_open.to_numpy() & (self.rpos.isin(self.split.items))
        if categories:
            want = set(categories)
            mask &= np.array([bool(set(c) & want) for c in self.rest.categories])
        if price_max:
            mask &= ~(self.rest.price.to_numpy(dtype=float) > price_max)
        idx = np.where(mask)[0]
        top = idx[np.argsort(-score[idx])][:150]
        V = self.emb[top]
        chosen = [0]
        maxsim = V @ V[0]
        rel = (score[top] - score[top].min()) / (np.ptp(score[top]) + 1e-9)
        while len(chosen) < min(k, len(top)):
            val = 0.5 * rel - 0.5 * maxsim
            val[chosen] = -np.inf
            j = int(np.argmax(val))
            chosen.append(j)
            maxsim = np.maximum(maxsim, V @ V[j])
        return [self.card(top[j], req) for j in chosen]

    def popular_categories(self, n: int = 40) -> list[str]:
        c = pd.Series([x for cs in self.rest.categories[self.rest.is_open] for x in cs]).value_counts()
        return c.head(n).index.tolist()

    LAB_MODELS = ["Pop", "GeoPop", "ItemKNN", "UserKNN", "EASE", "ALS", "Content", "Hybrid-LTR", "Hybrid-Switching"]

    def lab_compare(self, yelp_user_id: str, k: int = 10) -> dict:
        u = self.yelp_uidx(yelp_user_id)
        if u is None:
            raise KeyError(yelp_user_id)
        X = self.split.X
        hist = X[u]
        lat, lon = (hist.indices.size and
                    (self.split.item_lat[hist.indices].mean(), self.split.item_lon[hist.indices].mean())) or CITY_CENTER
        req = Request(lat=float(lat), lon=float(lon))
        ctx = {"lat": np.array([lat]), "lon": np.array([lon])}
        tgt = self.split.target[self.split.target.uidx == u]
        tgt = tgt[tgt.iidx >= 0]
        liked = set(tgt[tgt.stars >= LIKE_THRESHOLD].iidx) - set(hist.indices)
        visited = set(tgt.iidx) - set(hist.indices)
        out = {}
        for name in self.LAB_MODELS:
            m = {"Hybrid-LTR": self.ltr, "Hybrid-Switching": self.hybrid}.get(name) or self.models.get(name)
            if m is None:
                continue
            s = np.array(m.score(np.array([u]), ctx)[0], dtype=np.float32)
            s[hist.indices] = -np.inf
            top = np.argsort(-s)[:k]
            items = []
            for j in top:
                c = self.card(self.item_rest_row[j], req, s[j])
                c["hit"] = "liked" if j in liked else "visited" if j in visited else None
                items.append(c)
            n_hit = sum(1 for j in top if j in liked)
            out[name] = {"items": items, "hits": n_hit, "precision": n_hit / k,
                         "recall": n_hit / max(len(liked), 1)}
        h = sorted(zip(hist.indices, hist.data, strict=True), key=lambda x: -x[1])[:30]
        name = self.users_meta.name.get(yelp_user_id, "Yelp user")
        return {
            "user": {"yelp_user_id": yelp_user_id, "name": name, "n_history": int(hist.nnz),
                     "center": [float(lat), float(lon)]},
            "history": [self.card(self.item_rest_row[j], req) | {"user_stars": float(st)} for j, st in h],
            "future": [self.card(self.item_rest_row[j], req) | {"user_stars": float(st)}
                       for j, st in zip(tgt.iidx, tgt.stars, strict=True)],
            "models": out, "cutoff": self.meta["cutoff"],
        }

    def results(self) -> dict:
        out = {}
        for name in ("test_main", "test_significance", "test_ltr_ablation", "test_mmr_tradeoff", "test_sessions",
                     "test_covid", "tune_val"):
            for folder in (ART / "results", RESULTS):
                p = folder / f"{name}.csv"
                if p.exists():
                    out[name] = json.loads(pd.read_csv(p).to_json(orient="records"))
                    break
        return out
