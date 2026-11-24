"""Online recommendation service used by the FastAPI backend.

Loads the artifacts written by :mod:`recsys.serving.build` and serves the four methods of the project, an
evolution in which every step replaces the ranking of the previous one:

1. knowledge-based: constraint filter, minimal relaxations, MAUT ranking, critiquing (:meth:`RecService.search`)
2. ``item_knn``  Hybrid Item-kNN: the knowledge-based filter, ranked by item-based collaborative filtering
                 (:mod:`recsys.models.knn`) instead of the hand-weighted MAUT utility
3. ``hft``       Hybrid HFT: the same filter, ranked by plain HFT (ratings + review-text topics,
                 :class:`recsys.models.st_hft.HFT`)
4. ``st_hft``    Hybrid ST-HFT: the same filter, ranked by HFT + time-decay + personalised 2D KDE
                 (:class:`recsys.models.st_hft.SpatioTemporalHFT`)

Methods 2-4 score a history row (``score_parts`` -> ``fuse``): the Yelp history of a sample user, overridden by the
ratings a visitor gives in the web app, so a guest is personalised without retraining. Knowledge-based constraints
filter the candidates (required) or slightly boost them (optional), the model ranks what is left. The filter is
applied online only; training and the offline evaluation do not use it.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import ARTIFACTS, CITY_CENTER, LIKE_THRESHOLD, LOCAL_TZ, ST_SHARED, TABLES
from recsys.data.dataset import Split
from recsys.data.parsing import is_open_at
from recsys.models.kb import Constraint, Context, KnowledgeBase, category_vectors
from recsys.models.spatiotemporal import day_of, haversine_km, liked

ART = ARTIFACTS / "serving"

ALGORITHMS = {
    "item_knn": {
        "model": "ItemKNN", "title": "Hybrid Item-kNN",
        "method": "Lọc ràng buộc tri thức + xếp hạng bằng lọc cộng tác Item-kNN",
        "description": "Bước xếp hạng MAUT của gợi ý dựa trên tri thức dùng trọng số đặt tay. Ở đây các quán thoả "
                       "ràng buộc được xếp theo lọc cộng tác Item-kNN: quán càng được cùng người chấm sao cao giống "
                       "các quán bạn đã đánh giá (cosine giữa hai cột của ma trận số sao người dùng – quán) thì càng "
                       "được ưu tiên, và quán bạn chấm 5★ có trọng số gấp 5 lần quán bạn chấm 1★, nên thứ hạng theo "
                       "gu ăn uống thật của bạn.",
    },
    "hft": {
        "model": "HFT", "title": "Hybrid HFT",
        "method": "Lọc ràng buộc tri thức + xếp hạng bằng HFT (nhân tố ẩn gắn với chủ đề review)",
        "description": "Item-kNN chỉ nhìn ma trận số sao thưa, bỏ qua nội dung review. HFT học vector của mỗi quán "
                       "đồng thời từ số sao và từ văn bản review/tip, nên mỗi quán có từ khoá chủ đề để giải thích "
                       "gợi ý. Đây là HFT thuần: chưa có suy giảm theo thời gian và chưa dùng vị trí.",
    },
    "st_hft": {
        "model": "STHFT", "title": "Hybrid ST-HFT",
        "method": "Lọc ràng buộc tri thức + xếp hạng bằng HFT + trọng số suy giảm theo thời gian + KDE 2D theo vị trí",
        "description": "HFT thuần là mô hình tĩnh. ST-HFT tin cậy đánh giá gần đây hơn (nửa đời "
                       f"{ST_SHARED['half_life_days']:.0f} ngày) và trộn điểm dự đoán với mật độ không gian quanh các "
                       "khu bạn hay ăn (KDE 2D, có thể nhiều trung tâm), nên khi bộ lọc rộng, quán hợp gu và gần nơi "
                       "bạn hay đến được ưu tiên.",
    },
}

# First explanation line of a history-based recommendation: ``None`` = the topic keywords of the item (HFT, ST-HFT);
# a template = the liked restaurant most similar to the item in the Item-kNN similarity matrix.
CUES = {"item_knn": "Giống {name} mà bạn đã đánh giá (độ tương đồng {sim:.2f})", "hft": None, "st_hft": None}

# (max distance to the nearest liked restaurant as a multiple of the KDE bandwidth h, level, label). The level is
# derived from the same km figure printed on the card, so the two can never contradict each other (a percentile of
# the density does not work: recommended places are already KDE-selected, so most sit in the top density decile).
# The frontend colours the badge by ``level``.
AREA_FIT_LEVELS = ((1.0, "high", "Rất gần quán bạn từng thích"), (2.0, "mid", "Gần khu vực quen thuộc"),
                   (float("inf"), "low", "Xa khu vực quen thuộc"))

# Hybrid recommendation (knowledge-based filter + history-based ranking), see :meth:`RecService.recommend`.
# SOFT_WEIGHT: added to the fused score (z-score units) of a restaurant that satisfies every optional constraint
# (pro rata, unknown = half credit): it reorders close candidates without overriding the model.
SOFT_WEIGHT = 0.5
MIN_RESULTS = 5  # fewer candidates than this after the hard filter -> suggest minimal relaxations


@dataclass
class Request:
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: datetime | None = None  # local time; default = now in Philadelphia

    def context(self) -> Context:
        t = self.when or datetime.now(ZoneInfo(LOCAL_TZ))
        return Context(self.lat, self.lon, t.weekday(), t.hour * 60 + t.minute)


def _iso_to_days(created_at: str | None) -> float:
    """Days since 1970-01-01 of an ISO timestamp (naive = UTC); NaN when missing or malformed."""
    try:
        t = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return float("nan")
    t = t.replace(tzinfo=UTC) if t.tzinfo is None else t
    return t.timestamp() / 86400.0


class RecService:
    """Recommendations, restaurant pages and knowledge-based search over the served models.

    Two index spaces: CF columns (``split.items``, ``upos``) and restaurants-table rows (``rpos``, used by the KB
    and ``cat_vecs``), mapped by ``item_rest_row``."""

    def __init__(self, split: Split, models: dict, rest: pd.DataFrame, users_meta: pd.DataFrame | None = None,
                 personas: pd.DataFrame | None = None, meta: dict | None = None):
        self.split, self.models = split, models
        for m in self.models.values():
            m.split = self.split
        self.rest = rest.reset_index(drop=True)
        self.users_meta, self.personas, self.meta = users_meta, personas, meta
        self.rpos = pd.Index(self.rest.business_id)  # row in the restaurants table / KB / category vectors
        self.upos = pd.Index(self.split.items)  # column in the CF universe
        self.user_pos = pd.Index(self.split.users)
        self.item_rest_row = self.rpos.get_indexer(self.split.items)

    @classmethod
    def load(cls, art_dir: Path = ART) -> RecService:
        """Service over the artifacts of :mod:`recsys.serving.build` and the restaurants / users tables."""
        with open(art_dir / "split.pkl", "rb") as fh:
            split = Split.from_artifact(pickle.load(fh))
        with open(art_dir / "models.pkl", "rb") as fh:
            models = pickle.load(fh)
        rest = pd.read_parquet(TABLES["restaurants"])
        rest["hours"] = [json.loads(h) if isinstance(h, str) else None for h in rest.hours_json]
        return cls(split, models, rest,
                   users_meta=pd.read_parquet(TABLES["users"], columns=["user_id", "name"]).set_index("user_id"),
                   personas=pd.read_parquet(art_dir / "personas.parquet"),
                   meta=json.loads((art_dir / "meta.json").read_text()))

    @cached_property
    def kb(self) -> KnowledgeBase:
        return KnowledgeBase(self.rest, popularity=pd.Series(self.split.item_popularity(), index=self.split.items))

    @cached_property
    def cat_vecs(self):
        """Restaurants-table rows, cosine of category sets."""
        return category_vectors(self.rest.categories)

    # ------------------------------------------------------------------ helpers
    def has_restaurant(self, business_id: str) -> bool:
        return business_id in self.rpos

    def yelp_uidx(self, yelp_user_id: str | None) -> int | None:
        if not yelp_user_id:
            return None
        i = self.user_pos.get_indexer([yelp_user_id])[0]
        return int(i) if i >= 0 else None

    def history_timed(self, ratings: list[tuple[str, float, str | None]], yelp_user_id: str | None = None
                      ) -> tuple[sp.csr_matrix, sp.csr_matrix, float | None]:
        """History row scored by the recommenders: ``(H, T, t_ref)``, a 1 x n_items star matrix (Yelp history, if
        any, overridden by the ratings given in the web app), the review day of every entry and the reference day
        ``t_ref`` of the time-decay.

        Days are counted since 1970. Web ratings carry ``created_at`` (ISO), the Yelp history uses the review dates
        of the split; the two matrices have the same pattern. For an account with a Yelp history the day of every
        web rating is capped at the split's ``fit_end`` and ``t_ref = fit_end``: otherwise one rating given today
        would make the whole Yelp history (before the cutoff) look years old. Without Yelp history the real times
        are kept and ``t_ref`` is None (the newest rating)."""
        stars = np.zeros(self.split.n_items, dtype=np.float32)
        days = np.full(self.split.n_items, np.nan, dtype=np.float32)
        u = self.yelp_uidx(yelp_user_id)
        if u is not None:
            r = self.split.X[u]
            stars[r.indices] = r.data
            if self.split.T is not None:
                days[r.indices] = self.split.T[u].data
        t_ref = day_of(self.split.fit_end) if u is not None else None
        for bid, st, created_at in ratings:
            j = self.upos.get_indexer([bid])[0]
            if j >= 0:
                day = _iso_to_days(created_at)
                stars[j], days[j] = st, (min(day, t_ref) if t_ref is not None else day)
        nz = np.flatnonzero(stars)
        shape = (1, self.split.n_items)
        rows = np.zeros(len(nz), dtype=int)
        return (sp.csr_matrix((stars[nz], (rows, nz)), shape=shape),
                sp.csr_matrix((days[nz], (rows, nz)), shape=shape), t_ref)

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

    def _name(self, j: int) -> str:
        """Name of the restaurant in CF column ``j``."""
        return self.rest.iloc[self.item_rest_row[j]]["name"]

    def category_similarity(self, rrow: int) -> np.ndarray:
        """Cosine similarity of the category sets of restaurants-table row ``rrow`` and every restaurant."""
        return np.asarray((self.cat_vecs @ self.cat_vecs[rrow].T).todense()).ravel()

    # ------------------------------------------------------------------ history-based algorithms
    def recommend(self, algo: str, H: sp.csr_matrix, req: Request, k: int = 20, max_km: float | None = None,
                  yelp_user_id: str | None = None, T: sp.csr_matrix | None = None,
                  t_ref: float | None = None, constraints: list[Constraint] | None = None) -> dict:
        """Hybrid recommendation: knowledge-based filtering, history-based ranking.

        The model scores the whole CF universe (``score_parts`` -> ``fuse``, z-scores over every item, so the
        balance of preference and KDE does not depend on the filter). The required ``constraints`` (and ``max_km``,
        a required ``radius_km``) then filter the candidates with the three-valued KB evaluation (an unknown
        attribute fails), optional ones add up to :data:`SOFT_WEIGHT` to the score, and when fewer than
        :data:`MIN_RESULTS` candidates are left the minimal relaxations are computed over the same candidates."""
        info = ALGORITHMS[algo]
        constraints = list(constraints or [])
        if max_km:
            constraints = [c for c in constraints if c.key != "radius_km"] + [Constraint("radius_km", max_km)]
        out = {"algorithm": algo, **info, "n_history": int(H.nnz), "items": [], "n_candidates": 0,
               "constraints": [{"key": c.key, "label": c.label(), "required": c.required} for c in constraints],
               "relaxations": []}
        if H.nnz == 0:
            return out
        model = self.models[info["model"]]
        parts = model.score_parts(H, T, t_ref)
        scores = model.fuse(parts, H)[0]

        ctx = req.context()
        S = self.kb.satisfied_matrix(constraints, ctx)  # restaurants-table rows x constraints
        within = np.zeros(len(self.rest), dtype=bool)  # candidates: the CF universe minus the history
        within[self.item_rest_row] = True
        within[self.item_rest_row[H.indices]] = False
        mask = self.kb.filter_mask(constraints, ctx, S=S, within=within)[self.item_rest_row]  # -> CF columns
        soft = self.kb.soft_share(constraints, S)
        if soft is not None:
            scores = scores + SOFT_WEIGHT * soft[self.item_rest_row]
        cand = np.where(mask)[0]
        out["n_candidates"] = len(cand)
        if len(cand) < MIN_RESULTS and any(c.required for c in constraints):
            out["relaxations"] = self.kb.relaxation_options(constraints, ctx, MIN_RESULTS, within=within)

        top = cand[np.argsort(-scores[cand], kind="stable")[:k]]  # ties: lower index first (deterministic)
        soft_idx = [i for i, c in enumerate(constraints) if not c.required]
        future_liked, visited = self._future(yelp_user_id, H)
        for j in top:
            c = self._history_card(algo, int(j), req, scores[j], parts.pref[0, j], parts.density[0], H)
            met = [constraints[i].label() for i in soft_idx if S[self.item_rest_row[j], i] == 1.0]
            if met:
                c["reasons"].append(f"Hợp ưu tiên {len(met)}/{len(soft_idx)}: " + ", ".join(met))
            c["hit"] = "liked" if j in future_liked else "visited" if j in visited else None
            out["items"].append(c)
        out["hits"] = sum(1 for c in out["items"] if c["hit"] == "liked")
        out["n_future_likes"] = len(future_liked)
        return out

    def _history_card(self, algo: str, j: int, req: Request, score: float, pref: float, dens: np.ndarray,
                      H: sp.csr_matrix) -> dict:
        """Card of a history-based recommendation: the algorithm's cue (:data:`CUES`), and for the model with a
        spatial part (ST-HFT) the area fit."""
        m = self.models[ALGORITHMS[algo]["model"]]
        extra = {}
        if CUES[algo] is None:  # HFT / ST-HFT: topic keywords; ``pref`` is the predicted number of stars
            topic = m.get_item_topics(j)
            reasons = ["Chủ đề: " + ", ".join(topic["words"]), f"Dự đoán {np.clip(pref, 1, 5):.1f}★"]
            extra["topics"] = topic["words"]
        else:  # Item-kNN: the liked restaurant with the largest similarity to the item
            ref = self._liked(H)
            sims = np.asarray(m.S[ref, j].todense()).ravel()
            o = int(np.argmax(sims))
            reasons = [CUES[algo].format(name=self._name(ref[o]), sim=sims[o]) if sims[o] > 0
                       else "Không có quán tương tự trong lịch sử của bạn"]
        if getattr(m, "use_geo", False) and m.beta_geo > 0:
            area = self._area_fit(m.xy, j, dens, H, m.h)
            where = f"{area['label']} · cách quán bạn đã thích gần nhất {area['km_to_usual']:.1f} km"
            reasons[-1] = f"{where} · {reasons[-1]}"
            extra["area_fit"] = area
        return self.card(self.item_rest_row[j], req, score, reasons) | extra

    @staticmethod
    def _liked(H: sp.csr_matrix) -> np.ndarray:
        """CF columns of the restaurants the user liked (all rated ones when there is none)."""
        return H.indices[liked(H.data)]

    @staticmethod
    def _area_fit(xy: np.ndarray, j: int, dens: np.ndarray, H: sp.csr_matrix, h: float) -> dict:
        """Area fit of item ``j``: the distance to the nearest restaurant the user liked, and the level/label from that
        distance in units of the KDE bandwidth ``h`` (km). ``value`` is the KDE density and ``percentile`` its rank
        among all restaurants of the user's CF universe (``dens``); both only feed the tooltip."""
        ref = RecService._liked(H)
        km = float(np.sqrt(((xy[ref] - xy[j]) ** 2).sum(1)).min())
        percentile = float((dens < dens[j]).mean())  # strict: ties (e.g. underflowed zeros) do not inflate it
        _, level, label = next(lv for lv in AREA_FIT_LEVELS if km <= lv[0] * h)
        return {"value": round(float(dens[j]), 3), "percentile": round(percentile, 3), "level": level,
                "label": label, "km_to_usual": round(km, 2)}

    def _future(self, yelp_user_id: str | None, H: sp.csr_matrix) -> tuple[set[int], set[int]]:
        """Restaurants a Yelp user reviewed after the cutoff (liked = >= 4 stars), excluding their history."""
        u = self.yelp_uidx(yelp_user_id)
        if u is None:
            return set(), set()
        t = self.split.target[(self.split.target.uidx == u) & (self.split.target.iidx >= 0)]
        seen = set(H.indices)
        return set(t[t.stars >= LIKE_THRESHOLD].iidx) - seen, set(t.iidx) - seen

    def user_history(self, H: sp.csr_matrix, req: Request, n: int = 50) -> list[dict]:
        h = sorted(zip(H.indices, H.data, strict=True), key=lambda x: -x[1])[:n]
        return [self.card(self.item_rest_row[j], req) | {"user_stars": float(st)} for j, st in h]

    # ------------------------------------------------------------------ restaurant pages
    def similar(self, business_id: str, req: Request, k: int = 8) -> list[dict]:
        r = self.rpos.get_loc(business_id)
        sim = self.category_similarity(r)
        mask = self.rest.is_open.to_numpy().copy()
        mask[r] = False
        idx = np.where(mask)[0]
        order = idx[np.argsort(-sim[idx], kind="stable")][:k]
        ref = set(self.rest.categories.iloc[r])
        out = []
        for i in order:
            shared = sorted(ref & set(self.rest.categories.iloc[i]))[:3]
            out.append(self.card(i, req, sim[i], ["Cùng loại: " + ", ".join(shared)] if shared else []))
        return out

    def also_liked(self, business_id: str, req: Request, k: int = 8) -> list[dict]:
        j = self.upos.get_indexer([business_id])[0]
        if j < 0:
            return []
        items = []
        for jj, w in self.models["ItemKNN"].neighbours(int(j), n=k * 2):  # reviewed by the same people
            rr = self.item_rest_row[jj]
            if self.rest.is_open.iloc[rr]:
                items.append(self.card(rr, req, w, [f"Item-kNN: độ tương đồng {w:.2f}"]))
        return items[:k]

    def detail(self, business_id: str, req: Request) -> dict:
        r = self.rpos.get_loc(business_id)
        row = self.rest.iloc[r]
        attrs = {c: (None if pd.isna(row[c]) else row[c]) for c in self.rest.columns
                 if c not in ("business_id", "name", "address", "city", "state", "postal_code", "latitude",
                              "longitude", "yelp_stars", "yelp_review_count", "is_open", "categories",
                              "hours_json", "hours", "n_reviews", "n_tips", "avg_review_stars", "snippets")}
        return {**self.card(r, req), "all_categories": list(row.categories), "hours": row.hours,
                "attributes": {k: (v.item() if hasattr(v, "item") else v) for k, v in attrs.items()},
                "postal_code": row.postal_code, "state": row.state,
                "context": {"n_reviews": int(row.n_reviews), "n_tips": int(row.n_tips),
                            "avg_review_stars": None if pd.isna(row.avg_review_stars) else float(row.avg_review_stars),
                            "snippets": [dict(s) for s in row.snippets]},
                "in_cf_universe": business_id in self.upos,
                "similar": self.similar(business_id, req), "also_liked": self.also_liked(business_id, req)}

    def find(self, query: str, req: Request, k: int = 20) -> list[dict]:
        """Restaurants whose name contains ``query`` (most reviewed first), to rate them as a guest."""
        hit = self.rest.name.str.contains(query, case=False, regex=False).to_numpy() & self.rest.is_open.to_numpy()
        idx = np.where(hit)[0]
        order = idx[np.argsort(-self.rest.yelp_review_count.to_numpy()[idx])][:k]
        return [self.card(i, req) for i in order]

    def seed_restaurants(self, categories: list[str], price_max: int | None, req: Request, k: int = 18) -> list[dict]:
        """Well-known restaurants near ``req`` matching the signup answers, for the new customer to rate.

        Only restaurants of the CF universe are offered (a rating outside it cannot reach the CF models), spread
        evenly over the chosen categories so the answers cover different tastes."""
        d = haversine_km(req.lat, req.lon, self.rest.latitude.to_numpy(), self.rest.longitude.to_numpy())
        score = self.kb.logpop - d / 8.0
        mask = self.rest.is_open.to_numpy() & self.rpos.isin(self.split.items)
        if categories:
            want = set(categories)
            mask &= np.array([bool(set(c) & want) for c in self.rest.categories])
        if price_max:
            mask &= ~(self.rest.price.to_numpy(dtype=float) > price_max)
        idx = np.where(mask)[0]
        picked, per_cat, cap = [], {}, max(2, -(-k // max(len(categories), 1)))
        for i in idx[np.argsort(-score[idx])]:
            main = next(iter(set(self.rest.categories.iloc[i]) & set(categories)), None) or \
                (list(self.rest.categories.iloc[i]) or [""])[0]
            if per_cat.get(main, 0) < cap:
                per_cat[main] = per_cat.get(main, 0) + 1
                picked.append(i)
            if len(picked) == k:
                break
        return [self.card(i, req) for i in picked]

    # ------------------------------------------------------------------ knowledge-based
    def search(self, constraints: list[Constraint], req: Request, weights: dict | None = None, k: int = 30) -> dict:
        res = self.kb.search(constraints, req.context(), k=k, weights=weights)
        items = []
        for it in res["items"]:
            reasons = [f"✓ {m}" for m in it["matched"]][:3] + [f"? chưa rõ: {u}" for u in it["unknown"]][:1]
            items.append(self.card(self.rpos.get_loc(it["business_id"]), req, it["utility"], reasons))
        return {"total": res["total"], "items": items, "relaxations": res["relaxations"]}

    def critique(self, reference: str, direction: str, constraints: list[Constraint], req: Request) -> dict:
        sim = self.category_similarity(self.rpos.get_loc(reference))
        res = self.kb.critique(reference, direction, constraints, req.context(), similarity=sim)
        items = [self.card(self.rpos.get_loc(it["business_id"]), req, it["utility"],
                           [f"{res['critique'].capitalize()} so với quán đang xem"]) for it in res["items"]]
        return {"total": res["total"], "critique": res["critique"], "items": items}

    def popular_categories(self, n: int = 40) -> list[str]:
        c = pd.Series([x for cs in self.rest.categories[self.rest.is_open] for x in cs]).value_counts()
        return c.head(n).index.tolist()
