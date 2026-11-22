"""Online recommendation service used by the FastAPI backend.

Loads the artifacts written by :mod:`recsys.serving.build` and serves the four algorithms of the project:

* ``cf_basic``    basic collaborative filtering (item-based kNN)
* ``cf_advanced`` advanced collaborative filtering (ALS matrix factorisation)
* ``content``     content-based (categories, attributes, review/tip text)
* ``st_hft``      spatio-temporal HFT: review-text topics + time-decay + personalised 2D KDE
                  (:mod:`recsys.models.st_hft`)
* ``st_als``      spatio-temporal ALS: recency-weighted ALS fold-in + the same 2D KDE (:mod:`recsys.models.st_als`)
* ``st_lightgcn`` spatio-temporal LightGCN: graph item embeddings, recency-weighted fold-in + 2D KDE
                  (:mod:`recsys.models.st_lightgcn`)
* knowledge-based search with constraint relaxation and critiquing (:meth:`RecService.search`)

The history-based algorithms score a history row (``score_history``): the Yelp history of a sample user,
overridden by the ratings a visitor gives in the web app, so a guest is personalised without retraining.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import ARTIFACTS, CITY_CENTER, LIKE_THRESHOLD, LOCAL_TZ, ST_ALS, ST_HFT, ST_LIGHTGCN, TABLES
from recsys.data.dataset import Split
from recsys.data.parsing import is_open_at
from recsys.models.base import haversine_km
from recsys.models.content import DEFAULT_WEIGHTS
from recsys.models.kb import Constraint, Context, KnowledgeBase
from recsys.models.st_hft import KDE_EPS, day_of

ART = ARTIFACTS / "serving"

ALGORITHMS = {
    "cf_basic": {
        "model": "ItemKNN", "title": "Lọc cộng tác cơ bản",
        "method": "Item-based kNN: độ tương đồng cosine giữa các quán (có shrinkage)",
        "description": "Hai quán giống nhau nếu thường được cùng những người đánh giá. Điểm của một quán là tổng "
                       "độ tương đồng của nó với các quán trong lịch sử của bạn.",
    },
    "cf_advanced": {
        "model": "ALS", "title": "Lọc cộng tác nâng cao",
        "method": "Phân rã ma trận ALS trên phản hồi ẩn (256 nhân tố ẩn)",
        "description": "Mỗi người dùng và mỗi quán được biểu diễn bằng một vector nhân tố ẩn học từ toàn bộ ma "
                       "trận tương tác; điểm là tích vô hướng giữa vector của bạn và vector của quán.",
    },
    "content": {
        "model": "Content", "title": "Gợi ý dựa trên nội dung",
        "method": "TF-IDF (1–2 gram) trên nội dung review và tip của quán, hồ sơ người dùng có trọng số",
        "description": "Mỗi quán là một vector TF-IDF của các review và tip gần nhất (bảng item_context). Hồ sơ của "
                       "bạn là tổng có trọng số (số sao − 2,5) vector của các quán bạn đã đánh giá; quán được xếp "
                       "theo độ tương đồng cosine với hồ sơ.",
    },
    "st_hft": {
        "model": "STHFT", "timed": True, "title": "HFT Không-Thời Gian (Đề xuất)",
        "method": "HFT (nhân tố ẩn gắn với chủ đề review) + trọng số suy giảm theo thời gian + KDE 2D theo vị trí",
        "description": "Chủ đề của mỗi quán được học đồng thời từ số sao và từ nội dung review/tip, nên mỗi quán có "
                       "từ khoá chủ đề để giải thích gợi ý. Đánh giá gần đây được tin cậy hơn (nửa đời "
                       f"{ST_HFT['half_life_days']:.0f} ngày). Điểm cuối cùng trộn điểm dự đoán với mật độ không gian "
                       "quanh các khu bạn hay ăn (có thể nhiều trung tâm).",
    },
    "st_als": {
        "model": "STALS", "timed": True, "title": "ALS Không-Thời Gian (Đề xuất)",
        "method": "ALS trên phản hồi ẩn với độ tin cậy suy giảm theo thời gian + KDE 2D theo vị trí",
        "description": "Dùng lại vector nhân tố ẩn của quán trong ALS, nhưng khi tính vector của bạn thì đánh giá gần "
                       f"đây được tin cậy hơn (nửa đời {ST_ALS['half_life_days']:.0f} ngày). Điểm cuối cùng cộng "
                       "mật độ không gian quanh các khu bạn hay ăn (có thể nhiều trung tâm), nên quán giống gu của "
                       "bạn và nằm gần nơi bạn hay đến được ưu tiên.",
    },
    "st_lightgcn": {
        "model": "STLightGCN", "timed": True, "title": "LightGCN Không-Thời Gian (Đề xuất)",
        "method": "LightGCN (lan truyền nhiều bước trên đồ thị người dùng – quán) + trọng số thời gian + KDE 2D",
        "description": "Quán được biểu diễn bằng vector học từ đồ thị người dùng – quán qua nhiều bước lan truyền, nên "
                       "hai quán có chung nhiều người ghé (kể cả gián tiếp) sẽ gần nhau. Vector của bạn là trung bình "
                       "có trọng số các quán bạn thích, quán gần đây nặng hơn (nửa đời "
                       f"{ST_LIGHTGCN['half_life_days']:.0f} ngày). Điểm cuối cùng cộng mật độ không gian quanh các "
                       "khu bạn hay ăn.",
    },
}

# (max distance to the nearest liked restaurant as a multiple of the KDE bandwidth h, level, label). The level is
# derived from the same km figure printed on the card, so the two can never contradict each other (a percentile of
# the density does not work: recommended places are already KDE-selected, so most sit in the top density decile).
# The frontend colours the badge by ``level``.
AREA_FIT_LEVELS = ((1.0, "high", "Rất gần quán bạn từng thích"), (2.0, "mid", "Gần khu vực quen thuộc"),
                   (float("inf"), "low", "Xa khu vực quen thuộc"))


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
    def __init__(self, art_dir=ART):
        with open(art_dir / "split.pkl", "rb") as fh:
            s = pickle.load(fh)
        self.split = Split(fit_end=s["fit_end"], target_end=s["target_end"], target=s["target"], users=s["users"],
                           items=s["items"], X=s["X"], item_lat=s["item_lat"], item_lon=s["item_lon"],
                           T=s.get("T"))
        with open(art_dir / "models.pkl", "rb") as fh:
            self.models = pickle.load(fh)
        for m in self.models.values():
            m.split = self.split
        with open(art_dir / "content.pkl", "rb") as fh:
            self.content = pickle.load(fh)
        self.models["Content"].attach(self.content)
        if "STALS" in self.models:  # artifacts built before ST-ALS lack it; share the item factors of the ALS
            self.models["STALS"].attach(self.models["ALS"])
        self.meta = json.loads((art_dir / "meta.json").read_text())
        self.personas = pd.read_parquet(art_dir / "personas.parquet")

        self.rest = pd.read_parquet(TABLES["restaurants"]).reset_index(drop=True)
        self.rest["hours"] = [json.loads(h) if isinstance(h, str) else None for h in self.rest.hours_json]
        self.rpos = pd.Index(self.rest.business_id)  # row in restaurants / content index
        self.upos = pd.Index(self.split.items)  # column in the CF universe
        self.user_pos = pd.Index(self.split.users)
        self.item_rest_row = self.rpos.get_indexer(self.split.items)
        self.context_tbl = pd.read_parquet(TABLES["item_context"], columns=["business_id", "n_reviews", "n_tips",
                                                                            "avg_review_stars", "snippets"]
                                           ).set_index("business_id")
        self.users_meta = pd.read_parquet(TABLES["users"], columns=["user_id", "name"]).set_index("user_id")
        pop = pd.Series(self.split.item_popularity(), index=self.split.items)
        self.kb = KnowledgeBase(self.rest, popularity=pop)
        V = self.models["ALS"].V
        self.als_unit = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
        if "STLightGCN" in self.models:  # artifacts built before ST-LightGCN lack it
            E = self.models["STLightGCN"].item_embeddings
            self.lgcn_unit = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    # ------------------------------------------------------------------ helpers
    def has_restaurant(self, business_id: str) -> bool:
        return business_id in self.rpos

    def yelp_uidx(self, yelp_user_id: str | None) -> int | None:
        if not yelp_user_id:
            return None
        i = self.user_pos.get_indexer([yelp_user_id])[0]
        return int(i) if i >= 0 else None

    def history(self, ratings: list[tuple[str, float]], yelp_user_id: str | None = None) -> sp.csr_matrix:
        """1 x n_items star matrix: Yelp history (if any) overridden by the ratings given in the web app."""
        row = np.zeros(self.split.n_items, dtype=np.float32)
        u = self.yelp_uidx(yelp_user_id)
        if u is not None:
            r = self.split.X[u]
            row[r.indices] = r.data
        for bid, stars in ratings:
            j = self.upos.get_indexer([bid])[0]
            if j >= 0:
                row[j] = stars
        return sp.csr_matrix(row)

    def history_timed(self, ratings: list[tuple[str, float, str | None]], yelp_user_id: str | None = None
                      ) -> tuple[sp.csr_matrix, sp.csr_matrix, float | None]:
        """Like :meth:`history` plus the review day of every entry and the reference day ``t_ref`` for the decay.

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

    # ------------------------------------------------------------------ explanations
    def _reasons(self, algo: str, j: int, H: sp.csr_matrix) -> list[str]:
        liked = H.indices[H.data >= LIKE_THRESHOLD]
        if not len(liked):
            liked = H.indices
        if algo == "cf_basic":
            w = np.asarray(self.models["ItemKNN"].S[liked, j].todense()).ravel()
            order = np.argsort(-w)[:2]
            return [f"Hay được đánh giá cùng {self._name(liked[o])} (sim {w[o]:.2f})" for o in order if w[o] > 0]
        if algo == "cf_advanced":
            sims = self.als_unit[liked] @ self.als_unit[j]
            o = int(np.argmax(sims))
            return [f"Gần {self._name(liked[o])} trong không gian nhân tố ẩn (cos {sims[o]:.2f})"]
        rj, rows, weights = self.item_rest_row[j], self.item_rest_row[liked], self.models["Content"].weights
        sims = sum(w * np.asarray((self.content.blocks[b][rows] @ self.content.blocks[b][rj].T).todense()).ravel()
                   for b, w in weights.items()) / sum(weights.values())
        o = int(np.argmax(sims))
        out = [f"Nội dung giống {self._name(liked[o])} (cos {sims[o]:.2f})"]
        shared = set(self.rest.categories.iloc[rj]) & set(self.rest.categories.iloc[self.item_rest_row[liked[o]]])
        if shared:
            out.append("Cùng loại: " + ", ".join(sorted(shared)[:3]))
        return out

    # ------------------------------------------------------------------ history-based algorithms
    def recommend(self, algo: str, H: sp.csr_matrix, req: Request, k: int = 20, max_km: float | None = None,
                  yelp_user_id: str | None = None, T: sp.csr_matrix | None = None,
                  t_ref: float | None = None) -> dict:
        info = ALGORITHMS[algo]
        out = {"algorithm": algo, **info, "n_history": int(H.nnz), "items": []}
        if H.nnz == 0:
            return out
        model = self.models[info["model"]]
        extra = None
        if algo == "st_hft":
            scores, stars, dens, _ = model.score_parts(H, T, t_ref)
            scores, extra = scores[0], (stars[0], dens[0])
        elif info.get("timed"):  # ST-ALS / ST-LightGCN: preference + log KDE, fused here
            pref, log_kde = model.score_parts(H, T, t_ref)
            scores = model.fuse(pref, log_kde, H)[0]
            extra = np.clip(np.exp(log_kde[0]) - KDE_EPS, 0.0, None)  # back to the KDE density
        else:
            scores = model.score_history(H)[0]
        mask = self.rest.is_open.to_numpy()[self.item_rest_row].copy()
        mask[H.indices] = False
        if max_km:
            mask &= haversine_km(req.lat, req.lon, self.split.item_lat, self.split.item_lon) <= max_km
        cand = np.where(mask)[0]
        top = cand[np.argsort(-scores[cand], kind="stable")[:k]]  # ties: lower index first (deterministic)
        liked, visited = self._future(yelp_user_id, H)
        for j in top:
            if algo == "st_hft":
                c = self._st_hft_card(int(j), req, scores[j], extra[0][j], extra[1], H)
            elif algo == "st_als":
                c = self._st_als_card(int(j), req, scores[j], extra, H)
            elif algo == "st_lightgcn":
                c = self._st_lightgcn_card(int(j), req, scores[j], extra, H)
            else:
                c = self.card(self.item_rest_row[j], req, scores[j], self._reasons(algo, int(j), H))
            c["hit"] = "liked" if j in liked else "visited" if j in visited else None
            out["items"].append(c)
        out["hits"] = sum(1 for c in out["items"] if c["hit"] == "liked")
        out["n_future_likes"] = len(liked)
        return out

    def _st_hft_card(self, j: int, req: Request, score: float, pred_stars: float, dens: np.ndarray,
                     H: sp.csr_matrix) -> dict:
        """Card of an ST-HFT recommendation: topic keywords, area fit (KDE) and distance to the user's usual area."""
        m = self.models["STHFT"]
        topic = m.get_item_topics(j)
        area = self._area_fit(m.xy, j, dens, H, m.h)
        reasons = ["Chủ đề: " + ", ".join(topic["words"]),
                   f"{area['label']} · cách quán bạn đã thích gần nhất {area['km_to_usual']:.1f} km · "
                   f"dự đoán {np.clip(pred_stars, 1, 5):.1f}★"]
        c = self.card(self.item_rest_row[j], req, score, reasons)
        c["topics"] = topic["words"]
        c["area_fit"] = area
        return c

    def _st_als_card(self, j: int, req: Request, score: float, dens: np.ndarray, H: sp.csr_matrix) -> dict:
        """Card of an ST-ALS recommendation: ALS latent-space cue and spatial context (no review topics)."""
        area = self._area_fit(self.models["STALS"].xy, j, dens, H, self.models["STALS"].h)
        reasons = self._reasons("cf_advanced", j, H)
        reasons.append(f"{area['label']} · cách quán bạn đã thích gần nhất {area['km_to_usual']:.1f} km")
        c = self.card(self.item_rest_row[j], req, score, reasons)
        c["area_fit"] = area
        return c

    def _st_lightgcn_card(self, j: int, req: Request, score: float, dens: np.ndarray, H: sp.csr_matrix) -> dict:
        """Card of an ST-LightGCN recommendation: graph-embedding similarity cue and spatial context."""
        area = self._area_fit(self.models["STLightGCN"].xy, j, dens, H, self.models["STLightGCN"].h)
        liked = self._liked(H)
        sims = self.lgcn_unit[liked] @ self.lgcn_unit[j]
        o = int(np.argmax(sims))
        reasons = [f"Cùng cụm trên đồ thị người dùng – quán (LightGCN) với {self._name(liked[o])} (cos {sims[o]:.2f})",
                   f"{area['label']} · cách quán bạn đã thích gần nhất {area['km_to_usual']:.1f} km"]
        c = self.card(self.item_rest_row[j], req, score, reasons)
        c["area_fit"] = area
        return c

    @staticmethod
    def _liked(H: sp.csr_matrix) -> np.ndarray:
        """CF columns of the restaurants the user liked (all rated ones when there is none)."""
        liked = H.indices[H.data >= LIKE_THRESHOLD]
        return liked if len(liked) else H.indices

    @staticmethod
    def _area_fit(xy: np.ndarray, j: int, dens: np.ndarray, H: sp.csr_matrix, h: float) -> dict:
        """Area fit of item ``j``: the distance to the nearest restaurant the user liked, and the level/label from that
        distance in units of the KDE bandwidth ``h`` (km). ``value`` is the KDE density and ``percentile`` its rank
        among all restaurants of the user's CF universe (``dens``); both only feed the tooltip."""
        liked = RecService._liked(H)
        km = float(np.sqrt(((xy[liked] - xy[j]) ** 2).sum(1)).min())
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
        sim = self.content.similarity(r, DEFAULT_WEIGHTS)
        mask = self.rest.is_open.to_numpy().copy()
        mask[r] = False
        idx = np.where(mask)[0]
        order = idx[np.argsort(-sim[idx])][:k]
        return [self.card(i, req, sim[i], [f"Độ tương đồng nội dung {sim[i]:.2f}"]) for i in order]

    def also_liked(self, business_id: str, req: Request, k: int = 8) -> list[dict]:
        j = self.upos.get_indexer([business_id])[0]
        if j < 0:
            return []
        items = []
        for jj, w in self.models["ItemKNN"].neighbours(int(j), n=k * 2):
            rr = self.item_rest_row[jj]
            if self.rest.is_open.iloc[rr]:
                items.append(self.card(rr, req, w, [f"Item-kNN sim {w:.2f}"]))
        return items[:k]

    def detail(self, business_id: str, req: Request) -> dict:
        r = self.rpos.get_loc(business_id)
        row = self.rest.iloc[r]
        attrs = {c: (None if pd.isna(row[c]) else row[c]) for c in self.rest.columns
                 if c not in ("business_id", "name", "address", "city", "state", "postal_code", "latitude",
                              "longitude", "yelp_stars", "yelp_review_count", "is_open", "categories",
                              "hours_json", "hours")}
        ctx = self.context_tbl.loc[business_id]
        return {**self.card(r, req), "all_categories": list(row.categories), "hours": row.hours,
                "attributes": {k: (v.item() if hasattr(v, "item") else v) for k, v in attrs.items()},
                "postal_code": row.postal_code, "state": row.state,
                "context": {"n_reviews": int(ctx.n_reviews), "n_tips": int(ctx.n_tips),
                            "avg_review_stars": None if pd.isna(ctx.avg_review_stars) else float(ctx.avg_review_stars),
                            "snippets": [dict(s) for s in ctx.snippets]},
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
        ctx = req.context()
        S = self.kb.satisfied_matrix(constraints, ctx)
        mask = self.kb.filter_mask(constraints, ctx, S=S)
        util = self.kb.utility(constraints, ctx, weights, S=S)
        idx = np.where(mask)[0]
        order = idx[np.argsort(-util[idx])][:k]
        items = []
        for i in order:
            ex = self.kb._explain(i, constraints, S, util, ctx)
            reasons = [f"✓ {m}" for m in ex["matched"]][:3] + [f"? chưa rõ: {u}" for u in ex["unknown"]][:1]
            items.append(self.card(i, req, util[i], reasons))
        out = {"total": int(mask.sum()), "items": items, "relaxations": []}
        if out["total"] < 5 and constraints:
            out["relaxations"] = self.kb.relaxation_options(constraints, ctx, 5)
        return out

    def critique(self, reference: str, direction: str, constraints: list[Constraint], req: Request) -> dict:
        sim = self.content.similarity(self.rpos.get_loc(reference), DEFAULT_WEIGHTS)
        res = self.kb.critique(reference, direction, constraints, req.context(), similarity=sim)
        items = [self.card(self.rpos.get_loc(it["business_id"]), req, it["utility"],
                           [f"{res['critique'].capitalize()} so với quán đang xem"]) for it in res["items"]]
        return {"total": res["total"], "critique": res["critique"], "items": items}

    def popular_categories(self, n: int = 40) -> list[str]:
        c = pd.Series([x for cs in self.rest.categories[self.rest.is_open] for x in cs]).value_counts()
        return c.head(n).index.tolist()
