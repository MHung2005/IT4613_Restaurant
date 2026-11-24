"""Knowledge-based (constraint-based) recommendation with relaxation, MAUT utility and critiquing.

* A query is a list of :class:`Constraint`. ``required`` constraints filter (an *unknown* attribute
  value fails a required constraint); optional ones only add utility (unknown = half credit) - D8.
* When fewer than ``min_results`` restaurants satisfy the required constraints, :meth:`relaxations`
  enumerates the *minimal* sets of constraints whose removal yields enough results (a brute-force
  minimal-diagnosis search, cheap because a query has only a handful of constraints), plus numeric
  relaxations (larger radius, higher price cap, lower rating).
* Ranking uses a multi-attribute utility (MAUT): weighted sum of normalised distance, rating,
  popularity, price fit and the share of satisfied optional constraints.
* Critiques ("cheaper", "closer", "better rated", "different cuisine", ...) re-query relative to a
  reference restaurant and rank by similarity to it.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.data.parsing import NOISE_ORDER, is_open_at
from recsys.models.spatiotemporal import haversine_km


def category_vectors(categories) -> sp.csr_matrix:
    """L2-normalised multi-hot rows of the restaurants' category lists: ``V @ V[i].T`` is the cosine (Ochiai)
    similarity of the category sets, used to rank critiques, the "similar restaurants" list and the ILD metric.

    Categories are visited in sorted order, so the column order (and the float32 sums of the cosines) do not depend
    on Python's per-process string hash seed."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for r, cats in enumerate(categories):
        for c in sorted(set(cats)):
            rows.append(r)
            cols.append(vocab.setdefault(c, len(vocab)))
    V = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(categories), max(len(vocab), 1)))
    norms = np.sqrt(np.asarray(V.sum(1)).ravel())
    return (sp.diags(1.0 / np.maximum(norms, 1.0)) @ V).tocsr().astype(np.float32)


BOOL_KEYS = {"takeout", "delivery", "reservations", "outdoor_seating", "good_for_kids", "good_for_groups",
             "has_tv", "wheelchair", "happy_hour", "dogs_allowed", "caters", "table_service", "bike_parking"}
LABELS_VI = {
    "radius_km": "trong bán kính {v} km", "price_max": "giá tối đa {v}", "open_now": "đang mở cửa",
    "categories": "loại món: {v}", "min_rating": "từ {v}★", "alcohol": "đồ uống có cồn: {v}",
    "noise_max": "độ ồn tối đa: {v}", "wifi_free": "Wi-Fi miễn phí", "ambience": "không khí: {v}",
    "meal": "phù hợp bữa: {v}", "takeout": "mang đi", "delivery": "giao hàng", "reservations": "đặt bàn",
    "outdoor_seating": "chỗ ngồi ngoài trời", "good_for_kids": "phù hợp trẻ em",
    "good_for_groups": "phù hợp nhóm", "has_tv": "có TV", "wheelchair": "lối đi xe lăn",
    "happy_hour": "happy hour", "dogs_allowed": "cho phép chó", "caters": "phục vụ tiệc",
    "table_service": "phục vụ tại bàn", "bike_parking": "chỗ để xe đạp",
}
# order in which constraints are relaxed first (lower = less important by default)
DEFAULT_PRIORITY = {"has_tv": 1, "bike_parking": 1, "wifi_free": 1, "ambience": 2, "noise_max": 2,
                    "outdoor_seating": 3, "happy_hour": 3, "alcohol": 3, "min_rating": 4, "meal": 4,
                    "reservations": 4, "open_now": 5, "price_max": 6, "radius_km": 6, "categories": 7}


@dataclass
class Constraint:
    key: str
    value: Any = True
    required: bool = True

    def label(self) -> str:
        v = self.value
        if isinstance(v, (list, tuple)):
            v = ", ".join(map(str, v))
        if self.key == "price_max":
            v = "$" * int(self.value)
        return LABELS_VI.get(self.key, self.key).format(v=v)


@dataclass
class Context:
    lat: float
    lon: float
    weekday: int  # 0 = Monday, local time
    minute: int  # minute of day, local time


@dataclass
class Relaxation:
    remove: list[str] = field(default_factory=list)
    change: dict[str, Any] = field(default_factory=dict)
    n_results: int = 0

    def describe(self, constraints: list[Constraint]) -> str:
        by_key = {c.key: c for c in constraints}
        parts = [f"bỏ “{by_key[k].label()}”" for k in self.remove]
        for k, v in self.change.items():
            parts.append(f"đổi thành “{Constraint(k, v).label()}”")
        return " và ".join(parts) + f" → {self.n_results} kết quả"


class KnowledgeBase:
    def __init__(self, restaurants: pd.DataFrame, popularity: pd.Series | None = None):
        r = restaurants.reset_index(drop=True)
        self.r = r
        self.ids = r.business_id.to_numpy()
        self.pos = pd.Index(self.ids)
        self.lat, self.lon = r.latitude.to_numpy(), r.longitude.to_numpy()
        self.price = r.price.to_numpy(dtype=float)  # NaN = unknown
        self.stars = r.yelp_stars.to_numpy(dtype=float)
        pop = popularity.reindex(self.ids).fillna(0).to_numpy() if popularity is not None \
            else r.yelp_review_count.to_numpy(dtype=float)
        self.logpop = np.log1p(pop) / max(np.log1p(pop).max(), 1e-9)
        self.cats = [set(c) for c in r.categories]
        self.hours = [json.loads(h) if isinstance(h, str) else None for h in r.hours_json]
        self.is_open_biz = r.is_open.to_numpy(dtype=bool)

    # ----------------------------------------------------------------- constraint evaluation
    def _tri(self, known: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """Encode: 1 = satisfied, 0 = violated, NaN = unknown."""
        out = np.where(ok, 1.0, 0.0)
        out[~known] = np.nan
        return out

    def _bool_col(self, col: str) -> np.ndarray:
        v = self.r[col]
        known = v.notna().to_numpy() & v.isin([True, False]).to_numpy()
        return self._tri(known, (v == True).to_numpy())  # noqa: E712

    def evaluate(self, c: Constraint, ctx: Context) -> np.ndarray:
        k, v = c.key, c.value
        if k == "radius_km":
            d = haversine_km(ctx.lat, ctx.lon, self.lat, self.lon)
            return (d <= float(v)).astype(float)
        if k == "price_max":
            return self._tri(~np.isnan(self.price), self.price <= int(v))
        if k == "min_rating":
            return (self.stars >= float(v)).astype(float)
        if k == "categories":
            want = set(v)
            return np.array([1.0 if cs & want else 0.0 for cs in self.cats])
        if k == "open_now":
            st = [is_open_at(h, ctx.weekday, ctx.minute) for h in self.hours]
            return np.array([np.nan if s is None else float(s) for s in st])
        if k in BOOL_KEYS:
            return self._bool_col(k)
        if k == "wifi_free":
            w = self.r.wifi
            return self._tri(w.notna().to_numpy(), (w == "free").to_numpy())
        if k == "alcohol":
            a = self.r.alcohol
            return self._tri(a.notna().to_numpy(), a.isin(list(v)).to_numpy())
        if k == "noise_max":
            n = self.r.noise.map(NOISE_ORDER)
            return self._tri(n.notna().to_numpy(), (n <= NOISE_ORDER[v]).to_numpy())
        if k == "ambience":
            cols = [f"ambience_{a}" for a in v]
            vals = self.r[cols]
            known = vals.notna().any(axis=1).to_numpy()
            return self._tri(known, (vals == True).any(axis=1).to_numpy())  # noqa: E712
        if k == "meal":
            return self._bool_col(f"meal_{v}")
        raise ValueError(f"unknown constraint {k}")

    def satisfied_matrix(self, constraints: list[Constraint], ctx: Context) -> np.ndarray:
        if not constraints:
            return np.ones((len(self.ids), 0))
        return np.column_stack([self.evaluate(c, ctx) for c in constraints])

    @staticmethod
    def _passes(S: np.ndarray, cols: list[int]) -> np.ndarray:
        if not cols:
            return np.ones(S.shape[0], dtype=bool)
        sub = S[:, cols]
        return np.all(sub == 1.0, axis=1)  # NaN (unknown) fails a required constraint

    def filter_mask(self, constraints: list[Constraint], ctx: Context, only_open_business: bool = True,
                    S: np.ndarray | None = None, within: np.ndarray | None = None) -> np.ndarray:
        """Restaurants passing every required constraint; ``within`` (bool per restaurant) restricts the candidates
        further, e.g. to the CF universe of a history-based model."""
        S = self.satisfied_matrix(constraints, ctx) if S is None else S
        req = [i for i, c in enumerate(constraints) if c.required]
        mask = self._passes(S, req)
        if only_open_business:
            mask &= self.is_open_biz
        if within is not None:
            mask &= within
        return mask

    def soft_share(self, constraints: list[Constraint], S: np.ndarray) -> np.ndarray | None:
        """Share of the optional constraints each restaurant satisfies (unknown = half credit); None without any."""
        soft = [i for i, c in enumerate(constraints) if not c.required]
        if not soft:
            return None
        return np.nanmean(np.where(np.isnan(S[:, soft]), 0.5, S[:, soft]), axis=1)

    # ----------------------------------------------------------------- relaxation
    def relaxations(self, constraints: list[Constraint], ctx: Context, min_results: int = 5,
                    max_remove: int = 3, only_open_business: bool = True,
                    within: np.ndarray | None = None) -> list[Relaxation]:
        """Minimal relaxations; with ``within`` the result counts only include those candidates."""
        S = self.satisfied_matrix(constraints, ctx)
        base = self.is_open_biz if only_open_business else np.ones(len(self.ids), bool)
        if within is not None:
            base = base & within
        req = [i for i, c in enumerate(constraints) if c.required]
        found: list[Relaxation] = []
        minimal_sets: list[set[int]] = []
        for size in range(1, min(max_remove, len(req)) + 1):
            for drop in itertools.combinations(req, size):
                ds = set(drop)
                if any(m <= ds for m in minimal_sets):
                    continue  # not minimal
                keep = [i for i in req if i not in ds]
                n = int((self._passes(S, keep) & base).sum())
                if n >= min_results:
                    minimal_sets.append(ds)
                    found.append(Relaxation(remove=[constraints[i].key for i in drop], n_results=n))
        # numeric relaxations keep every constraint but loosen one threshold
        for i in req:
            c = constraints[i]
            for new in self._loosen(c):
                trial = list(constraints)
                trial[i] = Constraint(c.key, new, True)
                n = int(self.filter_mask(trial, ctx, only_open_business, within=within).sum())
                if n >= min_results:
                    found.append(Relaxation(change={c.key: new}, n_results=n))
                    break
        priority = {c.key: DEFAULT_PRIORITY.get(c.key, 3) for c in constraints}
        found.sort(key=lambda x: (len(x.remove) + len(x.change), sum(priority[k] for k in x.remove),
                                  -x.n_results))
        return found[:6]

    def relaxation_options(self, constraints: list[Constraint], ctx: Context, min_results: int = 5,
                           within: np.ndarray | None = None) -> list[dict]:
        """:meth:`relaxations` as JSON-ready dicts with a Vietnamese description."""
        return [asdict(r) | {"text": r.describe(constraints)}
                for r in self.relaxations(constraints, ctx, min_results, within=within)]

    @staticmethod
    def _loosen(c: Constraint) -> list:
        if c.key == "radius_km":
            return [round(float(c.value) * f, 1) for f in (1.5, 2, 3, 5)]
        if c.key == "price_max" and int(c.value) < 4:
            return list(range(int(c.value) + 1, 5))
        if c.key == "min_rating" and float(c.value) > 3:
            return [float(c.value) - 0.5, float(c.value) - 1.0]
        return []

    # ----------------------------------------------------------------- utility (MAUT)
    def utility(self, constraints: list[Constraint], ctx: Context, weights: dict[str, float] | None = None,
                preferred_price: float | None = None, S: np.ndarray | None = None) -> np.ndarray:
        w = {"distance": 1.0, "rating": 1.0, "popularity": 0.5, "price": 0.3, "soft": 1.0} | (weights or {})
        d = haversine_km(ctx.lat, ctx.lon, self.lat, self.lon)
        radius = next((float(c.value) for c in constraints if c.key == "radius_km"), 10.0)
        u_dist = np.clip(1 - d / max(radius * 1.5, 0.5), 0, 1)
        u_rating = (self.stars - 1) / 4
        if preferred_price is None:
            preferred_price = next((float(c.value) for c in constraints if c.key == "price_max"), 2.0)
        u_price = np.where(np.isnan(self.price), 0.5, 1 - np.abs(self.price - preferred_price) / 3)
        S = self.satisfied_matrix(constraints, ctx) if S is None else S
        u_soft = self.soft_share(constraints, S)
        u_soft = np.zeros(len(self.ids)) if u_soft is None else u_soft
        total = sum(w.values())
        return (w["distance"] * u_dist + w["rating"] * u_rating + w["popularity"] * self.logpop
                + w["price"] * u_price + w["soft"] * u_soft) / total

    # ----------------------------------------------------------------- search & critique
    def search(self, constraints: list[Constraint], ctx: Context, k: int = 20,
               weights: dict[str, float] | None = None, min_results: int = 5) -> dict:
        """Top-``k`` restaurants by utility among those passing the required constraints, with the minimal
        relaxations when fewer than ``min_results`` pass."""
        S = self.satisfied_matrix(constraints, ctx)
        mask = self.filter_mask(constraints, ctx, S=S)
        util = self.utility(constraints, ctx, weights, S=S)
        idx = np.where(mask)[0]
        order = idx[np.argsort(-util[idx])][:k]
        res = {"total": int(mask.sum()), "items": [self._explain(i, constraints, S, util, ctx) for i in order],
               "relaxations": []}
        if res["total"] < min_results and constraints:
            res["relaxations"] = self.relaxation_options(constraints, ctx, min_results)
        return res

    def _explain(self, i: int, constraints: list[Constraint], S: np.ndarray, util: np.ndarray, ctx: Context) -> dict:
        met = [constraints[j].label() for j in range(len(constraints)) if S[i, j] == 1.0]
        unknown = [constraints[j].label() for j in range(len(constraints)) if np.isnan(S[i, j])]
        return {"business_id": self.ids[i], "utility": float(util[i]), "matched": met, "unknown": unknown,
                "distance_km": float(haversine_km(ctx.lat, ctx.lon, self.lat[i], self.lon[i]))}

    CRITIQUES = {"cheaper": "rẻ hơn", "closer": "gần hơn", "better_rated": "đánh giá cao hơn",
                 "more_popular": "nổi tiếng hơn", "different_cuisine": "loại món khác", "similar": "tương tự"}

    def critique(self, reference: str, direction: str, constraints: list[Constraint], ctx: Context,
                 similarity: np.ndarray | None = None, k: int = 20) -> dict:
        """Unit critique relative to a reference restaurant; ``similarity`` = category similarity to it."""
        ri = int(self.pos.get_loc(reference))
        d = haversine_km(ctx.lat, ctx.lon, self.lat, self.lon)
        cond = {
            "cheaper": self.price < self.price[ri],
            "closer": d < d[ri] * 0.8,
            "better_rated": self.stars > self.stars[ri],
            "more_popular": self.logpop > self.logpop[ri],
            "different_cuisine": np.array([not (cs & self.cats[ri]) for cs in self.cats]),
            "similar": np.ones(len(self.ids), bool),
        }[direction]
        cond = cond.copy()
        cond[ri] = False
        if direction == "cheaper":
            cond &= ~np.isnan(self.price)
        S = self.satisfied_matrix(constraints, ctx)
        mask = self.filter_mask(constraints, ctx, S=S) & cond
        util = self.utility(constraints, ctx, S=S)
        sim = similarity if similarity is not None else np.zeros(len(self.ids))
        # stay close to the reference, except when the user explicitly asks for something different
        score = util if direction == "different_cuisine" else util + sim
        idx = np.where(mask)[0]
        order = idx[np.argsort(-score[idx])][:k]
        return {"total": int(mask.sum()), "critique": self.CRITIQUES[direction],
                "items": [self._explain(i, constraints, S, util, ctx) for i in order]}
