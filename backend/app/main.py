"""FastAPI application: REST API under /api and the built React app under /.

Run (from the repository root): ``uvicorn backend.app.main:app --port 8000``

Recommendations require an account. Signing up is a form whose answers (area, favourite cuisines, budget,
amenities, ambience, meals and a few rated restaurants) give a new customer a profile the four algorithms can use
immediately; a sample Yelp user can also be opened as a demo account (their history before the cutoff).
"""

from __future__ import annotations

import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recsys.config import CITY_CENTER, LOCAL_TZ
from recsys.models.kb import LABELS_VI, Constraint
from recsys.serving.service import ALGORITHMS, RecService, Request

from . import db as appdb
from .auth import current_account, hash_password, make_token, verify_password
from .db import get_db

STATE: dict[str, Any] = {}
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"
LOCATIONS = [
    {"name": "Center City (City Hall)", "lat": 39.9526, "lon": -75.1652},
    {"name": "Old City", "lat": 39.9522, "lon": -75.1426},
    {"name": "Chinatown", "lat": 39.9557, "lon": -75.1550},
    {"name": "Rittenhouse Square", "lat": 39.9496, "lon": -75.1718},
    {"name": "South Philly / East Passyunk", "lat": 39.9289, "lon": -75.1640},
    {"name": "Fishtown", "lat": 39.9713, "lon": -75.1287},
    {"name": "University City", "lat": 39.9522, "lon": -75.1932},
    {"name": "Manayunk", "lat": 40.0265, "lon": -75.2246},
    {"name": "Cherry Hill, NJ", "lat": 39.9348, "lon": -75.0307},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    appdb.init_db()
    t0 = time.time()
    STATE["svc"] = RecService.load()
    STATE["load_seconds"] = round(time.time() - t0, 1)
    yield


app = FastAPI(title="Yelp Restaurant Recommender API", version="2.1", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def svc() -> RecService:
    return STATE["svc"]


def parse_when(when: str | None) -> datetime | None:
    if not when:
        return None
    try:
        return datetime.fromisoformat(when).replace(tzinfo=ZoneInfo(LOCAL_TZ))
    except ValueError as e:
        raise HTTPException(400, f"when không hợp lệ: {when}") from e


def require_restaurant(business_id: str) -> None:
    if not svc().has_restaurant(business_id):
        raise HTTPException(404, "Không tìm thấy nhà hàng")


# ---------------------------------------------------------------------------- public: meta & demo users


@app.get("/api/health")
def health():
    return {"ok": True, "load_seconds": STATE.get("load_seconds"), "cutoff": svc().meta["cutoff"]}


@app.get("/api/meta")
def meta():
    s = svc()
    return {"city_center": CITY_CENTER, "locations": LOCATIONS, "categories": s.popular_categories(),
            "cutoff": s.meta["cutoff"], "n_restaurants": int(s.rest.is_open.sum()), "n_cf_items": s.split.n_items,
            "algorithms": {k: {f: v[f] for f in ("title", "method", "description")} for k, v in ALGORITHMS.items()},
            "constraint_labels": LABELS_VI, "critiques": s.kb.CRITIQUES}


@app.get("/api/users")
def users():
    """Sample Yelp users that can be opened as demo accounts (history before the cutoff, likes after it)."""
    return {"users": svc().personas.to_dict(orient="records")}


# ---------------------------------------------------------------------------- accounts


class Place(BaseModel):
    name: str = Field(max_length=120)
    lat: float = Field(ge=39, le=41)
    lon: float = Field(ge=-76, le=-74)


class ProfileIn(BaseModel):
    """Answers of the signup form, used by every algorithm for a customer without Yelp history."""

    location: Place
    categories: list[str] = Field(min_length=1, max_length=15)
    price_max: int | None = Field(default=None, ge=1, le=4)
    attributes: list[str] = []  # amenities the customer cares about (knowledge-based constraint keys)
    ambience: list[str] = []
    meals: list[str] = []
    max_km: float = Field(default=10, gt=0, le=50)


class RatingIn(BaseModel):
    business_id: str
    stars: float = Field(ge=1, le=5)


class RegisterIn(BaseModel):
    email: str = Field(min_length=3, max_length=255, pattern=r"^[^@\s]+@[^@\s]+$")
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=128)
    profile: ProfileIn
    ratings: list[RatingIn] = Field(min_length=3, max_length=50)


class LoginIn(BaseModel):
    email: str
    password: str


def account_out(db: sqlite3.Connection, account: dict) -> dict:
    s = svc()
    ratings = []
    for bid, stars in appdb.ratings(db, account["id"]):
        i = s.rpos.get_indexer([bid])[0]
        if i >= 0:
            ratings.append({"business_id": bid, "name": s.rest.name.iloc[i], "stars": stars})
    u = s.yelp_uidx(account["yelp_user_id"])
    return {"id": account["id"], "email": account["email"], "name": account["name"],
            "yelp_user_id": account["yelp_user_id"], "profile": account["profile"], "ratings": ratings,
            "n_yelp_history": int(s.split.X[u].nnz) if u is not None else 0}


def auth_out(db: sqlite3.Connection, account_id: int) -> dict:
    return {"token": make_token(account_id), "user": account_out(db, appdb.get_account(db, account_id=account_id))}


@app.post("/api/signup/seeds")
def signup_seeds(body: ProfileIn):
    """Restaurants matching the form answers so far, for the last signup step (rate a few)."""
    req = Request(body.location.lat, body.location.lon)
    return {"items": svc().seed_restaurants(body.categories, body.price_max, req)}


@app.post("/api/auth/register")
def register(body: RegisterIn, db: sqlite3.Connection = Depends(get_db)):
    email = body.email.strip().lower()
    if appdb.get_account(db, email=email):
        raise HTTPException(409, "Email đã được đăng ký")
    for r in body.ratings:
        require_restaurant(r.business_id)
    account_id = appdb.create_account(db, email, body.name.strip(), hash_password(body.password),
                                      body.profile.model_dump())
    for r in body.ratings:
        appdb.set_rating(db, account_id, r.business_id, r.stars)
    return auth_out(db, account_id)


@app.post("/api/auth/login")
def login(body: LoginIn, db: sqlite3.Connection = Depends(get_db)):
    account = appdb.get_account(db, email=body.email.strip().lower())
    if account is None or not verify_password(body.password, account["password_hash"]):
        raise HTTPException(401, "Sai email hoặc mật khẩu")
    return auth_out(db, account["id"])


class DemoIn(BaseModel):
    yelp_user_id: str


@app.post("/api/auth/demo")
def demo_login(body: DemoIn, db: sqlite3.Connection = Depends(get_db)):
    """Log in as a sample Yelp user: a demo account whose history is their real Yelp history."""
    s = svc()
    u = s.yelp_uidx(body.yelp_user_id)
    if u is None:
        raise HTTPException(404, "Không có user Yelp này trong dữ liệu huấn luyện")
    email = f"{body.yelp_user_id.lower()}@demo.yelp"
    account = appdb.get_account(db, email=email)
    if account is not None:
        return auth_out(db, account["id"])
    H = s.split.X[u]
    rows = s.item_rest_row[H.indices]
    cats = pd.Series([c for r in rows for c in s.rest.categories.iloc[r]]).value_counts()
    profile = {"location": {"name": "khu vực quen thuộc (theo lịch sử Yelp)",
                            "lat": float(s.split.item_lat[H.indices].mean()),
                            "lon": float(s.split.item_lon[H.indices].mean())},
               "categories": cats.head(5).index.tolist(), "price_max": None, "attributes": [], "ambience": [],
               "meals": [], "max_km": 10}
    name = f"{s.users_meta.name.get(body.yelp_user_id, 'Yelp user')} (Yelp)"
    account_id = appdb.create_account(db, email, name, hash_password(secrets.token_hex(16)), profile,
                                      yelp_user_id=body.yelp_user_id)
    return auth_out(db, account_id)


@app.get("/api/me")
def me(account: dict = Depends(current_account), db: sqlite3.Connection = Depends(get_db)):
    return account_out(db, account)


@app.put("/api/me/profile")
def update_profile(body: ProfileIn, account: dict = Depends(current_account),
                   db: sqlite3.Connection = Depends(get_db)):
    appdb.set_profile(db, account["id"], body.model_dump())
    return account_out(db, appdb.get_account(db, account_id=account["id"]))


class RateIn(BaseModel):
    stars: float | None = Field(default=None, ge=1, le=5)  # None removes the rating


@app.put("/api/me/ratings/{business_id}")
def rate(business_id: str, body: RateIn, account: dict = Depends(current_account),
         db: sqlite3.Connection = Depends(get_db)):
    require_restaurant(business_id)
    appdb.set_rating(db, account["id"], business_id, body.stars)
    return account_out(db, account)


def history_timed(db: sqlite3.Connection, account: dict):
    """History row scored by the recommenders: Yelp history (demo accounts) overridden by website ratings, with
    the review times (web ratings: ``created_at``; Yelp history: review dates)."""
    return svc().history_timed(appdb.ratings_timed(db, account["id"]), account["yelp_user_id"])  # (H, T, t_ref)


@app.get("/api/me/history")
def my_history(lat: float = CITY_CENTER[0], lon: float = CITY_CENTER[1], account: dict = Depends(current_account),
               db: sqlite3.Connection = Depends(get_db)):
    H, _, _ = history_timed(db, account)
    return {"n_history": int(H.nnz), "history": svc().user_history(H, Request(lat, lon))}


# ---------------------------------------------------------------------------- history-based algorithms (login)


class ConstraintIn(BaseModel):
    key: str
    value: Any = True
    required: bool = True


def to_constraints(items: list[ConstraintIn]) -> list[Constraint]:
    return [Constraint(c.key, c.value, c.required) for c in items]


class RecommendIn(BaseModel):
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    max_km: float | None = Field(default=None, gt=0)
    k: int = Field(default=20, ge=1, le=50)
    # hybrid: knowledge-based constraints (required = filter, optional = small boost), ranked by the model
    constraints: list[ConstraintIn] = []
    when: str | None = None  # local time for "open_now"; default = now


@app.post("/api/recommend/{algo}")
def recommend(algo: str, body: RecommendIn, account: dict = Depends(current_account),
              db: sqlite3.Connection = Depends(get_db)):
    if algo not in ALGORITHMS:
        raise HTTPException(404, f"Thuật toán không tồn tại: {algo}")
    t0 = time.time()
    H, T, t_ref = history_timed(db, account)  # fold-in with time-decay needs the time of every rating
    req = Request(body.lat, body.lon, parse_when(body.when))
    try:
        out = svc().recommend(algo, H, req, body.k, body.max_km, account["yelp_user_id"], T, t_ref,
                              to_constraints(body.constraints))
    except (ValueError, TypeError, KeyError) as e:  # malformed constraint value
        raise HTTPException(400, f"Ràng buộc không hợp lệ: {e}") from e
    return out | {"ms": round(1000 * (time.time() - t0))}


# ---------------------------------------------------------------------------- knowledge-based (login)


class SearchIn(BaseModel):
    constraints: list[ConstraintIn] = []
    weights: dict[str, float] | None = None
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: str | None = None
    k: int = Field(default=30, ge=1, le=60)


@app.post("/api/knowledge/search")
def search(body: SearchIn, account: dict = Depends(current_account)):
    try:
        return svc().search(to_constraints(body.constraints), Request(body.lat, body.lon, parse_when(body.when)),
                            body.weights, body.k)
    except (ValueError, TypeError, KeyError) as e:  # malformed constraint value
        raise HTTPException(400, f"Ràng buộc không hợp lệ: {e}") from e


class CritiqueIn(BaseModel):
    reference: str
    direction: str
    constraints: list[ConstraintIn] = []
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: str | None = None


@app.post("/api/knowledge/critique")
def critique(body: CritiqueIn, account: dict = Depends(current_account)):
    s = svc()
    if body.direction not in s.kb.CRITIQUES:
        raise HTTPException(400, "critique không hợp lệ")
    require_restaurant(body.reference)
    try:
        return s.critique(body.reference, body.direction, to_constraints(body.constraints),
                          Request(body.lat, body.lon, parse_when(body.when)))
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(400, f"Ràng buộc không hợp lệ: {e}") from e


# ---------------------------------------------------------------------------- restaurants (login)


@app.get("/api/restaurants")
def find_restaurants(q: str = Query(min_length=2, max_length=80), lat: float = CITY_CENTER[0],
                     lon: float = CITY_CENTER[1], account: dict = Depends(current_account)):
    return {"items": svc().find(q, Request(lat, lon))}


@app.get("/api/restaurants/{business_id}")
def restaurant(business_id: str, lat: float = CITY_CENTER[0], lon: float = CITY_CENTER[1],
               account: dict = Depends(current_account)):
    require_restaurant(business_id)
    return svc().detail(business_id, Request(lat, lon))


# ---------------------------------------------------------------------------- frontend (built React app)

if FRONTEND.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (FRONTEND / path).resolve()
        if path and f.is_relative_to(FRONTEND) and f.is_file():  # no "../" escapes out of the build folder
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
