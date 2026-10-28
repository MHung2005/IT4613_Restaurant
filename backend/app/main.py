"""FastAPI application: REST API under /api and the built React app under /.

Run (from the repository root): ``uvicorn backend.app.main:app --port 8000``
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from recsys.config import CITY_CENTER, LOCAL_TZ
from recsys.models.kb import LABELS_VI, Constraint
from recsys.serving.service import RecService, Request

from .auth import current_user, hash_password, make_token, optional_user, verify_password
from .db import Event, Interaction, User, get_db, init_db, now

STATE: dict[str, Any] = {}
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"
SESSION_IDLE = timedelta(minutes=30)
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
    init_db()
    t0 = time.time()
    STATE["svc"] = RecService()
    STATE["load_seconds"] = round(time.time() - t0, 1)
    yield


app = FastAPI(title="Yelp Restaurant Recommender API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def svc() -> RecService:
    return STATE["svc"]


# ---------------------------------------------------------------------------- helpers


def parse_when(when: str | None) -> datetime | None:
    if not when:
        return None
    try:
        return datetime.fromisoformat(when).replace(tzinfo=ZoneInfo(LOCAL_TZ))
    except ValueError as e:
        raise HTTPException(400, f"when không hợp lệ: {when}") from e


def user_feedback(db: Session, user: User | None) -> tuple[list[tuple[str, float]], set[str], str | None]:
    """In-app feedback -> (history entries, dismissed ids, most recent liked id)."""
    if user is None:
        return [], set(), None
    rows = db.scalars(select(Interaction).where(Interaction.user_id == user.id)
                      .order_by(Interaction.created_at)).all()
    stars: dict[str, float] = {}
    rank = {"save": 1, "like": 2, "rate": 3}
    level: dict[str, int] = {}
    dismissed: set[str] = set()
    last_liked = None
    for r in rows:
        if r.kind == "dismiss":
            dismissed.add(r.business_id)
            continue
        val = r.value if r.kind == "rate" else 5.0 if r.kind == "like" else 4.0
        if rank[r.kind] >= level.get(r.business_id, 0):
            stars[r.business_id], level[r.business_id] = float(val), rank[r.kind]
        if val >= 4:
            last_liked = r.business_id
    return list(stars.items()), dismissed, last_liked


def session_items(db: Session, session_id: str | None) -> list[str]:
    if not session_id:
        return []
    ev = db.scalars(select(Event).where(Event.session_id == session_id, Event.business_id.is_not(None))
                    .order_by(Event.created_at)).all()
    items, last = [], None
    for e in ev:
        t = e.created_at if e.created_at.tzinfo else e.created_at.replace(tzinfo=now().tzinfo)
        if last is not None and t - last > SESSION_IDLE:
            items = []  # idle for too long: a new session starts
        items.append(e.business_id)
        last = t
    return items[-10:]


class ConstraintIn(BaseModel):
    key: str
    value: Any = True
    required: bool = True


def to_constraints(items: list[ConstraintIn]) -> list[Constraint]:
    return [Constraint(c.key, c.value, c.required) for c in items]


def require_restaurant(business_id: str) -> None:
    if not svc().has_restaurant(business_id):
        raise HTTPException(404, "Không tìm thấy nhà hàng")


def user_out(db: Session, u: User) -> dict:
    n = db.scalar(select(func.count()).where(Interaction.user_id == u.id))
    yelp_hist = 0
    if u.yelp_user_id:
        i = svc().yelp_uidx(u.yelp_user_id)
        yelp_hist = int(svc().split.X[i].nnz) if i is not None else 0
    return {"id": u.id, "name": u.name, "email": u.email, "yelp_user_id": u.yelp_user_id, "prefs": u.prefs or {},
            "n_interactions": n, "n_yelp_history": yelp_hist}


# ---------------------------------------------------------------------------- meta & auth


@app.get("/api/health")
def health():
    return {"ok": True, "load_seconds": STATE.get("load_seconds"), "cutoff": svc().meta["cutoff"]}


@app.get("/api/meta")
def meta():
    s = svc()
    return {"city_center": CITY_CENTER, "locations": LOCATIONS, "categories": s.popular_categories(),
            "cutoff": s.meta["cutoff"], "n_restaurants": int(s.rest.is_open.sum()),
            "n_cf_items": s.split.n_items, "constraint_labels": LABELS_VI, "critiques": s.kb.CRITIQUES}


class RegisterIn(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=128)


class LoginIn(BaseModel):
    email: str
    password: str


@app.post("/api/auth/register")
def register(body: RegisterIn, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Email đã được đăng ký")
    u = User(email=email, name=body.name.strip(), password_hash=hash_password(body.password), prefs={})
    db.add(u)
    db.commit()
    return {"token": make_token(u), "user": user_out(db, u)}


@app.post("/api/auth/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if not u or not u.password_hash or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "Sai email hoặc mật khẩu")
    return {"token": make_token(u), "user": user_out(db, u)}


class DemoIn(BaseModel):
    yelp_user_id: str


@app.post("/api/auth/demo")
def demo_login(body: DemoIn, db: Session = Depends(get_db)):
    """Log in as one of the sample Yelp users (their real Yelp history is the starting profile)."""
    s = svc()
    if s.yelp_uidx(body.yelp_user_id) is None:
        raise HTTPException(404, "Không có user Yelp này trong dữ liệu huấn luyện")
    u = db.scalar(select(User).where(User.yelp_user_id == body.yelp_user_id))
    if u is None:
        name = str(s.users_meta.name.get(body.yelp_user_id, "Yelp user"))
        u = User(name=f"{name} (Yelp)", yelp_user_id=body.yelp_user_id, prefs={})
        db.add(u)
        db.commit()
    return {"token": make_token(u), "user": user_out(db, u)}


@app.get("/api/me")
def me(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return user_out(db, user)


class PrefsIn(BaseModel):
    categories: list[str] = []
    price_max: int | None = None
    attributes: list[str] = []
    location: dict | None = None


@app.put("/api/me/prefs")
def set_prefs(body: PrefsIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    user.prefs = body.model_dump()
    db.add(user)
    db.commit()
    return user_out(db, user)


# ---------------------------------------------------------------------------- recommendations


@app.get("/api/recommendations/home")
def home(lat: float = CITY_CENTER[0], lon: float = CITY_CENTER[1], when: str | None = None,
         session_id: str | None = None, open_now: bool = False,
         user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    t0 = time.time()
    s = svc()
    entries, dismissed, last_liked = user_feedback(db, user)
    H = s.history(entries, user.yelp_user_id if user else None)
    req = Request(lat, lon, parse_when(when))
    rows = s.home(H, req, dismissed, session_items(db, session_id), last_liked, open_now_only=open_now)
    if user and H.nnz == 0 and user.prefs:
        rows.insert(0, prefs_row(user.prefs, req))
    return {"rows": rows, "n_history": int(H.nnz), "meal": req.meal(), "ms": round(1000 * (time.time() - t0))}


def prefs_row(prefs: dict, req: Request) -> dict:
    """Cold-start row from onboarding preferences (knowledge-based, soft constraints)."""
    cons = []
    if prefs.get("categories"):
        cons.append(Constraint("categories", prefs["categories"], required=True))
    if prefs.get("price_max"):
        cons.append(Constraint("price_max", prefs["price_max"], required=False))
    for a in prefs.get("attributes", []):
        cons.append(Constraint(a, True, required=False))
    cons.append(Constraint("radius_km", 8, required=True))
    res = svc().search(cons, req, k=12)
    return {"key": "prefs", "title": "Theo sở thích bạn đã chọn", "method": "knowledge-based (MAUT)",
            "items": res["items"]}


@app.get("/api/restaurants/{business_id}")
def restaurant(business_id: str, lat: float = CITY_CENTER[0], lon: float = CITY_CENTER[1],
               user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    require_restaurant(business_id)
    s = svc()
    req = Request(lat, lon)
    d = s.detail(business_id, req)
    d["similar"] = s.similar(business_id, req)
    d["also_liked"] = s.also_liked(business_id, req)
    if user:
        mine = db.scalars(select(Interaction).where(Interaction.user_id == user.id,
                                                    Interaction.business_id == business_id)).all()
        d["my"] = {i.kind: i.value if i.kind == "rate" else True for i in mine}
    return d


class SearchIn(BaseModel):
    constraints: list[ConstraintIn] = []
    query: str | None = None
    weights: dict[str, float] | None = None
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: str | None = None
    k: int = 30


@app.post("/api/search")
def search(body: SearchIn, user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    s = svc()
    H = None
    if user:
        entries, _, _ = user_feedback(db, user)
        H = s.history(entries, user.yelp_user_id)
    try:
        return s.search(to_constraints(body.constraints), Request(body.lat, body.lon, parse_when(body.when)), H,
                        body.query, body.weights, min(body.k, 60))
    except (ValueError, TypeError, KeyError) as e:  # malformed constraint value
        raise HTTPException(400, f"Ràng buộc không hợp lệ: {e}") from e


class CritiqueIn(BaseModel):
    reference: str
    direction: str
    constraints: list[ConstraintIn] = []
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]
    when: str | None = None


@app.post("/api/critique")
def critique(body: CritiqueIn):
    s = svc()
    if body.direction not in s.kb.CRITIQUES:
        raise HTTPException(400, "critique không hợp lệ")
    require_restaurant(body.reference)
    try:
        return s.critique(body.reference, body.direction, to_constraints(body.constraints),
                          Request(body.lat, body.lon, parse_when(body.when)))
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(400, f"Ràng buộc không hợp lệ: {e}") from e


class SeedIn(BaseModel):
    categories: list[str] = []
    price_max: int | None = None
    lat: float = CITY_CENTER[0]
    lon: float = CITY_CENTER[1]


@app.post("/api/onboarding/seeds")
def seeds(body: SeedIn):
    return {"items": svc().seed_restaurants(body.categories, body.price_max, Request(body.lat, body.lon))}


# ---------------------------------------------------------------------------- feedback & events


class InteractionIn(BaseModel):
    business_id: str
    kind: str = Field(pattern="^(rate|like|save|dismiss)$")
    value: float | None = Field(default=None, ge=1, le=5)


@app.post("/api/interactions")
def add_interaction(body: InteractionIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    require_restaurant(body.business_id)
    if body.kind == "rate" and body.value is None:
        raise HTTPException(400, "Cần số sao")
    row = db.scalar(select(Interaction).where(Interaction.user_id == user.id, Interaction.business_id ==
                                              body.business_id, Interaction.kind == body.kind))
    if row is None:
        row = Interaction(user_id=user.id, business_id=body.business_id, kind=body.kind)
    row.value, row.created_at = body.value, now()
    db.add(row)
    db.commit()
    return {"ok": True}


@app.delete("/api/interactions/{business_id}/{kind}")
def remove_interaction(business_id: str, kind: str, user: User = Depends(current_user),
                       db: Session = Depends(get_db)):
    row = db.scalar(select(Interaction).where(Interaction.user_id == user.id, Interaction.business_id ==
                                              business_id, Interaction.kind == kind))
    if row:
        db.delete(row)
        db.commit()
    return {"ok": True}


@app.get("/api/me/interactions")
def my_interactions(lat: float = CITY_CENTER[0], lon: float = CITY_CENTER[1], user: User = Depends(current_user),
                    db: Session = Depends(get_db)):
    s = svc()
    req = Request(lat, lon)
    rows = db.scalars(select(Interaction).where(Interaction.user_id == user.id)
                      .order_by(Interaction.created_at.desc())).all()
    out = []
    for r in rows:
        i = s.rpos.get_indexer([r.business_id])[0]
        if i >= 0:
            out.append({"kind": r.kind, "value": r.value, "created_at": r.created_at.isoformat(),
                        "restaurant": s.card(i, req)})
    yelp = []
    if user.yelp_user_id:
        u = s.yelp_uidx(user.yelp_user_id)
        if u is not None:
            h = s.split.X[u]
            for j, st in sorted(zip(h.indices, h.data, strict=True), key=lambda x: -x[1])[:50]:
                yelp.append({"stars": float(st), "restaurant": s.card(s.item_rest_row[j], req)})
    return {"app": out, "yelp_history": yelp}


class EventIn(BaseModel):
    session_id: str = Field(min_length=4, max_length=64)
    kind: str = Field(pattern="^(view|click|search)$")
    business_id: str | None = None
    payload: dict = {}


@app.post("/api/events")
def log_event(body: EventIn, user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    db.add(Event(user_id=user.id if user else None, session_id=body.session_id, kind=body.kind,
                 business_id=body.business_id, payload=body.payload))
    db.commit()
    return {"ok": True}


# ---------------------------------------------------------------------------- lab (for the lecturer)


@app.get("/api/lab/personas")
def personas():
    return {"personas": svc().personas.to_dict(orient="records"), "cutoff": svc().meta["cutoff"]}


@app.get("/api/lab/compare/{yelp_user_id}")
def lab_compare(yelp_user_id: str, k: int = Query(10, ge=5, le=30)):
    try:
        return svc().lab_compare(yelp_user_id, k)
    except KeyError as e:
        raise HTTPException(404, "Không có user Yelp này") from e


@app.get("/api/lab/results")
def lab_results():
    return {"results": svc().results(), "hybrid": svc().meta.get("hybrid"), "best_params": svc().meta.get(
        "best_params")}


# ---------------------------------------------------------------------------- frontend (built React app)

if FRONTEND.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (FRONTEND / path).resolve()
        if path and f.is_relative_to(FRONTEND) and f.is_file():  # no "../" escapes out of the build folder
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
