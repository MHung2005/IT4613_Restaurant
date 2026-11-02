"""Parsers for the stringly-typed Yelp ``attributes`` and ``hours`` fields (see D7, D8), and ZIP -> state.

Raw attribute values mix several encodings: ``"True"``, ``"u'free'"``, ``"'free'"``, ``"None"``,
``"2"`` and Python dict literals such as ``"{'romantic': False, 'casual': True}"``.
Missing values always mean *unknown*, never *False*.
"""

from __future__ import annotations

import ast
from typing import Any

# --------------------------------------------------------------------------- attributes

BOOL_ATTRS = {
    "RestaurantsTakeOut": "takeout",
    "RestaurantsDelivery": "delivery",
    "RestaurantsReservations": "reservations",
    "OutdoorSeating": "outdoor_seating",
    "GoodForKids": "good_for_kids",
    "RestaurantsGoodForGroups": "good_for_groups",
    "HasTV": "has_tv",
    "BikeParking": "bike_parking",
    "Caters": "caters",
    "RestaurantsTableService": "table_service",
    "WheelchairAccessible": "wheelchair",
    "HappyHour": "happy_hour",
    "DogsAllowed": "dogs_allowed",
    "BusinessAcceptsCreditCards": "credit_cards",
}
ENUM_ATTRS = {
    "Alcohol": ("alcohol", {"none": "none", "beer_and_wine": "beer_and_wine", "full_bar": "full_bar"}),
    "WiFi": ("wifi", {"no": "no", "free": "free", "paid": "paid"}),
    "NoiseLevel": ("noise", {"quiet": "quiet", "average": "average", "loud": "loud", "very_loud": "very_loud"}),
    "RestaurantsAttire": ("attire", {"casual": "casual", "dressy": "dressy", "formal": "formal"}),
}
DICT_ATTRS = {
    "Ambience": ("ambience", ["romantic", "intimate", "classy", "hipster", "divey", "touristy", "trendy",
                              "upscale", "casual"]),
    "GoodForMeal": ("meal", ["breakfast", "brunch", "lunch", "dinner", "latenight", "dessert"]),
    "BusinessParking": ("parking", ["garage", "street", "validated", "lot", "valet"]),
}
NOISE_ORDER = {"quiet": 0, "average": 1, "loud": 2, "very_loud": 3}


def parse_literal(raw: Any) -> Any:
    """Decode one raw attribute string into a Python value (None = unknown)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if s in ("", "None"):
        return None
    try:
        val = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        val = s
    if isinstance(val, str):
        val = val.strip().strip("'").lower()
        return val or None
    return val


def parse_attributes(attrs: dict | None) -> dict[str, Any]:
    """Normalise a raw ``attributes`` struct into flat, typed columns."""
    attrs = attrs or {}
    out: dict[str, Any] = {}
    for raw_key, col in BOOL_ATTRS.items():
        v = parse_literal(attrs.get(raw_key))
        out[col] = v if isinstance(v, bool) else None
    for raw_key, (col, allowed) in ENUM_ATTRS.items():
        v = parse_literal(attrs.get(raw_key))
        out[col] = allowed.get(v) if isinstance(v, str) else None
    for raw_key, (prefix, keys) in DICT_ATTRS.items():
        v = parse_literal(attrs.get(raw_key))
        d = v if isinstance(v, dict) else {}
        for k in keys:
            x = d.get(k)
            out[f"{prefix}_{k}"] = x if isinstance(x, bool) else None
    price = parse_literal(attrs.get("RestaurantsPriceRange2"))
    try:
        price = int(price) if price is not None else None
    except (TypeError, ValueError):
        price = None
    out["price"] = price if price in (1, 2, 3, 4) else None
    return out


# --------------------------------------------------------------------------- hours

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MINUTES_PER_DAY = 24 * 60


def parse_interval(raw: str | None) -> tuple[int, int] | None:
    """``"17:0-2:0"`` -> ``(1020, 1560)`` minutes from the day's midnight; overnight ends exceed 1440.

    ``"0:0-0:0"`` is ambiguous in Yelp (24h or closed) and is treated as unknown.
    """
    if not raw or not isinstance(raw, str):
        return None
    try:
        a, b = raw.split("-")
        sh, sm = (int(x) for x in a.split(":"))
        eh, em = (int(x) for x in b.split(":"))
    except ValueError:
        return None
    start, end = sh * 60 + sm, eh * 60 + em
    if start == 0 and end == 0:
        return None
    if end <= start:  # closes after midnight (includes "17:0-0:0")
        end += MINUTES_PER_DAY
    return start, end


CLOSED: list = []  # a weekday absent from ``hours`` means closed that day


def parse_hours(hours: dict | None) -> list | None:
    """Return 7 entries (Mon..Sun): ``[start, end]``, ``[]`` (closed) or ``None`` (unknown).

    Returns None when the restaurant has no hours at all.
    """
    if not hours or all(hours.get(d) is None for d in DAYS):
        return None
    out = []
    for d in DAYS:
        raw = hours.get(d)
        if raw is None:
            out.append(CLOSED)
        else:
            iv = parse_interval(raw)
            out.append(list(iv) if iv else None)
    return out


def is_open_at(intervals: list | None, weekday: int, minute: int) -> bool | None:
    """Open-status at local ``weekday`` (0=Mon) and ``minute`` of day; None when unknown."""
    if intervals is None:
        return None
    yesterday = intervals[(weekday - 1) % 7]
    if yesterday and yesterday[1] > MINUTES_PER_DAY and minute < yesterday[1] - MINUTES_PER_DAY:
        return True
    today = intervals[weekday]
    if today is None:
        return None
    return bool(today) and today[0] <= minute < today[1]


# --------------------------------------------------------------------------- location

ZIP3_STATES = ((70, 89, "NJ"), (150, 196, "PA"), (197, 199, "DE"))  # USPS ZIP prefixes of the metro's states


def state_from_zip(postal_code: str | None) -> str | None:
    """State implied by a ZIP code (``"08054"`` -> ``"NJ"``); None when malformed or outside PA/NJ/DE.

    The raw ``state`` field has typos (a Mount Laurel, NJ restaurant is listed as NV), the ZIP code does not.
    """
    if not isinstance(postal_code, str) or len(postal_code) != 5 or not postal_code.isdigit():
        return None
    z3 = int(postal_code[:3])
    return next((s for lo, hi, s in ZIP3_STATES if lo <= z3 <= hi), None)
