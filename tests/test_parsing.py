from recsys.data.parsing import (
    is_open_at,
    parse_attributes,
    parse_hours,
    parse_interval,
    parse_literal,
    state_from_zip,
)


def test_state_from_zip():
    assert state_from_zip("08054") == "NJ"  # Mount Laurel, listed as NV in the raw data
    assert state_from_zip("19103") == "PA"
    assert state_from_zip("19801") == "DE"
    assert state_from_zip("10001") is None  # outside the metro's states
    assert state_from_zip("") is None
    assert state_from_zip(None) is None


def test_parse_literal_variants():
    assert parse_literal("True") is True
    assert parse_literal("u'free'") == "free"
    assert parse_literal("'Full_Bar'") == "full_bar"
    assert parse_literal("None") is None
    assert parse_literal(None) is None
    assert parse_literal("{'romantic': False, 'casual': True}") == {"romantic": False, "casual": True}


def test_parse_attributes_unknown_is_none_not_false():
    a = parse_attributes({"OutdoorSeating": None, "RestaurantsPriceRange2": "2", "Alcohol": "u'none'",
                          "Ambience": "{'romantic': True, 'casual': None}"})
    assert a["outdoor_seating"] is None
    assert a["price"] == 2
    assert a["alcohol"] == "none"
    assert a["ambience_romantic"] is True
    assert a["ambience_casual"] is None


def test_parse_interval_overnight_and_unknown():
    assert parse_interval("11:0-22:0") == (660, 1320)
    assert parse_interval("17:0-2:0") == (1020, 1560)
    assert parse_interval("17:0-0:0") == (1020, 1440)
    assert parse_interval("0:0-0:0") is None


def test_is_open_at_handles_overnight_closed_and_unknown():
    h = parse_hours({"Monday": "17:0-2:0", "Tuesday": "0:0-0:0"})
    assert is_open_at(h, 0, 18 * 60) is True  # Monday 18:00
    assert is_open_at(h, 1, 60) is True  # Tuesday 01:00, spill-over from Monday
    assert is_open_at(h, 1, 12 * 60) is None  # Tuesday hours ambiguous
    assert is_open_at(h, 2, 12 * 60) is False  # Wednesday absent = closed
    assert is_open_at(None, 0, 0) is None
