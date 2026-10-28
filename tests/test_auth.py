from backend.app.auth import hash_password, make_token, read_token, verify_password


def test_password_hash_roundtrip():
    h = hash_password("secret1")
    assert verify_password("secret1", h)
    assert not verify_password("secret2", h)
    assert hash_password("secret1") != h  # salted


def test_token_roundtrip_and_tampering():
    t = make_token(42)
    assert read_token(t) == 42
    payload, sig = t.split(".")
    assert read_token(payload + "." + sig[:-1] + ("A" if sig[-1] != "A" else "B")) is None
    assert read_token("garbage") is None
