"""Password hashing (PBKDF2-SHA256) and signed bearer tokens, using only the standard library."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .db import get_account, get_db

SECRET = os.environ.get("APP_SECRET", "dev-secret-change-me").encode()
TTL_SECONDS = 7 * 24 * 3600
ITERATIONS = 200_000
bearer = HTTPBearer(auto_error=False)


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), ITERATIONS).hex(),
                               digest)


def _sign(payload: bytes) -> str:
    return base64.urlsafe_b64encode(hmac.new(SECRET, payload, hashlib.sha256).digest()).decode().rstrip("=")


def make_token(account_id: int) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"sub": account_id, "exp": int(time.time()) + TTL_SECONDS})
                                       .encode()).decode().rstrip("=")
    return f"{payload}.{_sign(payload.encode())}"


def read_token(token: str) -> int | None:
    try:
        payload, sig = token.split(".")
        if not hmac.compare_digest(sig, _sign(payload.encode())):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return int(data["sub"]) if data["exp"] > time.time() else None
    except (ValueError, KeyError, TypeError):
        return None


def current_account(cred: HTTPAuthorizationCredentials | None = Depends(bearer),
                    db: sqlite3.Connection = Depends(get_db)) -> dict:
    """The logged-in account; every recommendation endpoint depends on it (401 otherwise)."""
    account_id = read_token(cred.credentials) if cred else None
    account = get_account(db, account_id=account_id) if account_id is not None else None
    if account is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Cần đăng nhập để xem gợi ý")
    return account
