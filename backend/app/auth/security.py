"""Password hashing (salted scrypt) and JWT creation/verification utilities."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Tuple

import jwt

from app.core.config import get_jwt_secret_key, settings

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 64


class AuthenticationError(ValueError):
    """Raised when credentials or JWT tokens fail validation."""


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted hashlib.scrypt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        scheme, n_str, r_str, p_str, salt_hex, digest_hex = stored_hash.split("$", 5)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def create_access_token(
    user_id: str,
    email: str,
    expires_minutes: int | None = None,
) -> Tuple[str, str, int]:
    """Mint a signed HS256 JWT access token returning (token, jti, exp_timestamp)."""
    now = datetime.now(timezone.utc)
    ttl_min = expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    exp_dt = now + timedelta(minutes=max(1, ttl_min))
    exp_ts = int(exp_dt.timestamp())
    jti = uuid.uuid4().hex
    payload = {
        "sub": user_id,
        "email": email,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": exp_ts,
    }
    token = jwt.encode(payload, get_jwt_secret_key(), algorithm=settings.jwt_algorithm)
    return token, jti, exp_ts


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and verify a signed JWT access token."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret_key(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "jti", "exp"]},
        )
        return dict(payload)
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Authentication token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token.") from exc
