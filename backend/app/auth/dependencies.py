"""FastAPI authentication dependencies and active token enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.security import AuthenticationError, decode_access_token
from app.database.repository import (
    ensure_default_workspace_user,
    get_user_by_id,
    is_token_revoked,
)

_BEARER_SCHEME = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Active workspace caller context."""

    id: str
    full_name: str
    email: str
    created_at: str
    token_jti: str
    token_exp: int


def get_db_path_from_request(request: Request) -> Optional[Path]:
    return getattr(request.app.state, "db_path", None)


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
) -> AuthenticatedUser:
    """Resolve the active workspace user directly without a login gate."""
    db_path = get_db_path_from_request(request)

    if credentials is None or not credentials.credentials:
        workspace = ensure_default_workspace_user(db_path=db_path)
        return AuthenticatedUser(
            id=workspace["id"],
            full_name=workspace["full_name"],
            email=workspace["email"],
            created_at=workspace["created_at"],
            token_jti="workspace",
            token_exp=0,
        )

    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication scheme.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = str(payload.get("sub") or "")
    jti = str(payload.get("jti") or "")
    exp = int(payload.get("exp") or 0)

    if not user_id or not jti or is_token_revoked(jti, db_path=db_path):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_id(user_id, db_path=db_path)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthenticatedUser(
        id=user["id"],
        full_name=user["full_name"],
        email=user["email"],
        created_at=user["created_at"],
        token_jti=jti,
        token_exp=exp,
    )
