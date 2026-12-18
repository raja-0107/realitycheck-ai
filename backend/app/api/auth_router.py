"""Authentication API endpoints: register, login, profile, and logout."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.auth.dependencies import AuthenticatedUser, get_current_user, get_db_path_from_request
from app.auth.schemas import (
    AuthTokenResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    UserPublic,
)
from app.auth.security import create_access_token, hash_password, verify_password
from app.database.repository import (
    create_user,
    get_user_by_email,
    revoke_token,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register_user(payload: RegisterRequest, request: Request) -> AuthTokenResponse:
    """Create a new user account with salted scrypt password hashing and return JWT."""
    if payload.password != payload.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password and confirmation password do not match.",
        )

    db_path = get_db_path_from_request(request)
    existing = get_user_by_email(payload.email, db_path=db_path)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    user_id = f"usr_{uuid.uuid4().hex[:16]}"
    pw_hash = hash_password(payload.password)
    user = create_user(
        user_id=user_id,
        full_name=payload.full_name,
        email=payload.email,
        password_hash=pw_hash,
        db_path=db_path,
    )

    token, _jti, exp_ts = create_access_token(user_id=user["id"], email=user["email"])
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_at=exp_ts,
        user=UserPublic(**user),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login_user(payload: LoginRequest, request: Request) -> AuthTokenResponse:
    """Verify user credentials and issue a signed JWT bearer token."""
    db_path = get_db_path_from_request(request)
    user_row = get_user_by_email(payload.email, db_path=db_path)
    if user_row is None or not verify_password(payload.password, user_row["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email address or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token, _jti, exp_ts = create_access_token(
        user_id=user_row["id"],
        email=user_row["email"],
    )
    user_public = UserPublic(
        id=user_row["id"],
        full_name=user_row["full_name"],
        email=user_row["email"],
        created_at=user_row["created_at"],
    )
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_at=exp_ts,
        user=user_public,
    )


@router.get("/me", response_model=UserPublic)
def read_current_user(current_user: AuthenticatedUser = Depends(get_current_user)) -> UserPublic:
    """Return profile details for the authenticated user."""
    return UserPublic(
        id=current_user.id,
        full_name=current_user.full_name,
        email=current_user.email,
        created_at=current_user.created_at,
    )


@router.post("/logout", response_model=LogoutResponse)
def logout_user(
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> LogoutResponse:
    """Revoke the current JWT token identifier (jti) immediately in SQLite."""
    db_path = get_db_path_from_request(request)
    revoke_token(
        jti=current_user.token_jti,
        expires_at=current_user.token_exp,
        db_path=db_path,
    )
    return LogoutResponse(logged_out=True)
