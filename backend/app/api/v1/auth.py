"""Authentication and session lifecycle endpoints."""

import logging

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.deps import (
    check_auth_rate_limit,
    get_app_settings,
    get_auth_rate_limiter,
    get_current_user,
    require_csrf,
)
from app.core.config import Settings
from app.core.errors import AppError, build_error_response
from app.core.rate_limit import InMemoryRateLimiter, enforce_login_rate_limits
from app.db.session import get_db
from app.models.entities import User
from app.schemas.auth import (
    AuthSessionResponse,
    CurrentUserResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
)
from app.services.auth import (
    get_user_memberships,
    login_user,
    logout_user,
    register_user,
    rotate_refresh_token,
    to_user_summary,
)

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)


def _refresh_cookie_path(settings: Settings) -> str:
    return f"{settings.api_v1_prefix}/auth"


def _set_refresh_cookie(response: Response, raw_token: str, settings: Settings) -> None:
    response.set_cookie(
        key=settings.cookie_name,
        value=raw_token,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        path=_refresh_cookie_path(settings),
        domain=settings.cookie_domain,
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )


def _clear_refresh_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.cookie_name,
        path=_refresh_cookie_path(settings),
        domain=settings.cookie_domain,
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )


@router.post(
    "/register",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    dependencies=[Depends(check_auth_rate_limit("register"))],
)
def register(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> AuthSessionResponse:
    session_data, raw_refresh_token = register_user(db, payload, settings)
    _set_refresh_cookie(response, raw_refresh_token, settings)
    return session_data


@router.post(
    "/login",
    response_model=AuthSessionResponse,
    summary="Authenticate user and issue session tokens",
)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    limiter: InMemoryRateLimiter = Depends(get_auth_rate_limiter),
) -> AuthSessionResponse:
    enforce_login_rate_limits(
        request,
        email=payload.email,
        settings=settings,
        limiter=limiter,
    )
    session_data, raw_refresh_token = login_user(db, payload, settings)
    _set_refresh_cookie(response, raw_refresh_token, settings)
    return session_data


@router.post(
    "/refresh",
    response_model=AuthSessionResponse,
    summary="Rotate refresh token and issue a new access token",
    dependencies=[Depends(require_csrf), Depends(check_auth_rate_limit("refresh"))],
)
def refresh(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> AuthSessionResponse | JSONResponse:
    raw_refresh_token = request.cookies.get(settings.cookie_name)
    try:
        session_data, new_refresh_token = rotate_refresh_token(db, raw_refresh_token, settings)
    except AppError as exc:
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            logger.warning(
                "Application error handled",
                extra={
                    "code": exc.code,
                    "status_code": exc.status_code,
                    "path": request.url.path,
                    "request_id": getattr(request.state, "request_id", None),
                },
            )
            error_response = build_error_response(
                request,
                status_code=exc.status_code,
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
            _clear_refresh_cookie(error_response, settings)
            return error_response
        raise
    _set_refresh_cookie(response, new_refresh_token, settings)
    return session_data


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Revoke refresh token family and clear auth cookie",
    dependencies=[Depends(require_csrf), Depends(check_auth_rate_limit("logout"))],
)
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> LogoutResponse:
    raw_refresh_token = request.cookies.get(settings.cookie_name)
    logout_user(db, raw_refresh_token)
    _clear_refresh_cookie(response, settings)
    return LogoutResponse(logged_out=True)


@router.get(
    "/me",
    response_model=CurrentUserResponse,
    summary="Return the authenticated user and active memberships",
)
def me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CurrentUserResponse:
    memberships = get_user_memberships(db, current_user.id)
    return CurrentUserResponse(
        user=to_user_summary(current_user),
        organizations=memberships,
    )
