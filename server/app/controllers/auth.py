from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..schemas.auth import AuthState, LoginRequest
from ..services.login_limits import LoginLimitService
from .dependencies import (
    SESSION_COOKIE,
    AppSettings,
    CredentialRoute,
    require_auth,
    secret_matches,
)

router = APIRouter(prefix="/auth", tags=["auth"], route_class=CredentialRoute)
# The password-only login always identifies the workbench's single administrator.
ADMIN_ACCOUNT_ID = "admin"


@router.post("/login")
def login(body: LoginRequest, request: Request, response: Response, settings: AppSettings) -> AuthState:
    limits: LoginLimitService = request.app.state.login_limits
    result = limits.verify(ADMIN_ACCOUNT_ID, lambda: secret_matches(body.password, settings.password))
    if result.retry_after:
        raise HTTPException(
            429, "登录尝试过于频繁，请稍后再试",
            headers={"Retry-After": str(result.retry_after), "Cache-Control": "no-store"},
        )
    if not result.authenticated:
        raise HTTPException(401, "密码错误", headers={"Cache-Control": "no-store"})
    response.set_cookie(SESSION_COOKIE, settings.token, httponly=True, secure=settings.cookie_secure, samesite="lax")
    return AuthState(authenticated=True)


@router.get("/me", dependencies=[Depends(require_auth)])
def me() -> AuthState:
    return AuthState(authenticated=True)


@router.post("/logout")
def logout(response: Response, settings: AppSettings) -> AuthState:
    response.delete_cookie(SESSION_COOKIE, httponly=True, secure=settings.cookie_secure, samesite="lax")
    return AuthState(authenticated=False)
