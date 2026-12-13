from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .dependencies import AppSettings, SESSION_COOKIE, require_auth, secret_matches


router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: Annotated[str, Field(min_length=1)]


class AuthState(BaseModel):
    authenticated: bool


@router.post("/login")
def login(body: LoginRequest, response: Response, settings: AppSettings) -> AuthState:
    if not secret_matches(body.password, settings.password):
        raise HTTPException(401, "密码错误")
    response.set_cookie(SESSION_COOKIE, settings.token, httponly=True, secure=settings.cookie_secure, samesite="lax")
    response.headers["Cache-Control"] = "no-store"
    return AuthState(authenticated=True)


@router.get("/me", dependencies=[Depends(require_auth)])
def me(response: Response) -> AuthState:
    response.headers["Cache-Control"] = "no-store"
    return AuthState(authenticated=True)


@router.post("/logout")
def logout(response: Response, settings: AppSettings) -> AuthState:
    response.delete_cookie(SESSION_COOKIE, httponly=True, secure=settings.cookie_secure, samesite="lax")
    response.headers["Cache-Control"] = "no-store"
    return AuthState(authenticated=False)
