from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ..schemas.common import RecordId
from ..schemas.mcp_keys import (
    CreatedKey,
    CreateKey,
    KeyInfo,
    KeyList,
    KeySecret,
    UpdateKey,
)
from ..services.mcp_keys import McpKeyService
from .dependencies import AppSettings, CredentialRoute, require_auth

router = APIRouter(
    prefix="/mcp-keys", tags=["mcp-keys"], dependencies=[Depends(require_auth)], route_class=CredentialRoute,
)


def get_keys(request: Request) -> McpKeyService:
    return request.app.state.mcp_keys


Keys = Annotated[McpKeyService, Depends(get_keys)]


@router.get("")
def list_keys(request: Request, service: Keys, settings: AppSettings) -> KeyList:
    server = request.scope.get("server")
    port = server[1] if server and server[1] else 8000
    return KeyList(
        items=service.list(), public_origin=settings.mcp_public_origin,
        local_endpoint=f"http://127.0.0.1:{port}/mcp",
    )


@router.post("", status_code=201)
def create_key(body: CreateKey, service: Keys) -> CreatedKey:
    return CreatedKey(**service.create(body.name))


@router.post("/{key_id}/reveal")
def reveal_key(key_id: RecordId, service: Keys) -> KeySecret:
    return KeySecret(token=service.reveal(key_id))


@router.patch("/{key_id}")
def update_key(key_id: RecordId, body: UpdateKey, service: Keys) -> KeyInfo:
    return KeyInfo(**service.set_enabled(key_id, body.enabled))


@router.delete("/{key_id}")
def delete_key(key_id: RecordId, service: Keys) -> dict[str, bool]:
    service.delete(key_id)
    return {"deleted": True}
