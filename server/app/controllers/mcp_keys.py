from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Request
from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints

from ..models.mcp_keys import McpKeyRepository
from .dependencies import AppSettings, CredentialRoute, require_auth


router = APIRouter(
    prefix="/mcp-keys", tags=["mcp-keys"], dependencies=[Depends(require_auth)], route_class=CredentialRoute,
)


def get_keys(request: Request) -> McpKeyRepository:
    return request.app.state.mcp_keys


Keys = Annotated[McpKeyRepository, Depends(get_keys)]
KeyId = Annotated[int, Path(gt=0, le=2**53 - 1)]


class CreateKey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class UpdateKey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class KeyInfo(BaseModel):
    id: int
    name: str
    source: Literal["managed", "env"]
    masked_key: str
    enabled: bool
    created_at: str
    last_used_at: str | None


class KeyList(BaseModel):
    items: list[KeyInfo]
    public_origin: str
    local_endpoint: str


class KeySecret(BaseModel):
    token: str


class CreatedKey(KeyInfo, KeySecret):
    pass


@router.get("")
def list_keys(request: Request, repository: Keys, settings: AppSettings) -> KeyList:
    server = request.scope.get("server")
    port = server[1] if server and server[1] else 8000
    return KeyList(
        items=repository.list(), public_origin=settings.mcp_public_origin,
        local_endpoint=f"http://127.0.0.1:{port}/mcp",
    )


@router.post("", status_code=201)
def create_key(body: CreateKey, repository: Keys) -> CreatedKey:
    return CreatedKey(**repository.create(body.name))


@router.post("/{key_id}/reveal")
def reveal_key(key_id: KeyId, repository: Keys) -> KeySecret:
    return KeySecret(token=repository.reveal(key_id))


@router.patch("/{key_id}")
def update_key(key_id: KeyId, body: UpdateKey, repository: Keys) -> KeyInfo:
    return KeyInfo(**repository.set_enabled(key_id, body.enabled))


@router.delete("/{key_id}")
def delete_key(key_id: KeyId, repository: Keys) -> dict[str, bool]:
    repository.delete(key_id)
    return {"deleted": True}
