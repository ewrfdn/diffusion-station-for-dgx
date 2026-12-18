from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints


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
