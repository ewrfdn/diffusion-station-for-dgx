from typing import Literal

from pydantic import BaseModel, Field

DirectoryKind = Literal["input", "output"]
FileFilter = Literal["image", "safetensors"]


class DirectoryEntry(BaseModel):
    name: str
    path: str
    size: int | None = None


class DirectoryListing(BaseModel):
    path: str | None
    parent: str | None
    directories: list[DirectoryEntry]
    files: list[DirectoryEntry] = Field(default_factory=list)
