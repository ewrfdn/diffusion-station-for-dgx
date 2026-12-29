"""The portable JSON format has no database IDs or server-side paths."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from .val_prompts import (
    MAX_VAL_PROMPTS,
    AspectRatio,
    ValPromptDescription,
    ValPromptName,
)

MAX_INPUTS = 256
Mode = Literal["t2i", "edit", "reference"]
SeedText = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,18})$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CollectionInfo(StrictModel):
    name: ValPromptName
    description: ValPromptDescription = ""

    @field_validator("name")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("集合名称不能为空")
        return value.strip()


class Prompt(StrictModel):
    mode: Mode
    label: str = Field(default="", max_length=120)
    prompt_text: str = Field(pattern=r"\S", max_length=4000)
    use_trigger: bool = False
    seed: SeedText = "42"

    @field_validator("seed")
    @classmethod
    def valid_seed(cls, value: str) -> str:
        if int(value) >= 2**63:
            raise ValueError("seed 不能超过 9223372036854775807")
        return value


class ArchiveCase(Prompt):
    aspect_ratio: AspectRatio = "auto"
    schema_version: StrictInt = Field(ge=1, le=1)
    collection: CollectionInfo | None = None
    images: list[str] | None = Field(default=None, min_length=1, max_length=MAX_INPUTS)

    @model_validator(mode="after")
    def validate_images(self) -> Self:
        if "collection" in self.model_fields_set and self.collection is None:
            raise ValueError("collection 必须是对象")
        if self.mode != "t2i" and self.aspect_ratio != "auto":
            raise ValueError("只有文生图验证词可指定画面比例")
        if self.mode == "t2i" and "images" in self.model_fields_set:
            raise ValueError("T2I 条目不能包含 images")
        if self.mode != "t2i" and not self.images:
            raise ValueError("图像条目必须提供 images")
        if self.mode == "edit" and len(self.images) != 1:
            raise ValueError("图片编辑只允许一张源图")
        return self


class Uploaded(StrictModel):
    upload: int = Field(ge=0)


class Pinned(StrictModel):
    image_id: int = Field(gt=0, le=2**63 - 1)


class ImageCase(Prompt):
    id: str | None = Field(default=None, min_length=1, max_length=128)
    mode: Literal["edit", "reference"]
    images: list[Uploaded | Pinned] = Field(min_length=1, max_length=MAX_INPUTS)

    @model_validator(mode="after")
    def validate_images(self) -> Self:
        if self.mode == "edit" and len(self.images) != 1:
            raise ValueError("图片编辑只允许一张源图")
        return self


class ImageCollection(CollectionInfo):
    items: list[ImageCase] = Field(min_length=1, max_length=MAX_VAL_PROMPTS)
    revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    source_set_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_copy(self) -> Self:
        if bool(self.source_set_id) != bool(self.source_revision):
            raise ValueError("另存图像集合需同时提供源集合 ID 和版本")
        if self.source_set_id and self.revision:
            raise ValueError("另存图像集合请使用新建接口")
        return self
