from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

MAX_VAL_PROMPTS = 4096
AspectRatio = Literal["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "5:4", "4:5"]


class ValPromptItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(default="", max_length=120)
    prompt_text: str = Field(min_length=1, max_length=4000)
    use_trigger: StrictBool = False
    aspect_ratio: AspectRatio = "auto"
    seed: int = Field(default=42, ge=0, le=2**63 - 1)


ValPromptName = Annotated[str, Field(min_length=1, max_length=120)]
ValPromptDescription = Annotated[str, Field(max_length=500)]
ValPromptItems = Annotated[list[ValPromptItemInput], Field(min_length=1, max_length=MAX_VAL_PROMPTS)]


class ValPromptSetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ValPromptName
    description: ValPromptDescription = ""
    items: ValPromptItems


class ValPromptItemPatch(BaseModel):
    """Only omitted IDs create rows. Never convert an invalid update into an append."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str | None = Field(default=None, min_length=1, max_length=128)
    label: str | None = Field(default=None, max_length=120)
    prompt_text: str | None = Field(default=None, min_length=1, max_length=4000)
    use_trigger: StrictBool | None = None
    aspect_ratio: AspectRatio | None = None
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)

    @field_validator("seed", mode="before")
    @classmethod
    def integer_seed(cls, value):
        if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()):
            return value
        raise ValueError("seed 必须为非负整数")

    @model_validator(mode="after")
    def validate_change(self):
        if any(getattr(self, k) is None for k in self.model_fields_set):
            raise ValueError("条目字段不能为 null，未修改的字段请省略")
        if self.id is None and self.prompt_text is None:
            raise ValueError("新增条目必须填写验证词")
        if not self.model_fields_set - {"id"}:
            raise ValueError("请提供要修改的条目字段")
        return self


ValPromptChanges = Annotated[list[ValPromptItemPatch], Field(min_length=1, max_length=MAX_VAL_PROMPTS)]


class ValPromptItemsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: ValPromptChanges
    revision: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
