from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class ValPromptItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(default="", max_length=120)
    prompt_text: str = Field(min_length=1, max_length=4000)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)


ValPromptName = Annotated[str, Field(min_length=1, max_length=120)]
ValPromptDescription = Annotated[str, Field(max_length=500)]
ValPromptItems = Annotated[list[ValPromptItemInput], Field(min_length=1, max_length=24)]


class ValPromptSetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ValPromptName
    description: ValPromptDescription = ""
    items: ValPromptItems
