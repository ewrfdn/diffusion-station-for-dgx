import hashlib
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

TemplateName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
TemplateDescription = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]
TemplateContent = Annotated[str, StringConstraints(min_length=1, max_length=50_000)]
PromptRole = Literal["system", "user"]
TemplateType = Literal["caption", "dpo"]


class PromptTemplateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: TemplateName
    template_type: TemplateType = "caption"
    description: TemplateDescription = ""
    role: PromptRole = "system"
    content: TemplateContent

    @field_validator("content")
    @classmethod
    def require_non_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("提示词内容不能为空")
        return value


class PromptTemplate(BaseModel):
    id: int
    name: str
    template_type: TemplateType = "caption"
    description: str
    role: PromptRole = "system"
    content: str
    task_count: int = 0
    created_at: datetime
    updated_at: datetime

    @property
    def revision(self) -> str:
        # Creating a task changes the count but not the template being reviewed.
        record = self.model_dump_json(exclude={"task_count"})
        return hashlib.sha256(record.encode()).hexdigest()
