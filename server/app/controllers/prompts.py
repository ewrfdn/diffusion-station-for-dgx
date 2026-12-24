from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ..schemas.common import RecordId
from ..schemas.prompts import PromptTemplate, PromptTemplateInput, TemplateType
from ..services.prompt_templates import PromptTemplateService
from .dependencies import require_auth

router = APIRouter(
    prefix="/prompt-templates",
    tags=["prompt-templates"],
    dependencies=[Depends(require_auth)],
)


def get_prompts(request: Request) -> PromptTemplateService:
    return request.app.state.prompts


Prompts = Annotated[PromptTemplateService, Depends(get_prompts)]


@router.get("")
def list_templates(service: Prompts, template_type: TemplateType | None = None) -> list[PromptTemplate]:
    return service.list(template_type=template_type)


@router.get("/{template_id}")
def get_template(template_id: RecordId, service: Prompts) -> PromptTemplate:
    return service.get(template_id)


@router.post("", status_code=201)
def create_template(body: PromptTemplateInput, service: Prompts) -> PromptTemplate:
    return service.create(body)


@router.put("/{template_id}")
def update_template(template_id: RecordId, body: PromptTemplateInput, service: Prompts) -> PromptTemplate:
    return service.update(template_id, body)


@router.delete("/{template_id}")
def delete_template(template_id: RecordId, service: Prompts) -> dict[str, bool]:
    service.delete(template_id)
    return {"deleted": True}
