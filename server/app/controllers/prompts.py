from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request

from ..models.prompts import PromptTemplate, PromptTemplateInput, PromptTemplateRepository
from .dependencies import require_auth


router = APIRouter(
    prefix="/prompt-templates",
    tags=["prompt-templates"],
    dependencies=[Depends(require_auth)],
)


def get_prompts(request: Request) -> PromptTemplateRepository:
    return request.app.state.prompts


Prompts = Annotated[PromptTemplateRepository, Depends(get_prompts)]
RecordId = Annotated[int, Path(gt=0, le=2**53 - 1)]


@router.get("")
def list_templates(repository: Prompts) -> list[PromptTemplate]:
    return repository.list()


@router.get("/{template_id}")
def get_template(template_id: RecordId, repository: Prompts) -> PromptTemplate:
    return repository.get(template_id)


@router.post("", status_code=201)
def create_template(body: PromptTemplateInput, repository: Prompts) -> PromptTemplate:
    return repository.create(body)


@router.put("/{template_id}")
def update_template(template_id: RecordId, body: PromptTemplateInput, repository: Prompts) -> PromptTemplate:
    return repository.update(template_id, body)


@router.delete("/{template_id}")
def delete_template(template_id: RecordId, repository: Prompts) -> dict[str, bool]:
    repository.delete(template_id)
    return {"deleted": True}
