from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request

from ..models.captions import CaptionRepository, LlmCallExplorer
from .dependencies import require_auth


router = APIRouter(
    prefix="/llm-calls",
    tags=["llm-calls"],
    dependencies=[Depends(require_auth)],
)


def get_captions(request: Request) -> CaptionRepository:
    return request.app.state.captions


Captions = Annotated[CaptionRepository, Depends(get_captions)]


@router.get("", response_model=LlmCallExplorer)
def explore_llm_calls(
    repository: Captions,
    task_id: str | None = None,
    status: Literal["succeeded", "failed"] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> LlmCallExplorer:
    return repository.explore_calls(
        task_id=task_id or None,
        status=status,
        offset=offset,
        limit=limit,
    )
