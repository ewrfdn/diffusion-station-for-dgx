"""Authenticated group browsing, append-only human/model review and whole-group deletion."""

from fastapi import APIRouter, Depends, Query, Request

from ..llm import preference_review
from ..schemas.preferences import AnnotationRequest, ModelReviewRequest
from ..services import (
    evaluations,
    preference_candidates,
    preference_groups,
)
from .dependencies import AppSettings, TrainAgent, Training, require_auth
from .llm import Llm

router = APIRouter(
    prefix="/training/preference/groups",
    tags=["preferences"],
    dependencies=[Depends(require_auth)],
)


@router.get("")
def list_groups(
    training: Training,
    val_prompt_set_id: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
):
    return preference_groups.list_groups(training, val_prompt_set_id, offset, limit)


@router.get("/{group_id}")
def group(group_id: str, training: Training):
    return preference_groups.get_group(training, group_id)


@router.get("/{group_id}/candidates")
def candidates(
    group_id: str,
    training: Training,
    prompt_item_id: str | None = None,
    blind: bool = False,
):
    return preference_candidates.list_candidates(training, group_id, prompt_item_id, blind)


@router.post("/{group_id}/annotations")
async def annotate(
    group_id: str, body: AnnotationRequest, request: Request, training: Training
):
    return await preference_review.review(
        training, request.app.state.images, group_id, body
    )


@router.post("/{group_id}/model-review")
async def model_review(
    group_id: str,
    body: ModelReviewRequest,
    request: Request,
    training: Training,
    providers: Llm,
):
    return await preference_review.review(
        training, request.app.state.images, group_id, body, providers
    )


@router.delete("/{group_id}")
def delete_group(
    group_id: str, training: Training, agent: TrainAgent, settings: AppSettings
):
    run_id = preference_groups.get_group(training, group_id)["run_id"]
    return evaluations.remove(training, agent, settings, run_id, group_id=group_id)
