"""Authenticated group browsing, append-only human/model review and whole-group deletion."""

from asyncio import to_thread
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, Query, Request, UploadFile

from ..llm import preference_review
from ..schemas.preferences import (
    AnnotationRequest,
    BatchReviewCreate,
    BatchReviewRequest,
    BatchReviewRetry,
    Id,
    ModelReviewRequest,
    RepairRequest,
    ScorePatch,
)
from ..services import (
    evaluations,
    preference_batches,
    preference_candidates,
    preference_groups,
    preference_repairs,
)
from ..utils.errors import ServiceError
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


@router.post("/{group_id}/scores")
async def update_scores(group_id: str, body: ScorePatch, request: Request, training: Training):
    return await preference_review.review(training, request.app.state.images, group_id, body)


@router.post("/{group_id}/repairs", status_code=201)
async def repair(
    group_id: str,
    training: Training,
    settings: AppSettings,
    file: UploadFile,
    prompt_item_id: Annotated[Id, Form()],
    source_candidate_id: Annotated[Id, Form()],
    request_id: Annotated[Id, Form()],
    expected_revision: Annotated[int, Form(ge=0, lt=2**63 - 1)],
    score: Annotated[float, Form(ge=0, le=100, allow_inf_nan=False)],
    evidence: Annotated[str | None, Form(max_length=2000)] = None,
):
    body = RepairRequest(
        prompt_item_id=prompt_item_id, source_candidate_id=source_candidate_id, request_id=request_id,
        expected_revision=expected_revision, score=score, evidence=evidence,
    )
    if file.size and file.size > preference_repairs.MAX_REPAIR_BYTES:
        raise ServiceError(413, "修复图不能超过 16 MiB")
    content = await file.read(preference_repairs.MAX_REPAIR_BYTES + 1)
    return await to_thread(preference_repairs.add_repair, training, settings, group_id, body, content)


@router.post("/{group_id}/model-review")
async def model_review(
    group_id: str,
    body: ModelReviewRequest,
    request: Request,
    training: Training,
    providers: Llm,
):
    if group_id in request.app.state.review_queue.deleting:
        raise ServiceError(409, "该素材组正在删除")
    return await preference_review.review(
        training, request.app.state.images, group_id, body, providers
    )


@router.get("/{group_id}/review-tasks")
def review_tasks(group_id: str, training: Training):
    return preference_batches.list_tasks(training, group_id)


@router.post("/{group_id}/review-tasks/preview")
def preview_batch(group_id: str, body: BatchReviewRequest, training: Training, providers: Llm):
    return preference_batches.preview(training, group_id, body, providers)


@router.post("/{group_id}/review-tasks", status_code=201)
async def create_batch(group_id: str, body: BatchReviewCreate, request: Request, training: Training, providers: Llm):
    if preference_review.single_review_active(training, group_id):
        raise ServiceError(409, "该素材组有单条评审正在进行，请稍后重试")
    task = await to_thread(preference_batches.create, training, group_id, body, providers)
    request.app.state.review_queue.wake.set()
    return task


@router.post("/{group_id}/review-tasks/{task_id}/{action}")
async def control_batch(
    group_id: str,
    task_id: str,
    action: Literal["pause", "resume", "retry", "cancel"],
    training: Training,
    request: Request,
    body: BatchReviewRetry | None = None,
):
    task = await to_thread(
        preference_batches.control, training, group_id, task_id, action,
        retry_unknown=body.retry_unknown if body else False,
    )
    request.app.state.review_queue.wake.set()
    return task


def _delete_group(
    group_id: str, training: Training, agent: TrainAgent, settings: AppSettings
):
    run_id = preference_groups.get_group(training, group_id)["run_id"]
    return evaluations.remove(training, agent, settings, run_id, group_id=group_id)


@router.delete("/{group_id}")
async def delete_group(group_id: str, request: Request, training: Training, agent: TrainAgent, settings: AppSettings):
    # A synchronous model review only acquires a durable task ID when the response arrives.
    if preference_review.single_review_active(training, group_id):
        raise ServiceError(409, "该素材组有单条评审正在进行，请稍后重试")
    deleting = request.app.state.review_queue.deleting
    if group_id in deleting:
        raise ServiceError(409, "该素材组正在删除")
    deleting.add(group_id)
    try:
        return await to_thread(_delete_group, group_id, training, agent, settings)
    finally:
        deleting.discard(group_id)
