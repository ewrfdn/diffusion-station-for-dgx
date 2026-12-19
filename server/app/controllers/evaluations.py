from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, Response

from ..schemas.evaluations import (
    EvaluationCheckpoints,
    EvaluationRequest,
    ReviewRequest,
)
from ..services import evaluations, lora_eval_samples
from ..services import lora_eval_runs as store
from .dependencies import AppSettings, TrainAgent, Training, require_auth
from .images import get_image
from .training import _resolve_trainer_image

router = APIRouter(
    prefix="/loras/evaluations",
    tags=["evaluations"],
    dependencies=[Depends(require_auth)],
)


@router.post("", status_code=202)
def start_evaluation(
    body: EvaluationRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
):
    with training.resource_lock:
        image = _resolve_trainer_image(training, "diffsynth_studio", body.trainer_image_id)
        return evaluations.start(training, agent, settings, body, image)


@router.get("")
def list_evaluations(
    training: Training,
    asset_id: str | None = None,
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    return store.list_runs(training, asset_id, offset, limit)


@router.get("/checkpoints", response_model=EvaluationCheckpoints)
def list_evaluation_checkpoints(training: Training, settings: AppSettings):
    return {"items": training.lora_checkpoints.evaluation_sources(settings.train_work_root)}


@router.get("/samples/{sample_id}/image", response_class=Response, deprecated=True)
async def sample_image(sample_id: str, request: Request) -> Response:
    return await get_image(request, sample_id, "eval_sample")


@router.patch("/samples/{sample_id}")
def review_sample(sample_id: str, body: ReviewRequest, training: Training):
    return lora_eval_samples.review_many(training, [(sample_id, body)])[0]


@router.get("/{run_id}")
def get_evaluation(
    run_id: str,
    training: Training,
    min_score: int | None = Query(None, ge=0, le=100),
    max_score: int | None = Query(None, ge=0, le=100),
):
    return store.detail(training, run_id, min_score=min_score, max_score=max_score)


@router.post("/{run_id}/pause", status_code=202)
def pause_evaluation(run_id: str, training: Training, agent: TrainAgent):
    return evaluations.pause(training, agent, run_id)


@router.post("/{run_id}/resume", status_code=202)
def resume_evaluation(run_id: str, training: Training, agent: TrainAgent, settings: AppSettings):
    return evaluations.resume(training, agent, settings, run_id)


@router.post("/{run_id}/cancel")
def cancel_evaluation(run_id: str, training: Training, agent: TrainAgent):
    return evaluations.cancel(training, agent, run_id)


@router.post("/{run_id}/retry", status_code=202)
def retry_evaluation(run_id: str, training: Training, agent: TrainAgent, settings: AppSettings):
    return evaluations.retry(training, agent, settings, run_id)


@router.delete("/{run_id}")
def delete_evaluation(run_id: str, training: Training, agent: TrainAgent, settings: AppSettings):
    return evaluations.remove(training, agent, settings, run_id)
