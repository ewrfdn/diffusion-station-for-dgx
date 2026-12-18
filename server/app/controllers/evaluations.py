from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import evaluations as store
from ..services import evaluations
from .dependencies import AppSettings, TrainAgent, TrainingRepo, require_auth
from .images import get_image
from .training import _resolve_trainer_image

router = APIRouter(
    prefix="/loras/evaluations",
    tags=["evaluations"],
    dependencies=[Depends(require_auth)],
)


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lora_asset_id: str
    node_mode: Literal["auto", "single", "dual"] = "single"
    val_prompt_set_id: str
    val_cache_id: str | None = None
    weights: list[Annotated[float, Field(ge=0, le=1)]] = Field(min_length=1, max_length=8)
    width: int = Field(default=1920, ge=256, le=4096, multiple_of=32)
    height: int = Field(default=1088, ge=256, le=4096, multiple_of=32)
    inference_steps: Literal[6] = 6
    cfg_scale: float = Field(default=1.0, ge=1, le=1)
    trainer_image_id: str | None = None
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"

    @field_validator("weights")
    @classmethod
    def unique_weights(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("评测权重不能重复")
        return values


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fail", "unsure"] | None
    review_note: str = Field(default="", max_length=2000)


@router.post("", status_code=202)
def start_evaluation(
    body: EvaluationRequest,
    repo: TrainingRepo,
    agent: TrainAgent,
    settings: AppSettings,
):
    with repo.resource_lock:
        image = _resolve_trainer_image(repo, "diffsynth_studio", body.trainer_image_id)
        return evaluations.start(repo, agent, settings, body, image)


@router.get("")
def list_evaluations(
    repo: TrainingRepo,
    asset_id: str | None = None,
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    return store.list_runs(repo, asset_id, offset, limit)


@router.get("/samples/{sample_id}/image", response_class=Response, deprecated=True)
async def sample_image(sample_id: str, request: Request) -> Response:
    return await get_image(request, sample_id, "eval_sample")


@router.patch("/samples/{sample_id}")
def review_sample(sample_id: str, body: ReviewRequest, repo: TrainingRepo):
    return store.review(repo, sample_id, body.verdict, body.review_note)


@router.get("/{run_id}")
def get_evaluation(run_id: str, repo: TrainingRepo):
    return store.detail(repo, run_id)


@router.post("/{run_id}/cancel")
def cancel_evaluation(run_id: str, repo: TrainingRepo, agent: TrainAgent):
    return evaluations.cancel(repo, agent, run_id)


@router.post("/{run_id}/retry", status_code=202)
def retry_evaluation(run_id: str, repo: TrainingRepo, agent: TrainAgent, settings: AppSettings):
    return evaluations.retry(repo, agent, settings, run_id)


@router.delete("/{run_id}")
def delete_evaluation(run_id: str, repo: TrainingRepo, agent: TrainAgent, settings: AppSettings):
    return evaluations.remove(repo, agent, settings, run_id)
