"""Authenticated Master callbacks. No host paths are accepted over this interface."""

from fastapi import APIRouter, Depends

from ..schemas.generation import GenerationResult, ValidationRequest
from ..services.generation import commit_result
from ..services.generation_rounds import validation_decision
from .dependencies import AppSettings, Training, require_internal_training_auth

router = APIRouter(
    prefix="/internal",
    tags=["internal-generation"],
    dependencies=[Depends(require_internal_training_auth)],
)


@router.post("/training/validation-requests")
def validation_request(body: ValidationRequest, training: Training):
    return validation_decision(training, body)


@router.post("/training/validation-abandon")
def abandon_validation(body: ValidationRequest, training: Training):
    return validation_decision(training, body, abandon=True)


@router.post("/generation/results")
def generation_result(body: GenerationResult, training: Training, settings: AppSettings):
    return commit_result(training, settings.train_work_root, body)
