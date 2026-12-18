from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from ..config import Settings
from ..services.dataset_export import DatasetExportService
from ..services.directories import DirectoryService
from ..services.local_models import LocalModelService
from ..services.lora_assets import LoraAssetService
from ..services.task_workflow import TaskService
from ..services.train_agent_client import TrainAgentClient
from ..services.training import TrainingService

SESSION_COOKIE = "image_labeling_token"


class CredentialRoute(APIRoute):
    """Keep credential responses out of caches and submitted values out of validation errors."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def handle_without_echoing_input(request: Request):
            try:
                response = await handle(request)
            except RequestValidationError as error:
                issues = [{"msg": issue["msg"]} for issue in error.errors()]
                raise HTTPException(422, issues) from None
            response.headers["Cache-Control"] = "no-store"
            return response

        return handle_without_echoing_input


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_directories(request: Request) -> DirectoryService:
    return request.app.state.directories


def get_tasks(request: Request) -> TaskService:
    return request.app.state.tasks


def get_training_service(request: Request) -> TrainingService:
    return request.app.state.training


def get_local_models(request: Request) -> LocalModelService:
    return request.app.state.local_models


def get_dataset_exporter(request: Request) -> DatasetExportService:
    return request.app.state.dataset_exporter


def get_lora_assets(request: Request) -> LoraAssetService:
    return request.app.state.lora_assets


def get_train_agent(request: Request) -> TrainAgentClient:
    return request.app.state.train_agent


AppSettings = Annotated[Settings, Depends(get_settings)]
Directories = Annotated[DirectoryService, Depends(get_directories)]
Tasks = Annotated[TaskService, Depends(get_tasks)]
Training = Annotated[TrainingService, Depends(get_training_service)]
LocalModels = Annotated[LocalModelService, Depends(get_local_models)]
DatasetExporter = Annotated[DatasetExportService, Depends(get_dataset_exporter)]
LoraAssets = Annotated[LoraAssetService, Depends(get_lora_assets)]
TrainAgent = Annotated[TrainAgentClient, Depends(get_train_agent)]


def secret_matches(value: str, secret: str) -> bool:
    return compare_digest(value.encode("utf-8", errors="surrogatepass"), secret.encode("utf-8", errors="surrogatepass"))


def require_auth(request: Request, settings: AppSettings) -> None:
    authorization = request.headers.get("Authorization", "")
    scheme, _, value = authorization.partition(" ")
    token = value if scheme.lower() == "bearer" else request.cookies.get(SESSION_COOKIE, "")
    if not secret_matches(token, settings.token):
        raise HTTPException(401, "请先登录", headers={"WWW-Authenticate": "Bearer"})


def require_internal_training_auth(request: Request, settings: AppSettings) -> None:
    authorization = request.headers.get("Authorization", "")
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() != "bearer" or not secret_matches(value, settings.effective_train_agent_token):
        raise HTTPException(401, "Invalid internal training callback token", headers={"WWW-Authenticate": "Bearer"})
