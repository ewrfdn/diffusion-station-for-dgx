from asyncio import to_thread
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from .config import DEFAULT_OUTPUT_ROOT, PROJECT_ROOT, Settings
from .controllers import (
    auth,
    calls,
    directories,
    evaluations,
    generation,
    images,
    llm,
    loras,
    mcp_keys,
    prompts,
    tasks,
    training,
)
from .mcp_tools.server import McpEndpoint, mcp_lifespan
from .models.captions import CaptionRepository
from .models.llm import LlmRepository
from .models.mcp_keys import McpKeyRepository
from .models.migrations import run_migrations
from .models.prompts import PromptTemplateRepository
from .models.tasks import TaskRepository
from .models.training import TrainingRepository
from .services.dataset_export import DatasetExportService
from .services.directories import DirectoryService
from .services.errors import ServiceError
from .services.evaluations import reconcile
from .services.image_cache import ImageCacheService
from .services.local_models import LocalModelService
from .services.lora_assets import LoraAssetService
from .services.tasks import TaskService
from .services.train_agent_client import TrainAgentClient
from .services.worker import TaskWorker, worker_lock


class FrontendFiles(StaticFiles):
    async def get_response(self, path, scope):
        if path == "api" or path.startswith(("api/", "api\\")):
            raise HTTPException(404)
        return await super().get_response(path, scope)


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime_settings = settings if settings is not None else Settings.from_env()
        repository = TaskRepository(runtime_settings.db_path)
        llm_repository = LlmRepository(runtime_settings.db_path)
        key_repository = McpKeyRepository(runtime_settings.db_path, runtime_settings.mcp_api_key)
        prompt_repository = PromptTemplateRepository(runtime_settings.db_path)
        capacities = runtime_settings.image_cache
        caption_repository = CaptionRepository(
            runtime_settings.db_path, frame_capacity=capacities.frame, caption_capacity=capacities.caption
        )
        training_repository = TrainingRepository(
            runtime_settings.db_path, train_capacity=capacities.train_sample, eval_capacity=capacities.eval_sample
        )
        directory_service = DirectoryService(runtime_settings)
        local_model_service = LocalModelService(runtime_settings, training_repository)
        dataset_export_service = DatasetExportService(
            runtime_settings,
            training_repository,
            task_repo=repository,
            caption_repo=caption_repository,
        )
        lora_asset_service = LoraAssetService(runtime_settings, training_repository)
        train_agent_client = TrainAgentClient(runtime_settings)
        worker = TaskWorker(
            runtime_settings,
            repository,
            directory_service,
            llm_repository=llm_repository,
            caption_repository=caption_repository,
        )

        app.state.settings = runtime_settings
        app.state.directories = directory_service
        app.state.tasks = TaskService(
            repository,
            directory_service,
            prompts=prompt_repository,
            llm=llm_repository,
            captions=caption_repository,
            references_dir=runtime_settings.references_dir,
        )
        app.state.llm = llm_repository
        app.state.mcp_keys = key_repository
        app.state.prompts = prompt_repository
        app.state.captions = caption_repository
        app.state.images = ImageCacheService(
            caption_repository, training_repository, directory_service, runtime_settings
        )
        app.state.training = training_repository
        app.state.local_models = local_model_service
        app.state.dataset_exporter = dataset_export_service
        app.state.lora_assets = lora_asset_service
        app.state.train_agent = train_agent_client
        runtime_settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        if DEFAULT_OUTPUT_ROOT in runtime_settings.output_roots:
            DEFAULT_OUTPUT_ROOT.mkdir(exist_ok=True)

        with worker_lock(runtime_settings.db_path):
            run_migrations(runtime_settings.db_path)
            repository.initialize()
            repository.backfill_extracted_images(runtime_settings.output_roots)
            llm_repository.initialize()
            key_repository.initialize()
            prompt_repository.initialize()
            caption_repository.initialize()
            training_repository.initialize()
            lora_asset_service.restore_publication_markers()
            scheduler = worker.start()
            if scheduler is not None:
                scheduler.add_job(
                    lambda: reconcile(training_repository, app.state.train_agent, runtime_settings),
                    "interval", seconds=5, id="lora_evaluations", max_instances=1, coalesce=True,
                )
            try:
                async with mcp_lifespan(app):
                    yield
            finally:
                await to_thread(worker.shutdown, scheduler)

    app = FastAPI(title="图片标注工作台", version="0.1.0", lifespan=lifespan)
    app.add_route("/mcp", McpEndpoint(), include_in_schema=False)

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, error: ServiceError):
        return JSONResponse({"detail": str(error)}, status_code=error.status_code)

    @app.get("/api/health", include_in_schema=False)
    def health():
        return {"status": "ok"}

    for router in (
        auth.router,
        directories.router,
        directories.files_router,
        tasks.router,
        tasks.collections_router,
        images.router,
        images.generated_router,
        llm.router,
        mcp_keys.router,
        prompts.router,
        calls.router,
        training.router,
        training.internal_router,
        generation.router,
        loras.router,
        evaluations.router,
    ):
        app.include_router(router, prefix="/api")

    web_root = PROJECT_ROOT / "webui" / "dist"
    if (web_root / "index.html").is_file():
        app.mount("/", FrontendFiles(directory=web_root, html=True), name="webui")
    return app


app = create_app()
