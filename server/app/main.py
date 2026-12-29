import logging
from asyncio import create_task, to_thread
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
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
    mcp_images,
    mcp_keys,
    preferences,
    prompts,
    tasks,
    training,
)
from .mcp_tools.server import McpEndpoint, mcp_lifespan
from .migrations import run_migrations
from .migrations.extraction_migration import backfill_extracted_images
from .migrations.image_backfill import backfill_images
from .services.caption_items import CaptionItemService
from .services.dataset_export import DatasetExportService
from .services.directories import DirectoryService
from .services.evaluations import reconcile
from .services.image_cache import ImageCacheService
from .services.image_gc_queue import collect_images
from .services.llm_providers import LlmProviderService
from .services.local_models import LocalModelService
from .services.login_limits import LoginLimitService
from .services.lora_assets import LoraAssetService
from .services.mcp_keys import McpKeyService
from .services.preference_batches import recover as recover_reviews
from .services.prompt_templates import PromptTemplateService
from .services.review_queue import ReviewQueue
from .services.rl_imports import cleanup as cleanup_rl_imports
from .services.task_workflow import TaskService
from .services.tasks import TaskDataService
from .services.train_agent_client import TrainAgentClient
from .services.training import TrainingService
from .services.worker import TaskWorker, worker_lock
from .utils.errors import ResultDataError, ServiceError


class FrontendFiles(StaticFiles):
    async def get_response(self, path, scope):
        if path == "api" or path.startswith(("api/", "api\\")):
            raise HTTPException(404)
        return await super().get_response(path, scope)


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime_settings = settings if settings is not None else Settings.from_env()
        task_data = TaskDataService(runtime_settings.db_path)
        login_limits = LoginLimitService(runtime_settings.db_path)
        llm_providers = LlmProviderService(runtime_settings.db_path)
        mcp_keys_service = McpKeyService(runtime_settings.db_path, runtime_settings.mcp_api_key)
        prompt_templates = PromptTemplateService(runtime_settings.db_path)
        capacities = runtime_settings.image_cache
        caption_items = CaptionItemService(
            runtime_settings.db_path, frame_capacity=capacities.frame, caption_capacity=capacities.caption
        )
        training = TrainingService(
            runtime_settings.db_path, train_capacity=capacities.train_sample, eval_capacity=capacities.eval_sample,
            train_work_root=runtime_settings.train_work_root,
        )
        directory_service = DirectoryService(runtime_settings)
        local_model_service = LocalModelService(runtime_settings, training)
        dataset_export_service = DatasetExportService(
            runtime_settings,
            training,
            task_data=task_data,
            caption_items=caption_items,
        )
        lora_asset_service = LoraAssetService(runtime_settings, training)
        train_agent_client = TrainAgentClient(runtime_settings)
        worker = TaskWorker(
            runtime_settings,
            task_data,
            directory_service,
            llm_providers=llm_providers,
            caption_items=caption_items,
        )

        app.state.settings = runtime_settings
        app.state.login_limits = login_limits
        app.state.directories = directory_service
        app.state.tasks = TaskService(
            task_data,
            directory_service,
            prompts=prompt_templates,
            llm=llm_providers,
            captions=caption_items,
            references_dir=runtime_settings.references_dir,
        )
        app.state.llm = llm_providers
        app.state.mcp_keys = mcp_keys_service
        app.state.prompts = prompt_templates
        app.state.captions = caption_items
        app.state.images = ImageCacheService(
            caption_items, training, directory_service, runtime_settings
        )
        app.state.training = training
        app.state.local_models = local_model_service
        app.state.dataset_exporter = dataset_export_service
        app.state.lora_assets = lora_asset_service
        app.state.train_agent = train_agent_client
        runtime_settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        if DEFAULT_OUTPUT_ROOT in runtime_settings.output_roots:
            DEFAULT_OUTPUT_ROOT.mkdir(exist_ok=True)

        with worker_lock(runtime_settings.db_path):
            run_migrations(runtime_settings.db_path)
            login_limits.initialize()
            task_data.initialize()
            backfill_extracted_images(runtime_settings.db_path, runtime_settings.output_roots)
            llm_providers.initialize()
            mcp_keys_service.initialize()
            prompt_templates.initialize()
            caption_items.initialize()
            training.initialize()
            # Old caption collections and generated IDs must exist first.
            app.state.image_backfill = backfill_images(runtime_settings)
            collect_images(runtime_settings.db_path)
            recover_reviews(training)
            lora_asset_service.restore_publication_markers()
            scheduler = worker.start()
            if scheduler is not None:
                scheduler.add_job(
                    cleanup_rl_imports, "interval", args=[dataset_export_service],
                    hours=1, id="rl_import_cleanup", max_instances=1, coalesce=True,
                )
                scheduler.add_job(
                    collect_images, "interval", args=[runtime_settings.db_path],
                    seconds=60, id="image_gc", max_instances=1, coalesce=True,
                )
                scheduler.add_job(
                    lambda: reconcile(training, app.state.train_agent, runtime_settings),
                    "interval", seconds=5, id="lora_evaluations", max_instances=1, coalesce=True,
                )
            reviews = app.state.review_queue = ReviewQueue(training, app.state.images, llm_providers)
            review_worker = create_task(reviews.run(), name="dpo-review-queue")
            try:
                async with mcp_lifespan(app):
                    yield
            finally:
                reviews.stop()
                try:
                    await review_worker
                finally:
                    await to_thread(worker.shutdown, scheduler)

    app = FastAPI(title="图片标注工作台", version="0.1.0", lifespan=lifespan)
    app.add_route("/mcp", McpEndpoint(), include_in_schema=False)
    app.include_router(mcp_images.router)
    logging.getLogger("uvicorn.access").addFilter(mcp_images.redact_image_query)

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, error: ServiceError):
        return JSONResponse({"detail": str(error)}, status_code=error.status_code)

    @app.exception_handler(ResultDataError)
    async def result_data_error_handler(request: Request, error: ResultDataError):
        return JSONResponse({"detail": "任务图片索引不完整或无法读取"}, status_code=409)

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
        preferences.router,
    ):
        app.include_router(router, prefix="/api")

    web_root = PROJECT_ROOT / "webui" / "dist"
    index = web_root / "index.html"
    if index.is_file():
        # Release archives can give different entry pages the same mtime and size.
        # Serve the small HTML document without StaticFiles' metadata-based validators.
        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        @app.api_route("/index.html", methods=["GET", "HEAD"], include_in_schema=False)
        def frontend_index() -> HTMLResponse:
            return HTMLResponse(index.read_bytes(), headers={"Cache-Control": "no-store"})

        app.mount("/", FrontendFiles(directory=web_root, html=True), name="webui")
    return app


app = create_app()
