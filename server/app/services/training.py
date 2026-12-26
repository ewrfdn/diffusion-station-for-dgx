"""Coordinate the table services that share one training database and resource lock."""

import threading
from pathlib import Path

from ..migrations import initialize_schema
from ..models import TRAINING_MODELS
from ..models.base_model import DatabaseService
from .exported_datasets import ExportedDatasetService
from .feature_caches import FeatureCacheService
from .image_lru import ImageLRU
from .local_models import LocalModelDataService
from .lora_assets import LoraAssetDataService
from .lora_checkpoints import LoraCheckpointService
from .lora_samples import LoraSampleService
from .precache_jobs import PrecacheJobService
from .train_jobs import TrainJobService
from .train_metrics import TrainMetricService
from .trainer_images import TrainerImageService
from .training_callback_events import TrainingCallbackEventService
from .val_prompt_sets import ValPromptSetService


class TrainingService(DatabaseService):
    timeout = 30

    def __init__(
        self, db_path: Path, *, train_capacity: int = 200, eval_capacity: int = 200, train_work_root: Path | None = None,
    ) -> None:
        super().__init__(db_path)
        self.train_work_root = train_work_root
        self.train_sources = ImageLRU(train_capacity)
        self.eval_sources = ImageLRU(eval_capacity)
        self.candidate_sources = ImageLRU(eval_capacity)
        # The server holds a single process worker_lock. Protect resource checks
        # across Agent calls without holding a SQLite transaction over HTTP.
        self.resource_lock = threading.RLock()
        self.local_models = LocalModelDataService(self)
        self.trainer_images = TrainerImageService(self)
        self.exported_datasets = ExportedDatasetService(self)
        self.val_prompt_sets = ValPromptSetService(self)
        self.feature_caches = FeatureCacheService(self)
        self.precache_jobs = PrecacheJobService(self)
        self.train_jobs = TrainJobService(self)
        self.train_metrics = TrainMetricService(self)
        self.lora_checkpoints = LoraCheckpointService(self)
        self.lora_samples = LoraSampleService(self)
        self.lora_assets = LoraAssetDataService(self)
        self.training_callback_events = TrainingCallbackEventService(self)

    def initialize(self) -> None:
        initialize_schema(self.db_path, TRAINING_MODELS, timeout=self.timeout)
