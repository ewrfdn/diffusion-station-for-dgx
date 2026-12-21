from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..models import (
    ContainerLaunchSpec,
    PrecacheJobSpec,
    TrainingImageInfo,
    TrainJobSpec,
)
from .dataset_views import DatasetViewResult
from .model_schema import ModelProfile


@dataclass(frozen=True)
class BackendCapabilities:
    supports_multi_node: bool
    supports_sharded_precache: bool
    supports_mid_train_validation: bool
    supports_webdataset_tar: bool
    distributed_launcher: str  # "accelerate" | "deepspeed" | "none"


@dataclass(frozen=True)
class PrecacheContext:
    job: PrecacheJobSpec
    model: ModelProfile
    config: AgentConfig
    run_token: str
    world_size: int
    job_output_dir: Path
    cache_dir: Path
    shard_plan: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrainJobContext:
    job: TrainJobSpec
    model: ModelProfile
    config: AgentConfig
    run_token: str
    job_output_dir: Path
    init_lora_container_path: str | None = None
    training_adapter_container_path: str | None = None
    resume_state_container_dir: str | None = None
    preference_index_sha256: str | None = None


@dataclass(frozen=True)
class ArtifactSnapshot:
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    latest_resume_state: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)


class BackendValidationError(ValueError):
    """Raised when a job spec contains unsupported or invalid backend options."""


class NotSupportedError(RuntimeError):
    """Raised when a backend does not support an optional capability."""


class TrainerBackend(ABC):
    id: str
    display_name: str
    capabilities: BackendCapabilities
    default_docker_image: str

    @abstractmethod
    def validate_precache(self, job: PrecacheJobSpec, model: ModelProfile) -> None:
        """Validate a precache job (train_feature or val_prompt); raise BackendValidationError on invalid params."""

    def micro_batch_sizes(self, model: ModelProfile, image: TrainingImageInfo | None) -> list[int]:
        """Image-dependent training capability. Unknown combinations retain the single-image path."""
        return [1]

    @abstractmethod
    def validate_train(self, job: TrainJobSpec, model: ModelProfile, image: TrainingImageInfo | None = None) -> None:
        """Validate a pure DiT train job; reject any unsupported params strictly."""

    @abstractmethod
    def prepare_dataset_view(
        self, dataset_dir: Path, model: ModelProfile, num_shards: int
    ) -> DatasetViewResult:
        """Plan deterministic backend shards without extracting images on the host."""

    @abstractmethod
    def compute_cache_key(self, job: PrecacheJobSpec, model: ModelProfile) -> str:
        """Compute the cache identity using its versioned encoding contract."""

    @abstractmethod
    def build_train_precache_container(
        self, ctx: PrecacheContext, node_rank: int
    ) -> ContainerLaunchSpec:
        """Build container launch spec for train_feature sharded precache (P_ENCODING)."""

    @abstractmethod
    def build_val_precache_container(
        self, ctx: PrecacheContext
    ) -> ContainerLaunchSpec:
        """Build Master-only container launch spec for val_prompt precache (P_VAL_ENCODING)."""

    @abstractmethod
    def build_train_container(
        self, ctx: TrainJobContext, node_rank: int, world_size: int
    ) -> ContainerLaunchSpec:
        """Build pure DiT training container launch spec (T_TRAINING) and write run_spec.json."""

    @abstractmethod
    def collect_artifacts(self, job_output_dir: Path) -> ArtifactSnapshot:
        """Read standard Container Runtime Contract v1 artifacts from job_output_dir."""

    def options_schema(self) -> dict[str, Any]:
        return {}

    def to_discovery_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "capabilities": {
                "supports_multi_node": self.capabilities.supports_multi_node,
                "supports_sharded_precache": self.capabilities.supports_sharded_precache,
                "supports_mid_train_validation": self.capabilities.supports_mid_train_validation,
                "supports_webdataset_tar": self.capabilities.supports_webdataset_tar,
                "distributed_launcher": self.capabilities.distributed_launcher,
            },
            "default_docker_image": self.default_docker_image,
            "options_schema": self.options_schema(),
        }
