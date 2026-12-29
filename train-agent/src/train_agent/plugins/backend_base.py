from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..models import (
    ContainerLaunchSpec,
    EvalJobSpec,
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
    # Trusted host-side registrations. Descriptive TOML cannot install a runner.
    implemented_profiles: frozenset[str] = frozenset()
    legacy_profile: str | None = None

    def validate_task(self, model: ModelProfile, task: str) -> None:
        if model.id not in self.implemented_profiles or self.id not in model.compatible_backends:
            raise BackendValidationError(f"No registered implementation for {self.id}/{model.id}")
        if task not in model.capabilities.tasks:
            raise BackendValidationError(f"{self.id}/{model.id} does not support {task}")

    def validate_image(self, model: ModelProfile, task: str, image: TrainingImageInfo) -> None:
        self.validate_task(model, task)
        if image.model_profiles is None and not image.profile_tasks and model.id == self.legacy_profile:
            return
        version, _, tasks = image.profile_tasks.get(model.id, "").partition(":")
        if (model.id not in (image.model_profiles or "").split(",")
                or version != "v1" or task not in tasks.split(",")):
            raise BackendValidationError(f"Image does not declare v1 support for {model.id}/{task}")

    def encoder_digest(self, model: ModelProfile, image: TrainingImageInfo) -> str:
        """An immutable image may declare reuse of a previous, identical prompt encoder."""
        if model.id == self.legacy_profile:
            return image.image_digest
        digest = image.profile_tasks.get(f"{model.id}.encoder_digest", image.image_digest)
        if (not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
                or digest != image.image_digest and digest not in model.compatible_encoder_digests):
            raise BackendValidationError(f"Invalid encoder_digest label for {model.id}")
        return digest

    def validate_eval(self, job: EvalJobSpec, model: ModelProfile) -> None:
        self.validate_task(model, job.type)
        caps = model.capabilities
        mult = model.architecture.resolution_multiple
        if (job.width % mult or job.height % mult
                or any(axis % mult for size in (job.prompt_sizes or {}).values() for axis in size)):
            raise BackendValidationError(f"Evaluation dimensions must be multiples of {mult} for {model.id}")
        self.validate_guidance(model, job.cfg_scale, job.negative_prompt)
        if caps.feature_version and (not job.val_cache_id.startswith("vc2_") or not job.model_revision_sha256):
            raise BackendValidationError(f"{model.id} requires versioned prompts and a registered model revision")
        for item in job.images:
            item.check_settings({"steps": job.inference_steps, "cfg_scale": job.cfg_scale,
                                 "negative_prompt": job.negative_prompt})
        if job.node_mode != "single" and not caps.parallel_generation:
            raise BackendValidationError(f"Parallel generation unavailable for {model.id}")

    def validate_guidance(self, model: ModelProfile, scale: float, negative: str | None) -> None:
        if not model.capabilities.accepts_cfg(scale):
            raise BackendValidationError(f"Unsupported cfg_scale for {model.id}: {scale}")
        if negative and (scale <= 1 or not model.capabilities.negative_prompt):
            raise BackendValidationError("negative_prompt requires a supporting model and cfg_scale > 1")

    def supports_flow_dpo(self, model: ModelProfile, image: TrainingImageInfo, *, masked: bool = False) -> bool:
        return False

    def validate_prompt_encoder(
        self, model: ModelProfile, encoder: dict[str, Any], *, cache_schema: str | None = None
    ) -> None:
        # Early H3 v2 manifests predate explicit format versions. Do not infer them
        # for any new profile, or allow old entries to override an explicit version.
        expected = {
            "model_profile_id": model.id,
            "backend_id": self.id,
            "encoding_version": model.capabilities.encoding_version,
        }
        if cache_schema:
            expected["cache_schema_version"] = cache_schema
        for key, value in expected.items():
            if key not in encoder and model.id == self.legacy_profile:
                continue
            if encoder.get(key) != value:
                raise BackendValidationError(f"Validation encoder {key} does not match {model.id}")

    @abstractmethod
    def validate_precache(
        self, job: PrecacheJobSpec, model: ModelProfile, *, encoder_digest: str | None = None
    ) -> None:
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
