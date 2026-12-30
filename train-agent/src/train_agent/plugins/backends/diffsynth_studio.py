from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ...checkpoints import checkpoint_mounts
from ...generation_inputs import generation_mounts, runtime_script
from ...models import (
    ContainerLaunchSpec,
    EvalJobSpec,
    PrecacheJobSpec,
    TrainingImageInfo,
    TrainJobSpec,
)
from ..backend_base import (
    ArtifactSnapshot,
    BackendCapabilities,
    BackendValidationError,
    PrecacheContext,
    TrainerBackend,
    TrainJobContext,
)
from ..dataset_views import DatasetViewResult, build_diffsynth_sharded_csv_view
from ..model_schema import ModelProfile
from .eval_runner import MOSS_PROFILE, QWEN_PROFILE, evaluation_adapter
from .val_cache import manifest_key

SUPPORTED_SCHEDULERS = frozenset({"cosine", "constant_with_warmup", "constant"})
SUPPORTED_OPTIMIZERS = frozenset({"adamw8bit", "adamw"})
SUPPORTED_TIMESTEP_WEIGHTINGS = frozenset({"pdd_balanced", "uniform", "bell", "detail_focus", "model_default"})


def runtime_environment(profile_id: str) -> dict[str, str]:
    # The pinned MOSS encoder uses the Transformers 5.25 Qwen3.5 RoPE API.
    # Select its isolated install before Python or Accelerate imports transformers.
    if profile_id == MOSS_PROFILE:
        return {
            "PYTHONPATH": "/opt/moss_transformers:/opt/h3_runner:/opt/DiffSynth-Studio",
            "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        }
    return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_metadata(ctx: PrecacheContext) -> dict[str, Any]:
    job = ctx.job
    return {
        "backend_id": job.backend_id,
        "model_profile_id": ctx.model.id,
        "image_digest": job.trainer_image.expected_digest,
        "checkpoint_format": ctx.model.capabilities.checkpoint_format,
        "model_revision_sha256": job.model_revision_sha256,
        "cache_schema_version": job.cache_schema_version,
    }


class DiffSynthStudioBackend(TrainerBackend):
    id = "diffsynth_studio"
    implemented_profiles = frozenset({"minimax_h3_image", QWEN_PROFILE, MOSS_PROFILE})
    legacy_profile = "minimax_h3_image"
    display_name = "DiffSynth-Studio (双机 DDP / 独立特征缓存)"
    default_docker_image = "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64"
    capabilities = BackendCapabilities(
        supports_multi_node=True,
        supports_sharded_precache=True,
        supports_mid_train_validation=True,
        supports_webdataset_tar=False,
        distributed_launcher="accelerate",
    )

    def validate_precache(
        self, job: PrecacheJobSpec, model: ModelProfile, *, encoder_digest: str | None = None
    ) -> None:
        if job.backend_id != self.id or job.model_profile_id != model.id:
            raise BackendValidationError("Precache job does not match the selected backend and model")
        self.validate_task(model, "precache_train" if job.cache_type == "train_feature" else "precache_val")
        if job.text_encoder_precision not in model.capabilities.text_encoder_precisions:
            raise BackendValidationError(f"Unsupported text_encoder_precision for {model.id}")
        if job.cache_type == "train_feature":
            if job.feature_version != model.capabilities.feature_version:
                raise BackendValidationError(f"Training feature version does not match {model.id}")
            if len(job.target_nodes) > 2:
                raise BackendValidationError("Dual DGX Spark topology supports at most 2 target_nodes")
            assert job.resolution_profile is not None
            if job.resolution_profile.align_multiple != model.architecture.resolution_multiple:
                raise BackendValidationError(
                    f"align_multiple must equal model resolution_multiple ({model.architecture.resolution_multiple})"
                )
            if job.feature_version:
                res = job.resolution_profile
                if res.mode == "fixed" and any(n % res.align_multiple for n in (res.width, res.height)):
                    raise BackendValidationError(f"Fixed dimensions must be multiples of {res.align_multiple}")
                if not job.dataset_manifest_sha256 or not job.model_revision_sha256:
                    raise BackendValidationError("Versioned features require model and dataset revisions")
                if job.feature_cache_id != f"fc_{res.name}_{self.compute_cache_key(job, model)[:8]}":
                    raise BackendValidationError("Wrong training feature cache ID")
        else:
            if len(job.target_nodes) != 1:
                raise BackendValidationError("val_prompt precache must execute on Master node only")
            if job.encoder_config is not None:
                self.validate_prompt_encoder(model, job.encoder_config, cache_schema=job.cache_schema_version)
                expected = {
                    "model_revision_sha256": job.model_revision_sha256,
                    "model_profile_id": model.id,
                    "backend_id": self.id,
                    "cache_schema_version": job.cache_schema_version,
                    "image_digest": encoder_digest or job.trainer_image.expected_digest,
                    "text_encoder_precision": job.text_encoder_precision,
                }
                if any(job.encoder_config.get(k) != v for k, v in expected.items()):
                    raise BackendValidationError("Validation encoder configuration does not match this job")
                try:
                    key = self.compute_cache_key(job, model)
                except ValueError as exc:
                    raise BackendValidationError(str(exc)) from exc
                if job.feature_cache_id != "vc2_" + key[5:29]:
                    raise BackendValidationError("Wrong validation manifest ID")
            elif model.id != self.legacy_profile:
                raise BackendValidationError(f"{model.id} requires versioned prompt encoding")

    def micro_batch_sizes(self, model: ModelProfile, image: TrainingImageInfo | None) -> list[int]:
        if self.id not in model.compatible_backends or image is None:
            return [1]
        # Only accept the exact capabilities shipped for each model. Older H3
        # images can run pairs even when Qwen in the same image supports eight.
        if model.id == self.legacy_profile and image.h3_micro_batch_sizes == "1,2":
            sizes = (1, 2)
        elif ((model.id == self.legacy_profile and image.h3_micro_batch_sizes == "1,2,4,8")
              or (model.id == "qwen_image_21" and image.qwen_image_21_micro_batch_sizes == "1,2,4,8")):
            sizes = (1, 2, 4, 8)
        else:
            return [1]
        return [size for size in sizes if size in model.capabilities.micro_batch_sizes]

    def validate_eval(self, job: EvalJobSpec, model: ModelProfile) -> None:
        super().validate_eval(job, model)
        if model.id == MOSS_PROFILE:
            if any(prompt.mode for prompt in job.prompts):
                raise BackendValidationError("MOSS-Image-Base only supports text prompts")
            if not job.base_only and not job.checkpoint:
                raise BackendValidationError("MOSS-Image-Base requires a native LoRA checkpoint")

    def supports_flow_dpo(self, model: ModelProfile, image: TrainingImageInfo, *, masked: bool = False) -> bool:
        if "flow_dpo" not in model.capabilities.objectives:
            return False
        if model.id == self.legacy_profile:
            return image.h3_flow_dpo in (("3",) if masked else ("1", "2", "3"))
        return model.id == MOSS_PROFILE and image.profile_tasks.get(f"{model.id}.flow_dpo") == "3"

    def _validate_feature_binding(self, job: TrainJobSpec, model: ModelProfile) -> None:
        """Reproduce the precache identity even if the training nodes or image changed."""
        if (not job.model_revision_sha256 or not job.train_cache_key or not job.cache_schema_version
                or not job.resolution_profile or not job.dataset_manifest_sha256 or not job.train_cache_item_count):
            raise BackendValidationError("Missing or incompatible versioned training cache identity")
        res = job.resolution_profile
        if (res.align_multiple != model.architecture.resolution_multiple
                or res.mode == "fixed" and any(size % res.align_multiple for size in (res.width, res.height))):
            raise BackendValidationError("Training cache resolution alignment mismatch")
        key = self._feature_key(job, model)
        if job.train_cache_key != key or job.train_cache_id != f"fc_{res.name}_{key[:8]}":
            raise BackendValidationError("Training feature cache key or ID mismatch")

    def validate_train(self, job: TrainJobSpec, model: ModelProfile, image: TrainingImageInfo | None = None) -> None:
        if job.backend_id != self.id or job.model_profile_id != model.id:
            raise BackendValidationError("Training job does not match the selected backend and model")
        self.validate_task(model, "train_dit")
        caps = model.capabilities
        if job.training.objective not in caps.objectives:
            raise BackendValidationError(f"Unsupported objective for {model.id}: {job.training.objective}")
        if job.model_weights.precision not in caps.model_precisions:
            raise BackendValidationError(f"Unsupported model precision for {model.id}")
        if job.model_weights.text_encoder_precision not in caps.text_encoder_precisions:
            raise BackendValidationError(f"Unsupported text_encoder_precision for {model.id}")
        if job.model_weights.training_adapter and not caps.training_adapter:
            raise BackendValidationError(f"Training adapter unavailable for {model.id}")
        if not 1 <= len(job.target_nodes) <= 2 or len(set(job.target_nodes)) != len(job.target_nodes):
            raise BackendValidationError("Training requires one or two distinct target_nodes")
        batch_size = job.training.micro_batch_size
        if batch_size > 1 and (
            job.model_weights.precision != "bf16" or job.training.objective != "sft"
        ):
            raise BackendValidationError(f"micro_batch_size={batch_size} requires SFT with BF16 base weights")
        if image:
            self.validate_image(model, "train_dit", image)
            if image.image_digest != job.runtime.trainer_image.expected_digest:
                raise BackendValidationError("Training image digest mismatch")
        if job.preference:
            masked = bool(job.preference.mask_count)
            if image is None or not self.supports_flow_dpo(model, image, masked=masked):
                if masked:
                    raise BackendValidationError("Mask DPO requires a Flow-DPO v3 image on every node")
                raise BackendValidationError(f"Flow-DPO requires a verified preference training image for {model.id}")
        if (model.id == self.legacy_profile and job.preference and image and image.h3_flow_dpo == "1"
                and (job.training.dpo_timestep_sampling == "stratified" or job.training.dpo_anchor_ratio)):
            raise BackendValidationError("DPO rotation and anchoring require a Flow-DPO v2 image")
        if batch_size not in caps.micro_batch_sizes:
            raise BackendValidationError(f"Unsupported micro_batch_size for {model.id}")
        if batch_size not in self.micro_batch_sizes(model, image):
            raise BackendValidationError(
                f"micro_batch_size={batch_size} requires a verified {model.id} training image on every node"
            )
        # Older H3 caches may lack a count, and B=1 supports a one-image dual-node smoke test.
        if ((batch_size > 1 or caps.feature_version) and job.train_cache_item_count is not None
                and job.train_cache_item_count < len(job.target_nodes) * batch_size):
            raise BackendValidationError("Not enough samples for a full batch. Reduce the batch size or node count.")
        if job.training.lr_scheduler not in SUPPORTED_SCHEDULERS:
            raise BackendValidationError(f"Unsupported lr_scheduler: {job.training.lr_scheduler}")
        if job.training.optimizer not in SUPPORTED_OPTIMIZERS:
            raise BackendValidationError(f"Unsupported optimizer: {job.training.optimizer}")
        if job.training.objective == "sft" and job.training.timestep_weighting not in caps.timestep_weightings:
            raise BackendValidationError(f"Unsupported timestep_weighting: {job.training.timestep_weighting}")
        if (not job.lora.target_modules or not caps.custom_target_modules
                and not set(job.lora.target_modules).issubset(model.lora.target_modules)):
            raise BackendValidationError(f"Unsupported LoRA target_modules for {model.id}")
        forbidden = set(model.lora.forbidden_modules)
        overlap = forbidden.intersection(job.lora.target_modules)
        if overlap:
            raise BackendValidationError(
                f"target_modules contains forbidden modules for {model.id}: {sorted(overlap)}"
            )
        if job.feature_version != caps.feature_version:
            raise BackendValidationError("Training cache feature version does not match this profile")
        if caps.feature_version:
            self._validate_feature_binding(job, model)
            if job.preference and (job.train_cache_item_count != 2 * job.preference.pair_count
                                   or job.preference.cache_key != job.train_cache_key
                                   or job.preference.dataset_manifest_sha256 != job.dataset_manifest_sha256):
                raise BackendValidationError("Flow-DPO version does not match the training cache and dataset")
            if model.id == MOSS_PROFILE and job.validation.image_conditioning:
                raise BackendValidationError("MOSS-Image-Base only supports text prompts")
            if job.lora.layer_range is not None or job.lora.extra_exclude:
                raise BackendValidationError(f"LoRA layer_range and extra_exclude are unavailable for {model.id}")
            if len(set(job.lora.target_modules)) != len(job.lora.target_modules):
                raise BackendValidationError("Duplicate LoRA target_modules")
            if job.validation.enabled and (job.validation.uses_rounds or job.validation.cfg_scale > 1):
                if image is None:
                    raise BackendValidationError("Advanced validation requires a verified generation image")
                self.validate_image(model, "evaluation", image)
        if job.validation.enabled:
            if model.id != self.legacy_profile and not (job.validation.val_cache_id or "").startswith("vc2_"):
                raise BackendValidationError(f"{model.id} requires a versioned validation manifest")
            if job.validation.parallel_generation and (
                not caps.parallel_generation or caps.parallel_steps and job.validation.steps not in caps.parallel_steps
            ):
                raise BackendValidationError(f"Unsupported parallel validation settings for {model.id}")
            self.validate_guidance(model, job.validation.cfg_scale, job.validation.negative_prompt)
            mult = model.architecture.resolution_multiple
            if (job.validation.width % mult or job.validation.height % mult
                    or any(axis % mult for size in (job.validation.prompt_sizes or {}).values() for axis in size)):
                raise BackendValidationError(
                    f"validation width/height must be multiples of {mult} for {model.id}"
                )

    def prepare_dataset_view(
        self, dataset_dir: Path, model: ModelProfile, num_shards: int
    ) -> DatasetViewResult:
        return build_diffsynth_sharded_csv_view(dataset_dir, num_shards=num_shards)

    def _feature_key(self, job: PrecacheJobSpec | TrainJobSpec, model: ModelProfile) -> str:
        assert job.resolution_profile is not None
        weights = job.model_weights if isinstance(job, TrainJobSpec) else job
        parts = {
            "cache_type": "train_feature",
            "dataset_manifest_sha256": job.dataset_manifest_sha256 or "",
            "model_revision_sha256": job.model_revision_sha256 or "",
            "model_profile_id": model.id,
            "text_encoder_precision": weights.text_encoder_precision,
            "resolution_profile": job.resolution_profile.model_dump(),
            "backend_id": self.id,
            "cache_schema_version": job.cache_schema_version,
        }
        if model.capabilities.feature_version:
            parts["feature_version"] = model.capabilities.feature_version
        blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def compute_cache_key(self, job: PrecacheJobSpec, model: ModelProfile) -> str:
        if job.cache_type == "train_feature":
            return self._feature_key(job, model)
        if job.encoder_config is not None:
            assert job.val_prompt_set_id and job.prompts
            return manifest_key(job.val_prompt_set_id, job.model_id, [p.model_dump() for p in job.prompts],
                                job.encoder_config)
        else:
            canonical_prompts = [p.model_dump(exclude_none=True) for p in (job.prompts or [])]
            parts = {
                "cache_type": "val_prompt",
                "model_revision_sha256": job.model_revision_sha256 or "",
                "model_profile_id": model.id,
                "text_encoder_precision": job.text_encoder_precision,
                "prompts": canonical_prompts,
                "backend_id": self.id,
                "cache_schema_version": job.cache_schema_version,
            }
        blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def build_train_precache_container(
        self, ctx: PrecacheContext, node_rank: int
    ) -> ContainerLaunchSpec:
        job = ctx.job
        assert job.dataset_id is not None and job.resolution_profile is not None
        if ctx.shard_plan is None:
            raise BackendValidationError("Training precache requires a verified shard plan")
        node_role = "master" if node_rank == 0 else "worker"
        run_spec = {
            "contract_version": "v1",
            "task_type": "precache_train",
            "job_id": job.job_id,
            "run_token": ctx.run_token,
            "node_rank": node_rank,
            "world_size": ctx.world_size,
            "feature_cache_id": job.feature_cache_id,
            "dataset_id": job.dataset_id,
            "model_id": job.model_id,
            **_run_metadata(ctx),
            "text_encoder_precision": job.text_encoder_precision,
            "components": ctx.model.components.model_dump(),
            "resolution_profile": job.resolution_profile.model_dump(),
            "dataset_dir": "/workspace/datasets",
            "shard_plan": ctx.shard_plan,
            "output_shard_dir": f"/workspace/cache/{job.feature_cache_id}/shard_{node_rank}",
            "cache_root_dir": f"/workspace/cache/{job.feature_cache_id}",
            "encode_empty_prompt": node_rank == 0,
        }
        if job.feature_version:
            run_spec.update(feature_version=job.feature_version, cache_key=self.compute_cache_key(job, ctx.model))
        spec_filename = f"run_spec_rank{node_rank}.json"
        # Stage the exact same tar reader used to plan the shards. Pinned v1
        # images keep their original DiffSynth entrypoint and image digest.
        runner = Path(__file__).with_name("precache_runner.py")
        reader = runner.parent.parent / "dataset_views.py"
        staged = {str(ctx.job_output_dir / p.name): p.read_text(encoding="utf-8") for p in (runner, reader)}
        spec_json = json.dumps(run_spec, ensure_ascii=False, indent=2) + "\n"
        _write_json_atomic(ctx.job_output_dir / spec_filename, run_spec)
        if node_rank == 0:
            _write_json_atomic(ctx.job_output_dir / "run_spec.json", run_spec)

        return ContainerLaunchSpec(
            container_name=f"precache_{job.job_id}_rank{node_rank}",
            image_ref=job.trainer_image.image_ref,
            memory_limit_gb=ctx.config.limits.container_mem_limit_gb,
            pass_infiniband=False,
            env={
                **runtime_environment(ctx.model.id),
                "TRAIN_AGENT_NODE_ROLE": node_role,
                "TRAIN_AGENT_EXPECTED_RANK": str(node_rank),
                "PYTHONUNBUFFERED": "1",
            },
            volumes=[
                f"{ctx.config.paths.model_root}:/workspace/models:ro",
                f"{ctx.config.paths.dataset_root / job.dataset_id / 'shards'}:/workspace/datasets/shards:ro",
                f"{ctx.config.paths.cache_root}:/workspace/cache:rw",
                f"{ctx.job_output_dir}:/workspace/output:rw",
            ],
            entrypoint="python",
            command=["-B", f"/workspace/output/{runner.name}", "--run_spec", f"/workspace/output/{spec_filename}"],
            log_file=str(ctx.job_output_dir / "logs" / f"precache_rank{node_rank}.log"),
            ensure_dirs=[str(ctx.cache_dir), str(ctx.job_output_dir)],
            staged_files={**staged, str(ctx.job_output_dir / spec_filename): spec_json},
        )

    def build_val_precache_container(self, ctx: PrecacheContext) -> ContainerLaunchSpec:
        job = ctx.job
        run_spec = {
            "contract_version": "v1",
            "task_type": "precache_val",
            "job_id": job.job_id,
            "run_token": ctx.run_token,
            "feature_cache_id": job.feature_cache_id,
            "val_prompt_set_id": job.val_prompt_set_id,
            "model_id": job.model_id,
            **_run_metadata(ctx),
            "text_encoder_precision": job.text_encoder_precision,
            "components": ctx.model.components.model_dump(),
            "prompts": [p.model_dump(exclude_none=True) for p in (job.prompts or [])],
            "val_cache_dir": f"/workspace/val-cache/{job.feature_cache_id}",
        }
        if job.encoder_config is not None:
            run_spec["encoder_config"] = job.encoder_config
        _write_json_atomic(ctx.job_output_dir / "run_spec.json", run_spec)
        v2 = job.encoder_config is not None
        staged = {}
        if v2:
            staged[str(ctx.job_output_dir / "val_cache.py")] = Path(__file__).with_name("val_cache.py").read_text("utf-8")
        image_volumes = []
        if "image_conditioning" in (job.encoder_config or {}):
            module = Path(__file__).with_name("image_prompt_encoder.py")
            staged[str(ctx.job_output_dir / module.name)] = module.read_text("utf-8")
            image_volumes.append(f"{ctx.cache_dir / 'inputs'}:{run_spec['val_cache_dir']}/inputs:ro")

        return ContainerLaunchSpec(
            container_name=f"valcache_{job.job_id}_rank0",
            image_ref=job.trainer_image.image_ref,
            memory_limit_gb=ctx.config.limits.container_mem_limit_gb,
            pass_infiniband=False,
            env={
                **runtime_environment(ctx.model.id),
                "TRAIN_AGENT_NODE_ROLE": "master",
                "TRAIN_AGENT_EXPECTED_RANK": "0",
                "PYTHONUNBUFFERED": "1",
            },
            volumes=[
                f"{ctx.config.paths.model_root}:/workspace/models:ro",
                f"{ctx.config.paths.val_cache_root}:/workspace/val-cache:rw",
                *image_volumes,
                f"{ctx.job_output_dir}:/workspace/output:rw",
            ],
            entrypoint="python" if v2 else None,
            command=["/workspace/output/val_cache.py" if v2 else "--run_spec", "/workspace/output/run_spec.json"],
            staged_files=staged,
            log_file=str(ctx.job_output_dir / "logs" / "val_precache.log"),
        )

    def build_train_container(
        self, ctx: TrainJobContext, node_rank: int, world_size: int
    ) -> ContainerLaunchSpec:
        job = ctx.job
        if world_size != len(job.target_nodes) or not 0 <= node_rank < world_size:
            raise BackendValidationError("Training rank or world size does not match target_nodes")
        node_role = "master" if node_rank == 0 else "worker"
        run_spec = {
            "contract_version": "v1",
            "task_type": "train_dit",
            "job_id": job.job_id,
            "run_token": ctx.run_token,
            "node_rank": node_rank,
            "world_size": world_size,
            "master_addr": ctx.config.network.rdma_ip if ctx.config.role == "master" else "10.0.0.10",
            "master_port": ctx.config.network.rdzv_port,
            "backend_id": job.backend_id,
            **job.model_identity(ctx.model),
            **job.model_dump(include={"upstream_commit", "train_cache_item_count"}, exclude_none=True),
            "components": ctx.model.components.model_dump(),
            "comfyui_lora_format": ctx.model.comfyui_lora_format.model_dump(),
            "train_cache_dir": f"/workspace/cache/{job.train_cache_id}",
            "init_lora_path": ctx.init_lora_container_path,
            "training_adapter_path": ctx.training_adapter_container_path,
            "resume_mode": job.resume_mode,
            "resume_state_dir": ctx.resume_state_container_dir,
            "training": job.training.model_dump(
                exclude={"objective", "dpo_beta", "dpo_mode"} if job.preference is None else set()
            ),
            "validation": {
                **job.validation.model_dump(exclude={"negative_prompt"} if job.validation.negative_prompt is None else set()),
                "val_cache_dir": (
                    f"/workspace/val-cache/{job.validation.val_cache_id}"
                    if job.validation.enabled and job.validation.val_cache_id
                    else None
                ),
            },
            "pg_timeout_seconds": job.runtime.pg_timeout_seconds,
            "output_dir": "/workspace/output",
        }
        if ctx.model.capabilities.feature_version:
            run_spec.update(job.model_dump(include={
                "feature_version", "dataset_manifest_sha256", "resolution_profile",
                "init_checkpoint_id", "init_checkpoint_sha256", "resume_from_step",
            }, exclude_none=True))
        if job.preference is not None:
            if not ctx.preference_index_sha256:
                raise BackendValidationError("Missing frozen Flow-DPO feature index")
            run_spec["init_checkpoint_sha256"] = job.init_checkpoint_sha256
            run_spec["preference"] = {
                **job.preference.model_dump(exclude={"reference_source_path"}),
                "dataset_id": job.dataset_id,
                "train_cache_id": job.train_cache_id,
                "index_sha256": ctx.preference_index_sha256,
                "index_path": "/workspace/output/init/pair_index.json",
                "pairs_path": "/workspace/output/init/pairs.jsonl",
                "reference_lora_path": "/workspace/output/init/reference_lora.safetensors",
            }
            if job.preference.mask_count:
                run_spec["preference"]["masks_path"] = "/workspace/output/init/masks.tar"
        spec_filename = f"run_spec_rank{node_rank}.json"
        spec_json = json.dumps(run_spec, ensure_ascii=False, indent=2) + "\n"
        _write_json_atomic(ctx.job_output_dir / spec_filename, run_spec)
        if node_rank == 0:
            _write_json_atomic(ctx.job_output_dir / "run_spec.json", run_spec)

        volumes = [
            f"{ctx.config.paths.model_root}:/workspace/models:ro",
            f"{ctx.config.paths.cache_root}:/workspace/cache:rw",
            f"{ctx.job_output_dir}:/workspace/output:rw",
        ]
        if node_rank == 0:
            volumes.extend(checkpoint_mounts(
                ctx.job_output_dir,
                resume_step=job.resume_from_step if job.resume_mode == "exact_state" else None,
            ))
        rounds = job.validation.uses_rounds
        if rounds:
            volumes.extend(generation_mounts(ctx.config, ctx.run_token))
        elif node_rank == 0 and job.validation.enabled:
            volumes.append(f"{ctx.config.paths.val_cache_root}:/workspace/val-cache:ro")

        env = {
            **runtime_environment(ctx.model.id),
            "TRAIN_AGENT_NODE_ROLE": node_role,
            "TRAIN_AGENT_EXPECTED_RANK": str(node_rank),
            "MASTER_ADDR": ctx.config.network.rdma_ip if ctx.config.role == "master" else "10.0.0.10",
            "MASTER_PORT": str(ctx.config.network.rdzv_port),
            "NCCL_SOCKET_IFNAME": ctx.config.network.rdma_ifname,
            "GLOO_SOCKET_IFNAME": ctx.config.network.rdma_ifname,
            "NCCL_IB_DISABLE": "0",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "300",
            "TRAIN_PG_TIMEOUT_SEC": str(job.runtime.pg_timeout_seconds),
            "NCCL_DEBUG": "INFO",
            "PYTHONUNBUFFERED": "1",
        }

        run_idx = job.retry_count + 1
        use_v2 = not rounds and node_rank == 0 and job.validation.enabled and (job.validation.val_cache_id or "").startswith("vc2_")
        staged = {str(ctx.job_output_dir / spec_filename): spec_json}
        if use_v2 or rounds:
            staged[str(ctx.job_output_dir / "val_cache.py")] = Path(__file__).with_name("val_cache.py").read_text("utf-8")
        if job.validation.image_conditioning or job.validation.prompt_sizes:
            # Pinned v1 trainers import from /opt/h3_runner first on every rank.
            # Mount the matching loop and sampler for this job only.
            adapter = evaluation_adapter(ctx.model.id)
            modules = [
                ("common", "image_generation.py"), ("common", f"{adapter.generator_module}.py"),
                ("diffsynth", "training_loop.py"),
            ]
            if ctx.model.id == QWEN_PROFILE:
                modules.append(("diffsynth", "qwen_image_21_train.py"))
            for folder, name in modules:
                source = ctx.job_output_dir / name
                staged[str(source)] = runtime_script(folder, name)
                volumes.append(f"{source}:/opt/h3_runner/{name}:ro")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        return ContainerLaunchSpec(
            container_name=f"train_{job.job_id}_r{job.retry_count}_rank{node_rank}",
            image_ref=job.runtime.trainer_image.image_ref,
            memory_limit_gb=ctx.config.limits.container_mem_limit_gb,
            pass_infiniband=world_size > 1,
            env=env,
            volumes=volumes,
            entrypoint="python" if use_v2 else None,
            command=[
                "/workspace/output/val_cache.py" if use_v2 else "--run_spec",
                f"/workspace/output/{spec_filename}",
            ],
            log_file=str(ctx.job_output_dir / "logs" / f"run_{run_idx}_rank{node_rank}.log"),
            ensure_dirs=[
                str(ctx.job_output_dir),
                str(ctx.job_output_dir / "checkpoints"),
                str(ctx.job_output_dir / "samples"),
                str(ctx.job_output_dir / "resume_states"),
                str(ctx.job_output_dir / "logs"),
            ],
            staged_files=staged,
        )

    def collect_artifacts(self, job_output_dir: Path) -> ArtifactSnapshot:
        def _remap_container_path(raw_path: str) -> str:
            prefix = "/workspace/output/"
            if raw_path.startswith(prefix):
                return str(job_output_dir / raw_path[len(prefix) :])
            return raw_path

        checkpoints: list[dict[str, Any]] = []
        ckpt_index = job_output_dir / "checkpoints" / "index.json"
        if ckpt_index.is_file():
            try:
                data = json.loads(ckpt_index.read_text(encoding="utf-8"))
                raw_ckpts = data if isinstance(data, list) else (data.get("items", []) if isinstance(data, dict) else [])
                for item in raw_ckpts:
                    if isinstance(item, dict):
                        mapped = dict(item)
                        if isinstance(mapped.get("file_path"), str):
                            mapped["file_path"] = _remap_container_path(mapped["file_path"])
                        checkpoints.append(mapped)
            except (OSError, ValueError):
                pass

        latest_resume_state: dict[str, Any] | None = None
        resume_index = job_output_dir / "resume_states" / "latest.json"
        if resume_index.is_file():
            try:
                data = json.loads(resume_index.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    latest_resume_state = data
            except (OSError, ValueError):
                pass

        samples: list[dict[str, Any]] = []
        samples_dir = job_output_dir / "samples"
        if samples_dir.is_dir():
            for manifest_file in sorted(samples_dir.glob("step_*/manifest.json")):
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        mapped = dict(data)
                        imgs = mapped.get("images")
                        if isinstance(imgs, list):
                            new_imgs = []
                            for img in imgs:
                                if isinstance(img, dict):
                                    img_copy = dict(img)
                                    if isinstance(img_copy.get("image_path"), str):
                                        img_copy["image_path"] = _remap_container_path(img_copy["image_path"])
                                    new_imgs.append(img_copy)
                            mapped["images"] = new_imgs
                        samples.append(mapped)
                except (OSError, ValueError):
                    pass

        return ArtifactSnapshot(
            checkpoints=checkpoints,
            latest_resume_state=latest_resume_state,
            samples=samples,
        )

    def options_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "objective": {"type": "string", "enum": ["sft", "flow_dpo"], "default": "sft"},
                "dpo_mode": {"type": "string", "enum": ["standard", "low_memory"]},
                "dpo_beta": {"type": "number", "exclusiveMinimum": 0},
                "dpo_timestep_sampling": {"type": "string", "enum": ["uniform", "stratified"]},
                "dpo_anchor_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "dpo_mask_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "lr_scheduler": {"type": "string", "enum": sorted(SUPPORTED_SCHEDULERS)},
                "optimizer": {"type": "string", "enum": sorted(SUPPORTED_OPTIMIZERS)},
                "timestep_weighting": {"type": "string", "enum": sorted(SUPPORTED_TIMESTEP_WEIGHTINGS)},
                "micro_batch_size": {"type": "integer", "enum": [1], "default": 1},
                "gradient_accumulation_steps": {"type": "integer", "minimum": 1, "maximum": 256},
                "caption_dropout": {"type": "number", "minimum": 0.0, "maximum": 0.5},
            },
        }
