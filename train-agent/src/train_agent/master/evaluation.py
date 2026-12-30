"""Evaluation container staging and legacy result collection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..generation_inputs import generation_mounts, inputs_dir, run_dir, runtime_script
from ..models import ContainerLaunchSpec, EvalJobSpec
from ..plugins.backends import eval_runner, val_cache
from ..plugins.backends.diffsynth_studio import runtime_environment
from ..plugins.model_schema import ModelProfile
from ..sync import sha256_file
from .sample_images import sample_metadata


def check_validation_inputs(config: AgentConfig, spec: EvalJobSpec) -> None:
    directory = config.paths.val_cache_root / spec.val_cache_id
    if directory.is_symlink():
        raise ValueError("Validation cache directory must not be a symlink")
    if spec.val_cache_id.startswith("vc2_"):
        manifest = val_cache.verify_manifest(directory)
        encoder = manifest["encoder_config"]
        if "image_conditioning" in encoder:
            val_cache.check_sampling(encoder["image_conditioning"], spec.width, spec.height,
                                     spec.cfg_scale, spec.negative_prompt)
        digest = spec.trainer_image.expected_digest
        if spec.model_profile_id != val_cache.LEGACY_PROFILE:
            digest = spec.encoder_image_digest or digest
            if (encoder.get("text_encoder_precision") != "bf16"
                    or encoder.get("cache_schema_version") != (spec.cache_schema_version or "v1")):
                raise ValueError("Incompatible prompt encoder precision or schema")
            for item in spec.images:
                item.check_identity(
                    runtime={"backend_id": spec.backend_id, "model_profile_id": spec.model_profile_id,
                             "model_revision_sha256": spec.model_revision_sha256,
                             "image_digest": spec.trainer_image.expected_digest, "lora_sha256": spec.lora_sha256},
                    source={"cache_key": manifest["cache_key"], "run_id": spec.job_id},
                )
        if (not spec.model_revision_sha256 or encoder["model_revision_sha256"] != spec.model_revision_sha256
                or encoder["model_profile_id"] != spec.model_profile_id or encoder["backend_id"] != spec.backend_id
                or encoder["image_digest"] != digest):
            raise ValueError("Validation cache encoder configuration mismatch")
        val_cache.prompt_fields(spec.model_profile_id, encoder)
    else:
        if spec.model_profile_id != val_cache.LEGACY_PROFILE:
            raise ValueError("Legacy validation cache is incompatible with this model")
        if any((directory / f).is_symlink() for f in (".verified", "prompts.json", "embeddings.pt")):
            raise ValueError("Unexpected link in legacy validation cache")
        manifest = json.loads((directory / "prompts.json").read_text(encoding="utf-8"))
        canonical = json.dumps(manifest["prompts"], ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        if (manifest.get("prompts_sha256") != digest or (directory / ".verified").read_text().strip() != digest
                or not (directory / "embeddings.pt").is_file()):
            raise ValueError("Incomplete or corrupt legacy validation cache")
    if manifest["feature_cache_id"] != spec.val_cache_id or manifest["model_id"] != spec.model_id:
        raise ValueError("Validation cache identity or model mismatch")
    eval_runner.check_prompts([p.model_dump(exclude_none=True) for p in spec.prompts], manifest["prompts"])
    if spec.model_revision_sha256:
        verified = config.paths.model_root / spec.model_id / ".verified"
        if verified.is_symlink() or verified.read_text().strip() != spec.model_revision_sha256:
            raise ValueError("Evaluation model revision changed")
        if spec.model_profile_id != val_cache.LEGACY_PROFILE:
            model = json.loads((verified.parent / "manifest.json").read_bytes())
            if (model.get("revision_sha256") != spec.model_revision_sha256
                    or model.get("model_profile_id") != spec.model_profile_id):
                raise ValueError("Evaluation model registration changed")


def evaluation_output(config: AgentConfig, spec: EvalJobSpec, *, require_empty: bool = False) -> Path:
    root = config.paths.eval_root
    run = root / spec.job_id
    output = run / f"retry_{spec.retry_count}" if spec.retry_count else run
    if root.is_symlink() or run.is_symlink() or output.is_symlink():
        raise ValueError("Unexpected link in evaluation output")
    if require_empty and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Expected a new evaluation output directory")
    return output


def evaluation_weights(config: AgentConfig, spec: EvalJobSpec) -> Path:
    """Resolve the trusted source before mounting it or staging it for other nodes."""
    if spec.checkpoint is not None:
        checkpoint = spec.checkpoint
        path = (config.paths.jobs_root / checkpoint.job_id / "checkpoints"
                / f"step_{checkpoint.step:06d}.safetensors")
    else:
        assert spec.lora_asset_id and spec.lora_filename
        path = config.paths.lora_assets_root / spec.lora_asset_id / spec.lora_filename
    if path.resolve() != path.absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("LoRA weights missing or unsafe path")
    return path


def build_eval_container(
    config: AgentConfig, spec: EvalJobSpec, model: ModelProfile, *, token: str | None = None, stage_weights: bool = True,
) -> ContainerLaunchSpec:
    """Executed off the event loop because validating the asset can read hundreds of MB."""
    adapter = eval_runner.evaluation_adapter(spec.model_profile_id)
    if (spec.model_profile_id != model.id or spec.type not in model.capabilities.tasks
            or adapter.checkpoint_format != model.capabilities.checkpoint_format
            or adapter.published_prefix != model.comfyui_lora_format.key_prefix):
        raise ValueError("Evaluation profile does not match the selected model and weight format")
    check_validation_inputs(config, spec)
    weights = None if spec.base_only else evaluation_weights(config, spec)
    if weights is not None and sha256_file(weights) != spec.lora_sha256:
        raise ValueError("LoRA weights SHA-256 mismatch")
    output = run_dir(config, token) / "runner" if token else evaluation_output(config, spec, require_empty=True)
    # Retain pinned images. Stage a self-contained entry point and the cache reader;
    # callback credentials and host paths must never enter the container's spec.
    payload = spec.model_dump(exclude={"trainer_image", "callback_url", "callback_token", "images"}, exclude_none=True)
    if token:
        payload["generation_round_id"] = spec.round_id
        if spec.prompts[0].mode:
            payload["image_conditioned"] = True
        if weights is not None and stage_weights:
            weights = inputs_dir(config, token) / "asset.safetensors"
        payload.pop("prompts")
    payload["components"] = model.components.model_dump()
    if model.capabilities.feature_version:
        payload["checkpoint_format"] = model.capabilities.checkpoint_format
        payload["negative_prompt"] = spec.negative_prompt or ""
    files = {str(output / "run_spec.json"): json.dumps(payload, ensure_ascii=False)}
    for script in (eval_runner, val_cache):
        source = Path(script.__file__)
        files[str(output / source.name)] = source.read_text(encoding="utf-8")
    for name in ("image_generation.py", f"{adapter.generator_module}.py"):
        files[str(output / name)] = runtime_script("common", name)
    cache = inputs_dir(config, token) / "cache" if token else config.paths.val_cache_root
    return ContainerLaunchSpec(
        container_name=spec.job_id, image_ref=spec.trainer_image.image_ref,
        memory_limit_gb=config.limits.container_mem_limit_gb,
        pass_infiniband=False, use_host_network=False,
        env={**runtime_environment(model.id), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        volumes=[
            f"{config.paths.model_root}:/workspace/models:ro",
            f"{cache}:/workspace/val-cache:ro",
            *(generation_mounts(config, token) if token else []),
            *([f"{weights}:/workspace/asset.safetensors:ro"] if weights is not None else []),
            f"{output}:/workspace/output:rw",
        ],
        entrypoint="python", command=["/workspace/output/eval_runner.py"],
        log_file=str(output / "eval.log"), ensure_dirs=[str(output)], staged_files=files,
    )


def collect_eval_results(directory: Path, spec: EvalJobSpec, previous: list[dict]) -> list[dict[str, Any]]:
    """Only accept one atomic result per requested position, with a server-derived relative path."""
    seen = {s["prompt_index"] for s in previous}
    fresh = []
    for prompt in spec.prompts:
        if prompt.index in seen or (spec.retry_count and prompt.index not in spec.retry_indices):
            continue
        stem = f"prompt_{prompt.index:02d}"
        result = directory / (stem + ".json")
        if not result.is_file():
            continue
        if result.is_symlink():
            raise ValueError("Unexpected link in evaluation output")
        row = json.loads(result.read_text(encoding="utf-8"))
        item = {"prompt_index": prompt.index}
        if row["status"] == "succeeded":
            image = directory / (stem + ".png")
            item.update(status="succeeded", image_relpath=image.name, **sample_metadata(image))
        elif row["status"] == "failed":
            item.update(status="failed", error_detail=str(row["error_detail"])[:1000])
        else:
            raise ValueError(f"Invalid result for prompt {prompt.index}")
        fresh.append(item)
    return fresh
