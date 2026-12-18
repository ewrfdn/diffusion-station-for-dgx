"""Evaluation container staging and legacy result collection."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..generation_inputs import generation_mounts, inputs_dir, run_dir
from ..models import ContainerLaunchSpec, EvalJobSpec
from ..plugins.backends import eval_runner, val_cache
from ..plugins.model_schema import ModelProfile
from ..sync import sha256_file
from .sample_images import sample_metadata


def _check_validation_inputs(config: AgentConfig, spec: EvalJobSpec) -> None:
    directory = config.paths.val_cache_root / spec.val_cache_id
    if directory.is_symlink():
        raise ValueError("Validation cache directory must not be a symlink")
    if spec.val_cache_id.startswith("vc2_"):
        manifest = val_cache.verify_manifest(directory)
        encoder = manifest["encoder_config"]
        if (not spec.model_revision_sha256 or encoder["model_revision_sha256"] != spec.model_revision_sha256
                or encoder["model_profile_id"] != spec.model_profile_id or encoder["backend_id"] != spec.backend_id
                or encoder["image_digest"] != spec.trainer_image.expected_digest):
            raise ValueError("Validation cache encoder configuration mismatch")
    else:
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
        if verified.read_text().strip() != spec.model_revision_sha256:
            raise ValueError("Evaluation model revision changed")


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
    _check_validation_inputs(config, spec)
    weights = evaluation_weights(config, spec)
    if sha256_file(weights) != spec.lora_sha256:
        raise ValueError("LoRA weights SHA-256 mismatch")
    output = run_dir(config, token) / "runner" if token else evaluation_output(config, spec, require_empty=True)
    # Retain pinned images. Stage a self-contained entry point and the cache reader;
    # callback credentials and host paths must never enter the container's spec.
    payload = spec.model_dump(exclude={"trainer_image", "callback_url", "callback_token", "images"}, exclude_none=True)
    if token:
        payload["generation_round_id"] = spec.round_id
        if stage_weights:
            weights = inputs_dir(config, token) / "asset.safetensors"
        payload.pop("prompts")
    payload["components"] = model.components.model_dump()
    files = {str(output / "run_spec.json"): json.dumps(payload, ensure_ascii=False)}
    for script in (eval_runner, val_cache):
        source = Path(script.__file__)
        files[str(output / source.name)] = source.read_text(encoding="utf-8")
    core = Path(__file__).resolve().parents[3] / "docker/common/h3_image_generator.py"
    if not core.is_file():
        core = Path(sys.prefix) / "share/train-agent/h3_image_generator.py"
    files[str(output / core.name)] = core.read_text(encoding="utf-8")
    cache = inputs_dir(config, token) / "cache" if token else config.paths.val_cache_root
    return ContainerLaunchSpec(
        container_name=spec.job_id, image_ref=spec.trainer_image.image_ref,
        memory_limit_gb=config.limits.container_mem_limit_gb,
        pass_infiniband=False, use_host_network=False,
        env={"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        volumes=[
            f"{config.paths.model_root}:/workspace/models:ro",
            f"{cache}:/workspace/val-cache:ro",
            *(generation_mounts(config, token) if token else []),
            f"{weights}:/workspace/asset.safetensors:ro",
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
