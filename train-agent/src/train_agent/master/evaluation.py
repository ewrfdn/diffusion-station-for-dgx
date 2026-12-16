"""Master-only evaluation staging and result collection, separate from training artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..config import AgentConfig
from ..models import ContainerLaunchSpec, EvalJobSpec
from ..plugins.backends import eval_runner, val_cache
from ..plugins.model_schema import ModelProfile
from ..sync import sha256_file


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


def build_eval_container(config: AgentConfig, spec: EvalJobSpec, model: ModelProfile) -> ContainerLaunchSpec:
    """Executed off the event loop because validating the asset can read hundreds of MB."""
    _check_validation_inputs(config, spec)
    asset_dir = config.paths.lora_assets_root / spec.lora_asset_id
    weights = asset_dir / spec.lora_filename
    if (asset_dir.is_symlink() or weights.is_symlink() or not weights.is_file()
            or sha256_file(weights) != spec.lora_sha256):
        raise ValueError("Published LoRA missing or SHA-256 mismatch")
    root = config.paths.eval_root
    output = root / spec.job_id
    if root.is_symlink() or output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise ValueError("Expected a new evaluation output directory")
    # Retain pinned images. Stage a self-contained entry point and the cache reader;
    # callback credentials and host paths must never enter the container's spec.
    payload = spec.model_dump(exclude={"trainer_image", "callback_url", "callback_token"}, exclude_none=True)
    payload["components"] = model.components.model_dump()
    files = {str(output / "run_spec.json"): json.dumps(payload, ensure_ascii=False)}
    for script in (eval_runner, val_cache):
        source = Path(script.__file__)
        files[str(output / source.name)] = source.read_text(encoding="utf-8")
    return ContainerLaunchSpec(
        container_name=spec.job_id, image_ref=spec.trainer_image.image_ref,
        memory_limit_gb=config.limits.container_mem_limit_gb,
        pass_infiniband=False, use_host_network=False,
        env={"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        volumes=[
            f"{config.paths.model_root}:/workspace/models:ro",
            f"{config.paths.val_cache_root}:/workspace/val-cache:ro",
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
        if prompt.index in seen:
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
            if image.is_symlink() or not image.is_file() or not image.stat().st_size:
                raise ValueError(f"Missing evaluation image {image.name}")
            item.update(status="succeeded", image_relpath=image.name)
        elif row["status"] == "failed":
            item.update(status="failed", error_detail=str(row["error_detail"])[:1000])
        else:
            raise ValueError(f"Invalid result for prompt {prompt.index}")
        fresh.append(item)
    return fresh
