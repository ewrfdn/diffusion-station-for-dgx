"""Model-specific operations used by the DiffSynth container, one instance per job.

The host passes data only. Only factories shipped in this image can select code.
Imports of models and training dependencies must stay lazy for CPU-only tooling.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from contract_sdk import resolve_weight_paths
from training_data import BatchPlan, CachedFeatureDataset
from training_lora import _save_lora_safetensors, inject_lora, load_lora


class CacheAdapter(ABC):
    """Cache-only profiles have no training or sampling methods."""

    feature_script: str | None = None
    format_version: str

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec

    def encode_features(self, root: Path) -> None:
        """Encode a shard in-process when no upstream feature script is configured."""
        raise NotImplementedError("This adapter requires an upstream feature script")

    def feature_args(self, root: Path) -> list[str]:
        """Arguments for DiffSynth's image SFT data_process command."""
        import json

        components = self.spec["components"]
        paths = [resolve_weight_paths(root / components[name]) for name in ("text_encoder_subpath", "vae_subpath")]
        return [
            "--model_paths", json.dumps(paths),
            "--processor_path", str(root / components.get("processor_subpath", "processor")),
            "--lora_base_model", "dit",
        ]

    @abstractmethod
    def encode_prompts(self) -> list[dict]:
        """Encode both validation prompts and the empty training condition."""


class ModelAdapter(CacheAdapter):
    find_unused_parameters = False
    allow_legacy_resume = False
    require_batch_plan = True
    strict_training_state = False
    loader_workers = 2
    use_empty_prompt = True

    def configure_runtime(self) -> None:
        """Configure this trainer process before importing CUDA and DiffSynth."""

    def validate_empty_prompt(self, item) -> None:
        """Verify versioned caption-dropout conditioning before the first distributed update."""

    def training_data(self):
        dataset = CachedFeatureDataset(Path(self.spec["train_cache_dir"]))
        return dataset, BatchPlan.from_spec(self.spec, dataset)

    @abstractmethod
    def build_pipeline(self, is_main: bool):
        """Load the frozen backbone and set its training schedule."""

    def build_training_model(self, is_main: bool):
        pipe = self.build_pipeline(is_main)
        pipe.dit = inject_lora(pipe.dit, self.spec["lora"], is_main=is_main)
        return pipe

    def wrap_dit(self, dit):
        return dit

    def unwrap_dit(self, module):
        return module

    def on_device(self, pipe) -> None:
        """Place any additional frozen components after Accelerator.prepare."""

    def on_train_start(self, accelerator, dit, step: int) -> None:
        """Initialize objective-specific state after any exact resume."""

    def load_lora(self, dit, path: Path) -> None:
        load_lora(dit, path, self.spec, format_version=self.format_version, allow_legacy=self.allow_legacy_resume)

    def export_metadata(self, step: int | None, dtype) -> dict[str, str]:
        return {}

    def export_lora(self, dit, path: Path, *, dtype=None, step: int | None = None) -> None:
        _save_lora_safetensors(dit, path, self.spec, dtype=dtype, format_version=self.format_version,
                               extra_metadata=self.export_metadata(step, dtype))

    def prepare_inputs(self, sample, empty_prompt):
        """Validate cached tensors and build the per-sample training conditions."""
        return sample

    def compute_loss(self, pipe, inputs):
        from diffsynth.diffusion import FlowMatchSFTLoss

        if len(inputs) != 1:
            raise ValueError("This model does not support multi-sample forward")
        return FlowMatchSFTLoss(pipe, **inputs[0])

    def backward(self, pipe, accelerator, batch, empty_prompt, to_device, *, epoch, step) -> float:
        """One owner of backward per microbatch. Streaming objectives override this method."""
        items = [self.prepare_inputs(sample, empty_prompt) for sample in batch]
        loss = self.compute_loss(pipe, to_device(items))
        accelerator.backward(loss)
        return float(loss.detach().item())

    def check_grad_norm(self, grad_norm) -> None:
        """Optional objective-specific check before the optimizer update."""

    def report_step(self, accelerator, *, step, epoch, grad_norm, max_grad_norm, samples, elapsed) -> dict | None:
        """All ranks participate even when only rank zero writes the report."""

    @abstractmethod
    def validation_context(self, pipe, dit):
        """Supply the sampler for this model, restoring all state on exit."""

    def after_validation(self, pipe) -> None:
        """Check objective-specific invariants before returning to training."""


def _minimax_h3(spec):
    from diffsynth_h3_train import make_adapter

    return make_adapter(spec)


def _qwen_image_21(spec):
    if spec.get("task_type") == "train_dit":
        from qwen_image_21_train import QwenImage21Training

        return QwenImage21Training(spec)
    from qwen_image_21 import QwenImage21Cache

    return QwenImage21Cache(spec)


def _moss_image(spec):
    if spec.get("task_type") == "train_dit":
        if spec["training"].get("objective", "sft") == "flow_dpo":
            from moss_image_dpo import MossImageDPO

            return MossImageDPO(spec)
        from moss_image_train import MossImageTraining

        return MossImageTraining(spec)
    from moss_image import MossImageCache

    return MossImageCache(spec)


_FACTORIES: dict[str, Callable[[dict], CacheAdapter]] = {
    "minimax_h3_image": _minimax_h3,
    "qwen_image_21": _qwen_image_21,
    "moss_image_base": _moss_image,
}


def get_model_adapter(spec: dict) -> CacheAdapter:
    profile = spec.get("model_profile_id")
    if not isinstance(profile, str) or profile not in _FACTORIES:
        raise ValueError(f"No DiffSynth model implementation in this image for {profile!r}")
    adapter = _FACTORIES[profile](spec)
    if spec.get("checkpoint_format", adapter.format_version) != adapter.format_version:
        raise ValueError(f"Checkpoint format differs from the installed adapter for {profile}")
    return adapter


def get_training_adapter(spec: dict) -> ModelAdapter:
    adapter = get_model_adapter(spec)
    if not isinstance(adapter, ModelAdapter):
        raise TypeError(f"Training unavailable for cache-only profile {spec['model_profile_id']}")
    return adapter
