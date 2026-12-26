"""Qwen-Image-2.1 standard SFT from versioned cached image/text conditions."""
from __future__ import annotations

import json
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path

from contract_sdk import resolve_weight_paths
from model_adapter import ModelAdapter
from qwen_image_21 import (
    FEATURE_VERSION,
    PROMPT_FIELDS,
    QwenImage21Cache,
    validate_features,
    validate_prompt,
)
from qwen_image_21_generator import (
    GenerationContext,
    encode_negative,
    generation_settings,
)
from training_data import BatchPlan, CachedFeatureDataset

TARGETS = frozenset((
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.out", "img_mlp.gate_layer",
))


def _check_targets(dit, cfg: dict) -> None:
    """Verify all and only selected projections have a complete FP32 PEFT pair."""
    import torch

    rank = int(cfg["rank"])
    expected = {}
    for index, block in enumerate(dit.transformer_blocks):
        for suffix in cfg["target_modules"]:
            layer = block.get_submodule(suffix)
            name = f"transformer_blocks.{index}.{suffix}"
            expected[name + ".lora_A.default.weight"] = (rank, layer.in_features)
            expected[name + ".lora_B.default.weight"] = (layer.out_features, rank)
            if not math.isclose(layer.scaling["default"], float(cfg["alpha"]) / rank):
                raise ValueError(f"Incorrect LoRA scaling at {name}")
    trainable = {k: v for k, v in dit.named_parameters() if v.requires_grad}
    if not expected or expected.keys() != trainable.keys():
        raise ValueError("Unexpected trainable parameters or incomplete Qwen LoRA injection")
    for key, shape in expected.items():
        if trainable[key].shape != shape or trainable[key].dtype != torch.float32:
            raise ValueError(f"Unexpected Qwen LoRA shape or dtype at {key}")


class QwenImage21Training(QwenImage21Cache, ModelAdapter):
    find_unused_parameters = True
    strict_training_state = True

    def validate_empty_prompt(self, item):
        validate_prompt(item)
        if item.get("text") != "":
            raise ValueError("Qwen caption dropout requires an empty text condition")
        self.empty = item

    def configure_runtime(self):
        # The default FlashAttention 2 backward reorders reductions between identical updates.
        # Select the deterministic PyTorch SDPA kernels in this trainer process only.
        os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch

        torch.use_deterministic_algorithms(True)

    def __init__(self, spec):
        super().__init__(spec)
        cfg = spec["training"]
        self.batch_size = cfg.get("micro_batch_size", 1)
        if type(self.batch_size) is not int or self.batch_size not in (1, 2, 4, 8):
            raise ValueError("Qwen-Image-2.1 supports micro_batch_size 1, 2, 4 or 8")
        if (cfg.get("objective", "sft") != "sft"
                or cfg.get("timestep_weighting") != "model_default" or spec.get("model_precision") != "bf16"
                or spec.get("training_adapter_path") or spec.get("preference")):
            raise ValueError("Qwen-Image-2.1 requires BF16 SFT with model_default weighting")
        lora = spec["lora"]
        targets = lora["target_modules"]
        if (not targets or len(set(targets)) != len(targets) or not set(targets) <= TARGETS
                or lora.get("layer_range") is not None or lora.get("extra_exclude")):
            raise ValueError("Choose a non-empty subset of the Qwen-Image-2.1 LoRA targets")
        if spec.get("validation", {}).get("enabled"):
            generation_settings(spec["validation"])
        self.empty = None
        self.negative = None

    def training_data(self):
        spec = self.spec
        root = Path(spec["train_cache_dir"])
        marker = json.loads((root / ".precache.json").read_text(encoding="utf-8"))
        if (spec.get("feature_version") != FEATURE_VERSION or marker.get("feature_version") != FEATURE_VERSION
                or marker.get("model_profile_id") != spec["model_profile_id"]
                or not spec.get("train_cache_key") or marker.get("cache_key") != spec["train_cache_key"]
                or marker.get("dataset_purpose", "sft") != "sft"):
            raise ValueError("Qwen training needs a matching versioned SFT feature cache")
        dataset = CachedFeatureDataset(root, weights_only=True)
        if len(dataset) != spec["train_cache_item_count"] or len(dataset) < spec["world_size"]:
            raise ValueError("Check Qwen cache item count or reduce the number of nodes")
        return dataset, BatchPlan.from_spec(spec, dataset)

    def _load_component(self, name, device):
        import torch
        from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline

        root = Path("/workspace/models") / self.spec["model_id"] / "files"
        weights = resolve_weight_paths(root / self.spec["components"][name + "_subpath"])
        pipe = QwenImage21Pipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device=device, model_configs=[ModelConfig(path=weights)],
        )
        if getattr(pipe, name) is None:
            raise ValueError(f"Qwen-Image-2.1 failed to load {name}")
        return pipe

    def build_pipeline(self, is_main):
        pipe = self._load_component("dit", "cpu")
        if len(pipe.dit.transformer_blocks) != 32:
            raise ValueError("Expected 32 Qwen-Image-2.1 transformer blocks")
        pipe.scheduler.set_timesteps(1000, training=True)
        return pipe

    def build_training_model(self, is_main):
        pipe = super().build_training_model(is_main)
        _check_targets(pipe.dit, self.spec["lora"])
        return pipe

    def wrap_dit(self, dit):
        if self.batch_size == 1:
            return dit
        from qwen_image_21_packed import PackedQwen

        return PackedQwen(dit)

    def unwrap_dit(self, module):
        return module if self.batch_size == 1 else module.dit

    def compute_loss(self, pipe, inputs):
        if len(inputs) != self.batch_size:
            raise ValueError("Qwen batch does not match the training plan")
        if self.batch_size == 1:
            return super().compute_loss(pipe, inputs)
        from qwen_image_21_packed import packed_loss

        return packed_loss(pipe, inputs)

    def export_metadata(self, step, dtype):
        import torch

        metadata = {
            "target_modules": json.dumps(self.spec["lora"]["target_modules"], separators=(",", ":")),
            "tensor_dtype": "bf16" if dtype == torch.bfloat16 else "float32",
        }
        if step is not None:
            metadata.update(source_job_id=self.spec["job_id"], source_step=str(step))
        return metadata

    def prepare_inputs(self, sample, empty_prompt):
        validate_features(sample)
        shared, condition, _ = sample
        if random.random() < self.spec["training"].get("caption_dropout", 0.0):
            validate_prompt(empty_prompt)
            condition = empty_prompt
        return {
            "input_latents": shared["input_latents"], "use_gradient_checkpointing": True,
            **{key: condition[key] for key in PROMPT_FIELDS},
        }

    def check_grad_norm(self, grad_norm):
        if not math.isfinite(float(grad_norm)):
            raise FloatingPointError("Non-finite Qwen LoRA gradient norm")

    @contextmanager
    def validation_context(self, pipe, dit):
        import numpy as np
        import torch

        settings = generation_settings(self.spec["validation"])
        was_training = dit.training
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        cuda = torch.device(pipe.device).type == "cuda"
        inference = None
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []), torch.no_grad():
                # This pipeline has its own scheduler and VAE. Never unwrap or replace pipe.dit in-place.
                # Image prompts carry a separate negative tensor for each ordered input list.
                if (settings["cfg_scale"] > 1 and self.negative is None
                        and not self.spec["validation"].get("image_conditioning")):
                    root = Path("/workspace/models") / self.spec["model_id"] / "files"
                    self.negative = encode_negative(root, self.spec["components"], settings, empty=self.empty)
                inference = self._load_component("vae", pipe.device)
                inference.negative_condition = self.negative
                inference.vae.eval()
                inference.dit = dit.eval()
                yield GenerationContext(inference, inference.units, pipe.device, pipe.torch_dtype, settings)
        finally:
            if inference is not None:
                inference.dit = inference.vae = None
            dit.train(was_training)
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            if cuda:
                torch.cuda.empty_cache()
