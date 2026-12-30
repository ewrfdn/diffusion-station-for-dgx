"""BF16 MOSS-Image-Base LoRA training from versioned text and image features."""
from __future__ import annotations

import json
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path

from model_adapter import ModelAdapter
from moss_image import (
    FEATURE_VERSION,
    PROMPT_FIELDS,
    MossImageCache,
    load_components,
    validate_features,
    validate_prompt,
)
from moss_image_generator import GenerationContext, encode_negative, generation_settings
from training_data import BatchPlan, CachedFeatureDataset

TARGETS = frozenset(("proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"))


def _check_targets(dit, cfg):
    """Only the selected image transformer projections may have trainable weights."""
    import torch

    rank = cfg["rank"]
    expected = {}
    for index, block in enumerate(dit.layers):
        for suffix in cfg["target_modules"]:
            layer = block.get_submodule(suffix)
            name = f"layers.{index}.{suffix}"
            expected[name + ".lora_A.default.weight"] = (rank, layer.in_features)
            expected[name + ".lora_B.default.weight"] = (layer.out_features, rank)
            if not math.isclose(layer.scaling["default"], float(cfg["alpha"]) / rank):
                raise ValueError(f"Incorrect MOSS LoRA scaling at {name}")
    trainable = {k: v for k, v in dit.named_parameters() if v.requires_grad}
    if not expected or expected.keys() != trainable.keys():
        raise ValueError("Unexpected trainable MOSS weights or incomplete LoRA injection")
    for key, shape in expected.items():
        if trainable[key].shape != shape or trainable[key].dtype != torch.float32:
            raise ValueError(f"Unexpected MOSS LoRA shape or dtype at {key}")


class MossImageTraining(MossImageCache, ModelAdapter):
    objective = "sft"
    strict_training_state = True

    def __init__(self, spec):
        super().__init__(spec)
        cfg = spec["training"]
        size = cfg.get("micro_batch_size", 1)
        if type(size) is not int or size != 1:
            raise ValueError("MOSS requires micro_batch_size=1")
        dpo = self.objective == "flow_dpo"
        if (cfg.get("objective", "sft") != self.objective or (spec.get("preference") is not None) != dpo
                or cfg.get("timestep_weighting") != ("uniform" if dpo else "model_default")
                or spec.get("model_precision") != "bf16" or spec.get("training_adapter_path")):
            raise ValueError(f"Invalid MOSS BF16 {self.objective} training settings")
        lora = spec["lora"]
        targets = lora["target_modules"]
        if (not targets or len(set(targets)) != len(targets) or not set(targets) <= TARGETS
                or lora.get("layer_range") is not None or lora.get("extra_exclude")):
            raise ValueError("Choose a non-empty subset of the MOSS-Image-Base LoRA targets")
        if spec.get("validation", {}).get("enabled"):
            generation_settings(spec["validation"])
        self.empty = self.negative = None

    def configure_runtime(self):
        os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch

        torch.use_deterministic_algorithms(True)

    def training_data(self):
        spec = self.spec
        root = Path(spec["train_cache_dir"])
        marker = json.loads((root / ".precache.json").read_text(encoding="utf-8"))
        if (spec.get("feature_version") != FEATURE_VERSION or marker.get("feature_version") != FEATURE_VERSION
                or marker.get("model_profile_id") != spec["model_profile_id"]
                or not spec.get("train_cache_key") or marker.get("cache_key") != spec["train_cache_key"]
                or marker.get("dataset_purpose", "sft") != "sft"):
            raise ValueError("MOSS training requires a matching versioned SFT feature cache")
        dataset = CachedFeatureDataset(root, weights_only=True)
        if len(dataset) != spec["train_cache_item_count"] or len(dataset) < spec["world_size"]:
            raise ValueError("Wrong MOSS cache count or too few samples for the selected nodes")
        return dataset, BatchPlan.from_spec(spec, dataset)

    def validate_empty_prompt(self, item):
        if self.use_empty_prompt:
            validate_prompt(item)
            if item.get("text") != "":
                raise ValueError("Expected an empty text condition for MOSS caption dropout")
            self.empty = item

    def prepare_inputs(self, sample, empty_prompt):
        validate_features(sample)
        shared, condition, _ = sample
        if random.random() < self.spec["training"].get("caption_dropout", 0.0):
            validate_prompt(empty_prompt)
            condition = empty_prompt
        return {"input_latents": shared["input_latents"], "use_gradient_checkpointing": True,
                **{name: condition[name] for name in PROMPT_FIELDS}}

    @property
    def model_root(self):
        return Path("/workspace/models") / self.spec["model_id"] / "files"

    def build_pipeline(self, is_main):
        pipe = load_components(self.model_root, self.spec["components"], "dit", device="cpu")
        # Training uses DiffSynth's unshifted MOSS grid. The 5.0 shift belongs to inference only.
        pipe.scheduler.set_timesteps(1000, training=True)
        return pipe

    def build_training_model(self, is_main):
        pipe = super().build_training_model(is_main)
        _check_targets(pipe.dit, self.spec["lora"])
        return pipe

    def check_grad_norm(self, grad_norm):
        if not math.isfinite(float(grad_norm)):
            raise FloatingPointError("Non-finite MOSS LoRA gradient norm")

    def export_metadata(self, step, dtype):
        import torch

        metadata = {"target_modules": json.dumps(self.spec["lora"]["target_modules"], separators=(",", ":")),
                    "tensor_dtype": "bf16" if dtype == torch.bfloat16 else "float32"}
        if step is not None:
            metadata.update(source_job_id=self.spec["job_id"], source_step=str(step))
        return metadata

    @contextmanager
    def validation_context(self, pipe, dit):
        import numpy as np
        import torch

        settings = generation_settings(self.spec["validation"])
        components = self.spec["components"]
        was_training = dit.training
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        cuda = torch.device(pipe.device).type == "cuda"
        inference = None
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []), torch.no_grad():
                if settings["cfg_scale"] > 1 and self.negative is None:
                    self.negative = encode_negative(self.model_root, components, settings, empty=self.empty)
                # Sampling owns its scheduler. Keep the training DiT wrapped on every DDP rank.
                inference = load_components(self.model_root, components, "vae", device=pipe.device)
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
