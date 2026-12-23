"""P4 native vs published Qwen scaling through the staged weight loader on CPU."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from train_agent.plugins.backends import eval_runner
from train_agent.plugins.registry import PluginRegistry

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

PROFILE = "qwen_image_21"
REVISION = "e" * 64
BINDING = {"profile_id": PROFILE, "model_revision_sha256": REVISION}
CHECKPOINT = {"rank": 32, "alpha": 16.0, "job_id": "train", "step": 4}
META = {
    "model_profile_id": PROFILE, "model_revision_sha256": REVISION,
    "format_version": "diffsynth_qwen_image_21_v1", "lora_rank": "32", "lora_alpha": "16.0",
}


@unittest.skipUnless(torch, "requires CPU torch and safetensors")
class QwenEvalWeights(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw, self.published = root / "native.safetensors", root / "converted.safetensors"
        self.targets = PluginRegistry.default().get_model(PROFILE).lora.target_modules
        self.assertEqual(set(self.targets), eval_runner.QWEN_TARGETS)
        self.assertEqual(len(self.targets), 7)
        self.meta = {
            **META, "target_modules": json.dumps(self.targets), "tensor_dtype": "bf16",
            "source_job_id": "train", "source_step": "4",
        }
        self.converted = {**self.meta, "comfyui_converted": "true"}
        self.native, self.triples = {}, {}
        for i in range(32):
            for j, target in enumerate(self.targets):
                base = f"transformer_blocks.{i}.{target}"
                down = torch.full((32, 2), j + 1, dtype=torch.bfloat16)
                up = torch.full((3, 32), i + 1, dtype=torch.bfloat16)
                self.native[base + ".lora_A.default.weight"] = down
                self.native[base + ".lora_B.default.weight"] = up
                self.triples["transformer." + base + ".lora_down.weight"] = down
                self.triples["transformer." + base + ".lora_up.weight"] = up
                self.triples["transformer." + base + ".alpha"] = torch.tensor(16.0)

    def model(self):
        # The layer names and number of blocks are the production layout.
        # Only projection widths are reduced to exercise all 224 pairs locally.
        module = torch.nn.Module()
        module.transformer_blocks = torch.nn.ModuleList()
        for _ in range(32):
            block = torch.nn.Module()
            module.transformer_blocks.append(block)
            for target in self.targets:
                parent = block
                names = target.split(".")
                for name in names[:-1]:
                    if not hasattr(parent, name):
                        parent.add_module(name, torch.nn.Module())
                    parent = getattr(parent, name)
                layer = torch.nn.Linear(2, 3, bias=False)
                torch.nn.init.zeros_(layer.weight)
                parent.add_module(names[-1], layer)
        return module

    def test_all_pairs_match_and_apply_alpha_over_rank_once(self):
        save_file(self.native, self.raw, metadata=META)  # P3 has no source fields.
        save_file(self.triples, self.published, metadata=self.converted)
        raw, published = self.model(), self.model()
        eval_runner.attach_checkpoint_lora(raw, self.raw, 0.5, CHECKPOINT, **BINDING)
        eval_runner.attach_published_lora(published, self.published, 0.5, **BINDING)
        x = torch.tensor([[1.0, 2.0]])
        for i in range(32):
            for j, target in enumerate(self.targets):
                name = f"transformer_blocks.{i}.{target}"
                expected = torch.full((1, 3), 3 * 32 * (j + 1) * (i + 1) * 0.25)
                torch.testing.assert_close(raw.get_submodule(name)(x), expected, rtol=0, atol=0)
                torch.testing.assert_close(published.get_submodule(name)(x), expected, rtol=0, atol=0)

    def test_corrupt_metadata_or_tensor_never_leaves_partial_hooks_even_at_strength_zero(self):
        model = self.model()
        for changes in (
            {"source_step": "11"}, {"model_revision_sha256": "wrong"}, {"format_version": "diffsynth_h3_v1"},
            {"target_modules": '["attn.to_q"]'}, {"lora_alpha": "nan"}, {"comfyui_converted": "true"},
        ):
            save_file(self.native, self.raw, metadata={**self.meta, **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                eval_runner.attach_checkpoint_lora(model, self.raw, 0.0, CHECKPOINT, **BINDING)
        bad = "transformer.transformer_blocks.31.img_mlp.proj."
        omitted = {k: v for k, v in self.triples.items() if not k.startswith(bad)}
        for weights in (
            omitted, {**self.triples, bad + "alpha": torch.tensor(32.0)},
            {**self.triples, bad + "alpha": torch.tensor(16, dtype=torch.bfloat16)},
            {**self.triples, bad + "lora_up.weight": torch.ones((4, 32), dtype=torch.bfloat16)},
            {**self.triples, bad + "lora_up.weight": torch.full((3, 32), float("nan"), dtype=torch.bfloat16)},
        ):
            save_file(weights, self.published, metadata=self.converted)
            with self.assertRaises(ValueError):
                eval_runner.attach_published_lora(model, self.published, 0.5, **BINDING)
        save_file(self.triples, self.published, metadata=self.converted)
        eval_runner.attach_published_lora(model, self.published, 0.0, **BINDING)
        self.assertFalse(any(layer._forward_hooks for layer in model.modules()))
