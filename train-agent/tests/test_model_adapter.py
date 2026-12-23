"""Exercise the actual runner with no access to H3 and no downloaded weights."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / part) for part in ("common", "diffsynth")]

import entrypoint
import model_adapter
import training_loop
import val_precache
from image_generation import GenerationContext
from model_adapter import ModelAdapter, get_model_adapter
from training_data import verify_training_inputs

HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("torch", "safetensors", "peft", "accelerate", "PIL"))


class TinySampler(GenerationContext):
    model_profile_id = "tiny"

    def sample_image(self, params, tensors):
        from PIL import Image

        value = self.pipe.dit(tensors["coefficients"]).float().mean().item()
        return Image.new("RGB", (params["width"], params["height"]), (int(abs(value) * 20) % 256, 0, 0))


class TinyAdapter(ModelAdapter):
    """A different encoder payload, two-layer projection and non-distilled schedule."""

    feature_script = "/opt/test-only/features.py"
    format_version = "tiny_v1"

    def encode_prompts(self):
        import torch

        return [{**row, "coefficients": torch.tensor([[len(row["text"]), 1.0]])} for row in self.spec["prompts"]]

    def build_pipeline(self, is_main):
        import torch

        torch.manual_seed(13)
        layers = OrderedDict(projection=torch.nn.Linear(2, 3), output=torch.nn.Linear(3, 1))
        return SimpleNamespace(dit=torch.nn.Sequential(layers), schedule=[0.25, 0.5, 0.75])

    def prepare_inputs(self, sample, empty_prompt):
        return sample["coefficients"], sample["target"]

    def compute_loss(self, pipe, inputs):
        values, target = inputs[0]
        return ((pipe.dit(values.float()) - target.float()) ** 2).mean() * pipe.schedule[1]

    @contextmanager
    def validation_context(self, pipe, dit):
        settings = {k: self.spec["validation"][k] for k in ("steps", "cfg_scale", "width", "height")}
        was_training = dit.training
        try:
            dit.eval()
            yield TinySampler(pipe, [], pipe.device, None, settings)
        finally:
            dit.train(was_training)


class TestModelAdapter(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(model_adapter._FACTORIES, tiny=TinyAdapter))
        self.spec = {"model_profile_id": "tiny", "model_id": "base", "world_size": 1, "node_rank": 0,
                     "components": {"text_encoder_subpath": "encoder", "vae_subpath": "vae"},
                     "prompts": [{"index": 0, "seed": 42, "text": "example"}]}

    def test_dispatch_precedes_launch_and_does_not_import_untrusted_paths(self):
        for profile in ("", "diffsynth_h3_train", "../bad", "unregistered", None):
            with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, "implementation"):
                entrypoint._run_train_dit({"model_profile_id": profile}, self.root / "spec.json", self.root)
        self.assertEqual(list(self.root.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "format"):
            get_model_adapter({**self.spec, "checkpoint_format": "diffsynth_h3_v1"})

    def test_precache_and_accelerate_use_the_registered_implementation(self):
        spec = dict(self.spec, resolution_profile={"mode": "max_pixels", "max_pixels": 65536},
                    dataset_base_path="images", dataset_metadata_path="items.csv", output_shard_dir=str(self.root),
                    callback_token="private", image_digest="digest", job_id="tiny_job", training={}, validation={}, lora={})
        with (patch.object(model_adapter, "resolve_weight_paths", side_effect=str),
              patch.object(entrypoint.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run):
            entrypoint._run_precache_train(spec, self.root / "spec.json", self.root)
            self.assertEqual(run.call_args.args[0][1], TinyAdapter.feature_script)
        with (patch.object(entrypoint, "_render_accelerate_yaml", return_value=self.root / "launcher.yaml"),
              patch.object(entrypoint.os, "execvp") as launch):
            entrypoint._run_train_dit(spec, self.root / "spec.json", self.root)
            self.assertIn("/opt/h3_runner/training_loop.py", launch.call_args.args[1])
        effective = json.loads((self.root / "effective_config.json").read_bytes())
        self.assertEqual(effective["model_profile_id"], "tiny")
        self.assertEqual(effective["checkpoint_format"], "tiny_v1")
        self.assertEqual(effective["image_digest"], "digest")
        self.assertNotIn("callback_token", effective)

    def test_rank_checks_local_model_and_cache_despite_matching_directory_names(self):
        model_dir = self.root / "base"
        model_dir.mkdir()
        spec = dict(self.spec, model_revision_sha256="revision", train_cache_key="key", train_cache_dir=str(self.root))
        manifest = model_dir / "manifest.json"
        manifest.write_text(json.dumps({"model_profile_id": "other", "revision_sha256": "revision"}))
        with self.assertRaisesRegex(ValueError, "profile"):
            verify_training_inputs(spec, self.root)
        manifest.write_text(json.dumps({"model_profile_id": "tiny", "revision_sha256": "revision"}))
        marker = self.root / ".verified"
        marker.write_text("stale")
        with self.assertRaisesRegex(ValueError, "cache key"):
            verify_training_inputs(spec, self.root)
        marker.write_text("key")
        (self.root / ".precache.json").write_text('{"cache_key": "stale"}')
        with self.assertRaisesRegex(ValueError, "shard plan"):
            verify_training_inputs(spec, self.root)
        (self.root / ".precache.json").write_text('{"cache_key": "key"}')
        verify_training_inputs(spec, self.root)
        verify_training_inputs(self.spec, self.root)  # Older v1 specs omit the new identity fields.

    def test_image_and_host_agree_on_shipped_models(self):
        import tomllib

        from train_agent.plugins.backends.eval_runner import evaluation_adapter
        from train_agent.plugins.backends.val_cache import PROMPT_FORMATS
        from train_agent.plugins.registry import PluginRegistry

        dockerfile = (DOCKER / "diffsynth/Dockerfile.arm64").read_text()
        registry = PluginRegistry.default()
        for profile in registry.list_models():
            adapter = get_model_adapter({"model_profile_id": profile.id})
            self.assertEqual(adapter.format_version, profile.capabilities.checkpoint_format)
            if "evaluation" in profile.capabilities.tasks:
                self.assertEqual(evaluation_adapter(profile.id).checkpoint_format, adapter.format_version)
            else:
                with self.assertRaisesRegex(ValueError, "No evaluation implementation"):
                    evaluation_adapter(profile.id)
                with self.assertRaisesRegex(TypeError, "cache-only"):
                    model_adapter.get_training_adapter({"model_profile_id": profile.id})
            self.assertEqual(PROMPT_FORMATS[profile.id][0], profile.capabilities.encoding_version)
            self.assertIn(f'org.diffusionstation.profile.{profile.id}="v1:{",".join(profile.capabilities.tasks)}"',
                          dockerfile)
        self.assertNotIn("tiny", dockerfile)
        with (DOCKER.parent / "pyproject.toml").open("rb") as f:
            self.assertIn("plugins/models/*.toml", tomllib.load(f)["tool"]["setuptools"]["package-data"]["train_agent"])
        for filename in ("training_loop", "model_adapter", "training_lora", "training_data", "image_generation"):
            self.assertIn(f"/{filename}.py", dockerfile)

    @unittest.skipUnless(HAS_RUNTIME, "requires the CPU training dependencies")
    def test_training_export_validation_and_exact_resume_without_h3(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file

        cache = self.root / "cache"
        cache.mkdir()
        spec = dict(self.spec, train_cache_dir=str(cache), output_dir=str(self.root / "run"),
                    lora={"rank": 2, "alpha": 1, "target_modules": ["projection"]},
                    training={"epochs": 1, "gradient_accumulation_steps": 1, "optimizer": "adamw",
                              "learning_rate": 0.01, "weight_decay": 0.0, "lr_scheduler": "constant",
                              "warmup_ratio": 0, "save_every_steps": 1, "eval_every_steps": 1},
                    validation={"enabled": True, "val_cache_dir": str(self.root),
                                "width": 32, "height": 64, "steps": 3, "cfg_scale": 2.0})
        disabled = dict.fromkeys(("diffsynth_h3_train", "h3_packed", "h3_pair_loss", "h3_image_generator",
                                  "diffsynth.pipelines.minimax_h3_image"))
        with patch.dict(sys.modules, disabled), patch.dict(os.environ, ACCELERATE_USE_CPU="true"):
            prompts = val_precache._encode_prompts_with_diffsynth(spec)
            torch.save(prompts, self.root / "embeddings.pt")
            for index in range(2):
                torch.save(dict(prompts[0], target=torch.tensor([[index + 0.5]])), cache / f"{index}.pth")
            self.assertEqual(training_loop.train(get_model_adapter(spec)), 0)
            output = Path(spec["output_dir"])
            manifest = json.loads((output / "samples/step_000002/manifest.json").read_bytes())
            self.assertEqual(manifest["images"][0]["steps"], 3)
            self.assertEqual(manifest["images"][0]["height"], 64)
            export = output / "checkpoints/step_000002.safetensors"
            with safe_open(str(export), framework="pt") as weights:
                self.assertEqual(weights.metadata()["format_version"], "tiny_v1")
                self.assertEqual(set(weights.keys()), {"projection.lora_A.default.weight", "projection.lora_B.default.weight"})
                self.assertTrue(weights.get_tensor("projection.lora_B.default.weight").abs().sum() > 0)
            restored = self.root / "restored"
            spec.update(resume_mode="exact_state", resume_state_dir=str(output / "resume_states/step_000001"),
                        output_dir=str(restored))
            self.assertEqual(training_loop.train(get_model_adapter(spec)), 0)
            file = "resume_states/step_000002/lora_model_0.safetensors"
            torch.testing.assert_close(load_file(output / file), load_file(restored / file), rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "Resume snapshot"):
                training_loop.train(get_model_adapter({**spec, "model_id": "other"}))
            changed = get_model_adapter(spec)
            model = changed.build_training_model(False).dit
            changed.format_version = "other_format"
            with self.assertRaisesRegex(ValueError, "format"):
                changed.load_lora(model, export)
