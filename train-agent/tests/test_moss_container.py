"""Exercise the pinned MOSS implementation on CPU with reduced-width weights, no Hub access."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / folder) for folder in ("common", "diffsynth")]

import entrypoint
import training_loop
import val_precache
from model_adapter import get_model_adapter, get_training_adapter
from moss_image import (
    FEATURE_VERSION,
    MossImageCache,
    load_components,
    validate_features,
    validate_prompt,
)
from moss_image_generator import GenerationContext, generation_settings
from moss_image_train import TARGETS, MossImageTraining
from training_data import verify_training_inputs

RUNTIME = all(importlib.util.find_spec(k) for k in ("torch", "diffsynth", "peft", "accelerate", "safetensors"))
PROFILE = "moss_image_base"


def spec():
    return {
        "model_profile_id": PROFILE, "task_type": "train_dit", "job_id": "train", "model_id": "base",
        "model_precision": "bf16", "model_revision_sha256": "a" * 64, "feature_version": FEATURE_VERSION,
        "components": {"text_encoder_subpath": "text_encoder", "vae_subpath": "vae", "dit_subpath": "transformer"},
        "training": {"micro_batch_size": 1, "timestep_weighting": "model_default", "caption_dropout": 0.0},
        "lora": {"rank": 4, "alpha": 2.0, "target_modules": sorted(TARGETS)},
        "validation": {"enabled": True, "width": 272, "height": 256, "steps": 2, "cfg_scale": 3.0},
    }


def tiny_pipeline(depth=2):
    import torch
    from diffsynth.models.moss_image_dit import MOSSImageDiT
    from diffsynth.pipelines.moss_image import MOSSImagePipeline

    pipe = MOSSImagePipeline(device="cpu", torch_dtype=torch.bfloat16)
    pipe.dit = MOSSImageDiT(dim=16, ffn_dim=24, num_heads=1, num_layers=depth).to(torch.bfloat16)
    pipe.scheduler.set_timesteps(1000, training=True)
    return pipe


def prompt(n=3):
    import torch

    return {"prompt_embeds": torch.randn(1, n, 4096, dtype=torch.bfloat16),
            "prompt_embeds_mask": torch.ones(1, n, dtype=torch.bool)}


def sample():
    import torch

    return ({"input_latents": torch.randn(1, 128, 3, 5, dtype=torch.bfloat16),
             "feature_version": FEATURE_VERSION}, prompt(), {})


class MossContainerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_dispatch_and_validation(self):
        self.assertIsInstance(get_model_adapter({"model_profile_id": PROFILE}), MossImageCache)
        self.assertIsInstance(get_training_adapter(spec()), MossImageTraining)
        dpo = spec()
        dpo["training"].update(objective="flow_dpo", timestep_weighting="uniform")
        dpo["preference"] = {"pair_count": 1}
        self.assertFalse(get_training_adapter(dpo).use_empty_prompt)
        self.assertEqual(generation_settings({}), {
            "width": 1024, "height": 1024, "steps": 50, "cfg_scale": 3.0, "negative_prompt": "",
        })
        for field, change in (
            ("training", {"micro_batch_size": 2}), ("training", {"timestep_weighting": "uniform"}),
            ("training", {"objective": "typo"}), ("lora", {"target_modules": ["proj"]}),
            ("lora", {"target_modules": ["proj.q", "proj.q"]}), ("validation", {"width": 264}),
            ("validation", {"cfg_scale": 1.0, "negative_prompt": "blur"}), ("validation", {"cfg_scale": 11}),
            ("validation", {"image_conditioning": {"version": 1}}),
        ):
            cfg = spec()
            cfg[field].update(change)
            with self.subTest(field=field, change=change), self.assertRaises(ValueError):
                get_training_adapter(cfg)
        for updates in ({"text_encoder_precision": "fp8"}, {"feature_version": "old"}, {"model_precision": "fp8"},
                        {"checkpoint_format": "diffsynth_h3_v1"}, {"encoder_config": {"encoding_version": "other"}}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                get_training_adapter({**spec(), **updates})

    @unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
    def test_only_encoders_load_the_local_tokenizer(self):
        from diffsynth.pipelines.moss_image import MOSSImagePipeline

        components = spec()["components"]
        with patch.dict(os.environ), patch.object(MOSSImagePipeline, "from_pretrained") as load:
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer"):
                load_components(self.root, components, "text_encoder")
            for key in ("text_encoder", "tokenizer", "vae"):
                (self.root / key).mkdir()
            (self.root / "text_encoder/model.safetensors").touch()
            (self.root / "vae/weights.safetensors").touch()
            load_components(self.root, components, "text_encoder", "vae")
            self.assertEqual(load.call_args.kwargs["tokenizer_config"].path, str(self.root / "tokenizer"))
            self.assertEqual(len(load.call_args.kwargs["model_configs"]), 2)
            load_components(self.root, components, "vae")
            self.assertIsNone(load.call_args.kwargs["tokenizer_config"])
            self.assertEqual(len(load.call_args.kwargs["model_configs"]), 1)

    @unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
    def test_native_42_layer_checkpoint_is_usable_by_generation(self):
        import copy

        import torch
        from train_agent.plugins.backends.eval_runner import attach_checkpoint_lora

        cfg = spec()
        adapter = get_training_adapter(cfg)
        inference = tiny_pipeline(42)
        with patch.object(adapter, "build_pipeline", return_value=copy.deepcopy(inference)):
            trained = adapter.build_training_model(False)
        with torch.no_grad():
            for name, param in trained.dit.named_parameters():
                if ".lora_A." in name:
                    param.fill_(0.03125)
                elif ".lora_B." in name:
                    param.fill_(0.125)
        checkpoint = self.root / "step.safetensors"
        adapter.export_lora(trained.dit, checkpoint, dtype=torch.bfloat16, step=3)
        checkpoint_info = {**cfg["lora"], "job_id": "train", "step": 3}
        attach_checkpoint_lora(inference.dit, checkpoint, 1.0, checkpoint_info, profile_id=PROFILE,
                               model_revision_sha256=cfg["model_revision_sha256"])
        with torch.no_grad():
            for original, loaded in zip(trained.dit.layers, inference.dit.layers, strict=True):
                for target in TARGETS:
                    peft = original.get_submodule(target)
                    inputs = torch.ones(1, 2, peft.in_features, dtype=torch.bfloat16)
                    actual = loaded.get_submodule(target)(inputs)
                    self.assertFalse(torch.equal(actual, peft.base_layer(inputs)))
                    torch.testing.assert_close(actual, peft(inputs), atol=0, rtol=0)

    @unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
    def test_train_prompt_empty_and_validation_take_the_same_text_path(self):
        import torch
        from diffsynth.pipelines.moss_image import MOSSImagePipeline
        from PIL import Image

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.template_options = kwargs
                return "user " + messages[0]["content"]

            def __call__(self, text, **kwargs):
                self.options = kwargs
                ids = torch.tensor([[ord(c) for c in text]])
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        class Encoder(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache):
                return input_ids.unsqueeze(-1).expand(-1, -1, 4096)

        class Vae(torch.nn.Module):
            def encode(self, pixels):
                self.shape = pixels.shape
                return pixels[:, :1, ::16, ::16].expand(-1, 128, -1, -1)

        pipe = MOSSImagePipeline(device="cpu", torch_dtype=torch.bfloat16)
        pipe.tokenizer, pipe.text_encoder, pipe.vae = Tokenizer(), Encoder(), Vae()
        image = self.root / "image.png"
        Image.new("RGBA", (285, 301), (20, 40, 60, 80)).save(image)
        text = "河畔,\n山水"
        with (self.root / "data.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([["image", "prompt", "sample_id"], [image.name, text, "a"]])
        cfg = dict(spec(), task_type="precache_train", dataset_base_path=str(self.root), world_size=1,
                   dataset_metadata_path=str(self.root / "data.csv"), output_shard_dir=str(self.root / "shard"),
                   cache_root_dir=str(self.root), encode_empty_prompt=True,
                   resolution_profile={"mode": "max_pixels", "align_multiple": 16, "max_pixels": 1048576})
        with patch("moss_image.load_components", return_value=pipe):
            self.assertEqual(entrypoint._run_precache_train(cfg, self.root / "spec.json", self.root), 0)
            items = val_precache._encode_prompts_with_diffsynth({
                **cfg, "task_type": "precache_val",
                "prompts": [{"index": 0, "text": text}, {"index": 1, "text": ""}],
            })
        self.assertTrue(pipe.tokenizer.template_options["enable_thinking"])
        self.assertEqual(pipe.tokenizer.options["max_length"], 4096)
        self.assertEqual(pipe.vae.shape, (1, 3, 288, 272))
        row = torch.load(self.root / "shard/0/0.pth", weights_only=True)
        empty, = torch.load(self.root / "empty_prompt_embed.pt", weights_only=True)
        validate_features(row)
        self.assertEqual(row[0]["input_latents"].shape, (1, 128, 18, 17))
        torch.testing.assert_close(row[1]["prompt_embeds"], items[0]["prompt_embeds"])
        torch.testing.assert_close(empty["prompt_embeds"], items[1]["prompt_embeds"])
        with self.assertRaisesRegex(ValueError, "latents"):
            validate_features(({**row[0], "input_latents": row[0]["input_latents"][:, :64]}, *row[1:]))
        with self.assertRaisesRegex(ValueError, "mask"):
            validate_prompt({**row[1], "prompt_embeds_mask": row[1]["prompt_embeds_mask"].long()})
        with self.assertRaisesRegex(ValueError, "embeddings"):
            validate_prompt({**row[1], "prompt_embeds": torch.full_like(row[1]["prompt_embeds"], float("nan"))})

    @unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
    def test_cfg_sampling_preserves_skip_layer_and_training_schedule(self):
        import torch
        from diffsynth.pipelines.moss_image import MOSSImagePipeline

        class Decoder(torch.nn.Module):
            def decode(self, latents):
                return latents[:, :3].repeat_interleave(16, dim=2).repeat_interleave(16, dim=3)

        train = tiny_pipeline(depth=23)
        train.dit.train()
        adapter = get_training_adapter(spec())
        adapter.validate_empty_prompt({**prompt(2), "text": ""})
        inference = MOSSImagePipeline(device="cpu", torch_dtype=torch.bfloat16)
        inference.vae = Decoder()
        original = inference.units
        condition = prompt()
        with (patch("moss_image_train.load_components", return_value=inference),
              patch.object(inference, "model_fn", wraps=inference.model_fn) as forward,
              adapter.validation_context(train, train.dit) as ctx):
            self.assertIsInstance(ctx, GenerationContext)
            params = {**ctx.settings, "seed": 197}
            first = ctx.sample_image(params, condition)
            self.assertEqual((first.size, first.mode), ((272, 256), "RGB"))
            self.assertEqual([(c.kwargs["prompt_embeds"].size(1), c.kwargs.get("skip_layers"))
                              for c in forward.call_args_list], [(3, None), (2, (22,))] * 2)
            self.assertEqual(first.tobytes(), ctx.sample_image(params, condition).tobytes())
            with self.assertRaisesRegex(ValueError, "negative condition"):
                ctx.sample_image({**params, "negative_prompt": "blur"}, condition)
            self.assertIs(inference.units, original)
            self.assertFalse(inference.scheduler.training)
        self.assertTrue(train.dit.training)
        self.assertTrue(train.scheduler.training)
        self.assertEqual(len(train.scheduler.timesteps), 1000)

    @unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
    def test_sft_checkpoint_and_exact_resume(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file

        cache = self.root / "cache"
        shard = cache / "shard_0" / "0"
        shard.mkdir(parents=True)
        output = self.root / "output"
        cfg = dict(spec(), world_size=1, node_rank=0, output_dir=str(output), image_digest="sha256:" + "c" * 64,
                   train_cache_dir=str(cache), train_cache_key="key", train_cache_item_count=2, validation={"enabled": False})
        cfg["training"].update(epochs=1, gradient_accumulation_steps=1, optimizer="adamw", learning_rate=0.003,
                               weight_decay=0.0, lr_scheduler="constant", warmup_ratio=0.0,
                               save_every_steps=1, eval_every_steps=1)
        (self.root / "base").mkdir()
        (self.root / "base/manifest.json").write_text(json.dumps({
            "model_profile_id": PROFILE, "revision_sha256": cfg["model_revision_sha256"],
        }))
        (cache / ".verified").write_text("key")
        marker = {"model_profile_id": PROFILE, "cache_key": "key", "feature_version": FEATURE_VERSION}
        (cache / ".precache.json").write_text(json.dumps(marker))
        torch.save([{**prompt(2), "text": ""}], cache / "empty_prompt_embed.pt")
        for n in range(2):
            torch.save(sample(), shard / f"{n}.pth")
        old = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, old)
        with (patch.dict(os.environ, ACCELERATE_USE_CPU="true"),
              patch("training_loop.verify_training_inputs", side_effect=lambda s: verify_training_inputs(s, self.root)),
              patch("moss_image_train.load_components", side_effect=lambda *a, **kw: tiny_pipeline())):
            self.assertEqual(training_loop.train(get_training_adapter(cfg)), 0)
            checkpoint = output / "checkpoints/step_000002.safetensors"
            with safe_open(str(checkpoint), framework="pt") as weights:
                meta = weights.metadata()
                self.assertEqual(meta["source_step"], "2")
                self.assertEqual(meta["tensor_dtype"], "bf16")
                self.assertEqual(meta["format_version"], MossImageCache.format_version)
                self.assertEqual(len(weights.keys()), 2 * 2 * len(TARGETS))
                self.assertGreater(weights.get_tensor("layers.0.proj.q.lora_B.default.weight").abs().sum(), 0)
            cfg.update(resume_mode="exact_state", resume_from_step=1, output_dir=str(self.root / "resume"),
                       resume_state_dir=str(output / "resume_states/step_000001"))
            self.assertEqual(training_loop.train(get_training_adapter(cfg)), 0)
            file = "resume_states/step_000002/lora_model_0.safetensors"
            torch.testing.assert_close(load_file(output / file), load_file(self.root / "resume" / file), atol=0, rtol=0)
        (cache / ".precache.json").write_text(json.dumps({**marker, "dataset_purpose": "preference"}))
        with self.assertRaisesRegex(ValueError, "SFT feature cache"):
            get_training_adapter(cfg).training_data()
