"""Qwen cached generation against the pinned pipeline, without downloading a base."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / part) for part in ("common", "diffsynth")]

from model_adapter import get_training_adapter
from qwen_image_21_generator import (
    GenerationContext,
    encode_negative,
    generation_settings,
)
from test_qwen_training_adapter import RUNTIME, conditioning, spec, tiny_pipeline


class QwenSamplingTests(unittest.TestCase):
    def test_guidance_checks_and_defaults(self):
        default = generation_settings({})
        self.assertEqual((default["steps"], default["cfg_scale"], default["width"]), (40, 1, 1024))
        self.assertIsNone(encode_negative(Path("."), {}, default))
        self.assertEqual(generation_settings({"inference_steps": 17})["steps"], 17)
        for item in ({"cfg_scale": 0}, {"cfg_scale": 11}, {"steps": True}, {"steps": 101},
                     {"width": 1080}, {"negative_prompt": "blur"}, {"cfg_scale": 3, "negative_prompt": "x" * 4001}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                generation_settings(item)

    @unittest.skipUnless(RUNTIME, "requires DiffSynth and torch")
    def test_cfg_and_fresh_kv_per_candidate(self):
        import torch

        class Decoder(torch.nn.Module):
            def decode(self, data, **kwargs):
                return data[:, :4].repeat_interleave(16, dim=2).repeat_interleave(16, dim=3)

        torch.manual_seed(8)
        pipe = tiny_pipeline()
        pipe.dit.eval()
        pipe.vae = Decoder()
        original = pipe.units
        pos = conditioning()
        neg = {**conditioning(3), "text": "blur"}
        pipe.negative_condition = neg
        ctx = GenerationContext(pipe, pipe.units, pipe.device, pipe.torch_dtype, {})
        params = {"seed": 4321, "width": 256, "height": 288, "steps": 2, "cfg_scale": 1}
        calls = []
        forward = pipe.model_fn

        def observe(**kwargs):
            calls.append((kwargs["prompt_embeds"].size(1), kwargs["kv_cache"]))
            return forward(**kwargs)

        with (patch.dict(sys.modules, {"h3_image_generator": None, "diffsynth_h3_train": None}),
              patch.object(pipe, "model_fn", observe)):
            first = ctx.sample_image(params, pos)
            self.assertEqual(first.mode, "RGBA")
            self.assertEqual(first.size, (256, 288))
            self.assertEqual([length for length, _ in calls], [5, 5])
            self.assertIs(calls[0][1], calls[1][1])
            guided = {**params, "cfg_scale": 2.5, "negative_prompt": "blur"}
            second = ctx.sample_image(guided, pos)
            self.assertEqual([length for length, _ in calls[2:]], [5, 3, 5, 3])
            self.assertIsNot(calls[2][1], calls[3][1])
            self.assertIsNot(calls[2][1], calls[0][1])
            self.assertNotEqual(first.tobytes(), second.tobytes())
            again = ctx.sample_image(guided, pos)
            self.assertEqual(second.tobytes(), again.tobytes())
            self.assertIsNot(calls[2][1], calls[6][1])
            with self.assertRaisesRegex(ValueError, "negative condition"):
                ctx.sample_image({**guided, "negative_prompt": "contrast"}, pos)
            self.assertIs(pipe.units, original)

    @unittest.skipUnless(RUNTIME, "requires DiffSynth and torch")
    def test_validation_reuses_only_this_jobs_negative(self):
        import torch

        args = spec()
        args.update(model_id="fake", components={})
        args["validation"].update(parallel_generation=True, cfg_scale=4.0)
        empty = {**conditioning(3), "text": ""}
        params = generation_settings(args["validation"])
        self.assertIs(encode_negative(Path("."), {}, params, empty=empty), empty)
        args["validation"]["negative_prompt"] = "blur"
        adapter = get_training_adapter(args)
        adapter.validate_empty_prompt(empty)
        pipe = tiny_pipeline()
        negative = {**conditioning(4), "text": "blur"}
        val = tiny_pipeline()
        val.vae = torch.nn.Identity()
        with (patch.object(adapter, "_load_component", return_value=val),
              patch("qwen_image_21_train.encode_negative", return_value=negative) as encode):
            for _ in range(2):
                val.vae = torch.nn.Identity()
                with adapter.validation_context(pipe, pipe.dit) as context:
                    self.assertIs(context.pipe.negative_condition, negative)
            encode.assert_called_once()
        self.assertIsNone(get_training_adapter(spec()).negative)

    @unittest.skipUnless(RUNTIME, "requires DiffSynth and torch")
    def test_training_uses_per_image_negatives_without_loading_the_text_encoder(self):
        import torch

        args = spec()
        args["validation"].update(cfg_scale=2, negative_prompt="blur", parallel_generation=False,
                                  image_conditioning={"version": 1, "width": 256, "height": 256, "negative_prompt": "blur"})
        adapter = get_training_adapter(args)
        pipe = tiny_pipeline()
        with (patch.object(adapter, "_load_component", autospec=True) as load,
              patch("qwen_image_21_train.encode_negative") as encode):
            for _ in range(2):
                val = tiny_pipeline()
                val.vae = torch.nn.Identity()
                load.return_value = val
                with adapter.validation_context(pipe, pipe.dit) as context:
                    self.assertIsNone(context.pipe.negative_condition)
                    self.assertEqual(context.settings["negative_prompt"], "blur")
            encode.assert_not_called()
        self.assertIsNone(adapter.negative)

    @unittest.skipUnless(RUNTIME, "requires DiffSynth, torch and PEFT")
    def test_checkpoint_records_actual_step_targets_and_dtype(self):
        import torch
        from safetensors import safe_open

        args = spec()
        args["job_id"] = "train_test"
        adapter = get_training_adapter(args)
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(adapter, "build_pipeline", return_value=tiny_pipeline())):
            dit = adapter.build_training_model(False).dit
            for dtype, name in ((torch.bfloat16, "bf16"), (None, "float32")):
                path = Path(folder) / (name + ".safetensors")
                adapter.export_lora(dit, path, dtype=dtype, step=8)
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    meta = f.metadata()
                    self.assertEqual(json.loads(meta["target_modules"]), args["lora"]["target_modules"])
                    self.assertEqual(meta["source_job_id"], "train_test")
                    self.assertEqual(meta["source_step"], "8")
                    self.assertEqual(meta["tensor_dtype"], name)
