"""Numerical contract with the pinned, reduced-width Qwen-Image-2.1 transformer."""
from __future__ import annotations

import copy
import importlib.util
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / part) for part in ("common", "diffsynth")]

from model_adapter import get_training_adapter
from qwen_image_21 import FEATURE_VERSION, PROMPT_FIELDS
from qwen_image_21_train import TARGETS, QwenImage21Training
from training_data import BatchPlan

RUNTIME = all(importlib.util.find_spec(k) for k in ("torch", "peft", "diffsynth", "accelerate"))


def spec():
    return {
        "task_type": "train_dit", "model_profile_id": "qwen_image_21", "model_precision": "bf16",
        "model_revision_sha256": "a" * 64, "feature_version": FEATURE_VERSION,
        "training": {"micro_batch_size": 1, "caption_dropout": 0, "timestep_weighting": "model_default"},
        "lora": {"rank": 4, "alpha": 2, "target_modules": sorted(TARGETS)},
        "validation": {"enabled": True, "width": 256, "height": 256, "steps": 2, "cfg_scale": 1.0},
    }


def tiny_pipeline():
    import torch
    from diffsynth.models.qwen_image_21_dit import QwenImage21DiT
    from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline

    pipe = QwenImage21Pipeline(device="cpu", torch_dtype=torch.bfloat16)
    pipe.dit = QwenImage21DiT(num_layers=2, num_attention_heads=2, attention_head_dim=16,
                              axes_dims_rope=(4, 6, 6)).to(torch.bfloat16)
    pipe.scheduler.set_timesteps(1000, training=True)
    return pipe


def conditioning(n=5):
    import torch

    return {"prompt_embeds": torch.randn(1, n, 4096, dtype=torch.bfloat16), "prompt_embeds_mask": None,
            "edit_image_pad_mask": torch.zeros(1, n, dtype=torch.bool)}


class QwenTrainingTests(unittest.TestCase):
    def test_multi_image_plans_and_resume_cursors(self):
        for size in (1, 2, 4, 8):
            args = spec()
            args["training"]["micro_batch_size"] = size
            self.assertEqual(get_training_adapter(args).batch_size, size)
            for nodes in (1, 2):
                with self.subTest(size=size, nodes=nodes):
                    plan = BatchPlan(7163, nodes, size, 4, 177, 3, "1080p_ar")
                    updates = 7163 // (nodes * size * 4)
                    self.assertEqual((plan.steps, plan.effective_batch), (updates, nodes * size * 4))
                    ordered = []
                    for rank in range(nodes):
                        batches = plan.rank_batches(1, rank)
                        self.assertEqual(batches[4:], plan.rank_batches(1, rank, 4))
                        self.assertTrue(all(len(b) == size for b in batches))
                        ordered.extend(i for b in batches for i in b)
                    self.assertEqual(len(ordered), updates * plan.effective_batch)
                    self.assertEqual(len(set(ordered)), len(ordered))
                    meta = {"step": updates + 1, "epoch_index": 1, "micro_batch_in_epoch": 4,
                            "batch_plan": plan.metadata()}
                    plan.check_resume(meta)
                    with self.assertRaises(ValueError):
                        plan.check_resume({**meta, "batch_plan": {**plan.metadata(), "micro_batch_size": size * 2}})

    @unittest.skipUnless(RUNTIME, "requires pinned DiffSynth and torch")
    def test_multi_image_loss_and_gradients_match_isolated_samples(self):
        import torch
        from diffsynth.diffusion import FlowMatchSFTLoss

        for size in (2, 4, 8):
            with self.subTest(size=size):
                torch.manual_seed(721)
                args = spec()
                args["training"]["micro_batch_size"] = size
                adapter = get_training_adapter(args)
                with patch.object(adapter, "build_pipeline", return_value=tiny_pipeline()):
                    packed = adapter.build_training_model(False)
                direct = copy.deepcopy(packed)
                original = packed.dit
                packed.dit = adapter.wrap_dit(original)
                self.assertIs(adapter.unwrap_dit(packed.dit), original)
                items = []
                for i in range(size):
                    prompt = conditioning(i + 3)
                    if i % 2:
                        mask = torch.ones((1, i + 3), dtype=torch.long)
                        mask[0, 1] = 0
                        prompt["prompt_embeds_mask"] = mask
                    latent = torch.randn(1, 64, 4 + 2 * (i % 3), 6 - 2 * (i % 2), dtype=torch.bfloat16)
                    sample = ({"feature_version": FEATURE_VERSION, "input_latents": latent}, prompt, {})
                    items.append(adapter.prepare_inputs(sample, None))

                calls = []
                packed.dit.register_forward_hook(lambda *_, seen=calls: seen.append(1))
                torch.manual_seed(197)
                loss = adapter.compute_loss(packed, items)
                loss.backward()
                self.assertEqual(calls, [1])
                torch.manual_seed(197)
                reference = torch.stack([FlowMatchSFTLoss(direct, **item) for item in items]).mean()
                reference.backward()
                torch.testing.assert_close(loss, reference, rtol=0.002, atol=1e-5)

                def grads(model):
                    return torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])

                actual, expected = grads(original), grads(direct.dit)
                self.assertGreater(expected.norm().item(), 0)
                # BF16 matrix reductions have a different order for a packed forward.
                self.assertLess(((actual - expected).norm() / expected.norm()).item(), 0.02)

    def test_reject_unsupported_inputs(self):
        adapter = get_training_adapter(spec())
        self.assertIsInstance(adapter, QwenImage21Training)
        self.assertTrue(adapter.find_unused_parameters)
        for field, updates in [
            ("training", {"timestep_weighting": "uniform"}), ("training", {"micro_batch_size": 3}),
            ("training", {"micro_batch_size": 16}), ("training", {"micro_batch_size": True}),
            ("training", {"objective": "flow_dpo"}), ("lora", {"target_modules": ["attn.qkv_proj"]}),
            ("lora", {"target_modules": []}), ("validation", {"negative_prompt": "blur"}),
            ("validation", {"cfg_scale": 11}), ("validation", {"width": 1080}),
        ]:
            args = spec()
            args[field].update(updates)
            with self.subTest(args=updates), self.assertRaises(ValueError):
                get_training_adapter(args)

    @unittest.skipUnless(RUNTIME, "requires pinned DiffSynth and torch")
    def test_forward_gradient_and_update_equal_direct_flow_matching(self):
        import torch
        from diffsynth.diffusion import FlowMatchSFTLoss

        torch.manual_seed(71)
        adapter = get_training_adapter(spec())
        with patch.object(adapter, "build_pipeline", return_value=tiny_pipeline()):
            pipe = adapter.build_training_model(False)
        # Compare the new cached path (with checkpointing) to direct upstream loss without recomputation.
        direct = copy.deepcopy(pipe)
        latents = torch.randn(1, 64, 4, 6, dtype=torch.bfloat16)
        prompt = conditioning()
        sample = ({"feature_version": FEATURE_VERSION, "input_latents": latents}, prompt, {})
        frozen = {k: v.clone() for k, v in pipe.dit.named_parameters() if not v.requires_grad}
        before = {k: v.clone() for k, v in pipe.dit.named_parameters() if v.requires_grad}
        self.assertEqual(len(before), 2 * 7 * 2)
        self.assertTrue(all(p.dtype == torch.float32 for p in before.values()))
        outputs = []
        for model, cached in ((direct, False), (pipe, True)):
            trainable = [p for p in model.dit.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0)
            forward = model.model_fn
            prediction = []

            def observe(_fn=forward, _pred=prediction, **kwargs):
                result = _fn(**kwargs)
                _pred.append(result.detach())
                return result

            model.model_fn = observe
            torch.manual_seed(2026)
            if cached:
                loss = adapter.compute_loss(model, [adapter.prepare_inputs(sample, None)])
            else:
                loss = FlowMatchSFTLoss(model, input_latents=latents, **prompt)
            loss.backward()
            grads = [p.grad.clone() for p in trainable]
            self.assertTrue(any(g.count_nonzero() for g in grads))
            optimizer.step()
            outputs.append((prediction[0], loss.detach(), grads, trainable))
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        for k, v in pipe.dit.named_parameters():
            if not v.requires_grad:
                torch.testing.assert_close(v, frozen[k], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in pipe.dit.named_parameters() if v.requires_grad))

    @unittest.skipUnless(RUNTIME, "requires pinned DiffSynth and torch")
    def test_dropout_replaces_all_text_fields_and_hot_start_roundtrip(self):
        import torch

        args = spec()
        args["training"]["caption_dropout"] = 0.5
        args["lora"]["target_modules"] = ["attn.to_q"]
        adapter = get_training_adapter(args)
        empty = conditioning(2)
        prompt = conditioning(9)
        prompt["prompt_embeds_mask"] = torch.ones(1, 9, dtype=torch.int64)
        shared = {"input_latents": torch.randn(1, 64, 4, 4, dtype=torch.bfloat16), "feature_version": FEATURE_VERSION}
        with patch.object(random, "random", return_value=0.1):
            inputs = adapter.prepare_inputs((shared, prompt, {}), empty)
        self.assertIs(inputs["input_latents"], shared["input_latents"])
        for key in PROMPT_FIELDS:
            self.assertIs(inputs[key], empty[key])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "init.safetensors"
            with patch.object(adapter, "build_pipeline", side_effect=lambda _: tiny_pipeline()):
                a = adapter.build_training_model(False).dit
                b = adapter.build_training_model(False).dit
            adapter.export_lora(a, path)
            adapter.load_lora(b, path)
            pa = {k: v for k, v in a.named_parameters() if v.requires_grad}
            self.assertEqual(len(pa), 4)
            torch.testing.assert_close(pa, {k: v for k, v in b.named_parameters() if v.requires_grad})
            args["lora"]["alpha"] = 3
            with self.assertRaisesRegex(ValueError, "alpha"):
                adapter.load_lora(b, path)

    @unittest.skipUnless(RUNTIME, "requires pinned DiffSynth and torch")
    def test_validation_failure_does_not_touch_training_state(self):
        import numpy as np
        import torch

        adapter = get_training_adapter(spec())
        pipe = tiny_pipeline()
        vae_pipe = tiny_pipeline()
        vae_pipe.vae = torch.nn.Identity()
        dit = pipe.dit
        pipe.dit = torch.nn.Sequential(dit)
        trainer = pipe.dit
        scheduler = pipe.scheduler
        py, np_state, rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with (patch.object(adapter, "_load_component", return_value=vae_pipe),
              self.assertRaisesRegex(RuntimeError, "injected"),
              adapter.validation_context(pipe, dit) as context):
            random.random()
            np.random.random()
            torch.rand(5)
            self.assertFalse(dit.training)
            self.assertIs(context.pipe.dit, dit)
            self.assertIsNot(context.pipe.scheduler, scheduler)
            raise RuntimeError("injected")
        self.assertTrue(dit.training)
        self.assertIs(pipe.dit, trainer)
        self.assertIs(pipe.scheduler, scheduler)
        self.assertIsNone(vae_pipe.vae)
        self.assertEqual(random.getstate(), py)
        np.testing.assert_equal(np_state, np.random.get_state())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
