"""Run the numeric tests with the image's DiffSynth checkout on PYTHONPATH. No weights or GPU needed."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / part) for part in ("common", "diffsynth")]

import diffsynth_h3_train as trainer
from diffsynth_h3_train import BatchPlan


class TestBatchPlan(unittest.TestCase):
    def test_h3_sft_packed_sizes_and_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(33):
                (Path(directory) / f"{i}.pth").touch()
            for size in (1, 2, 4, 8):
                with self.subTest(size=size):
                    spec = {
                        "model_profile_id": "minimax_h3_image", "train_cache_dir": directory, "world_size": 2,
                        "training": {"micro_batch_size": size, "gradient_accumulation_steps": 2, "epochs": 1},
                    }
                    adapter = trainer.make_adapter(spec)
                    self.assertEqual(adapter.packed, size > 1)
                    _, plan = adapter.training_data()
                    self.assertEqual((plan.effective_batch, plan.steps), (4 * size, 8 // size))
                    with self.assertRaisesRegex(ValueError, "input count"):
                        adapter.compute_loss(None, [None] * (size - 1))
                    with self.assertRaisesRegex(ValueError, "cache item count"):
                        trainer.make_adapter({**spec, "train_cache_item_count": 32}).training_data()
                    fp8 = trainer.make_adapter({**spec, "model_precision": "fp8"})
                    if size == 1:
                        self.assertEqual(fp8.training_data()[1], plan)
                    else:
                        with self.assertRaisesRegex(ValueError, "BF16"):
                            fp8.training_data()

    def test_same_coverage_and_exact_cursor(self):
        for n, b, k in [(1, 1, 8), (1, 2, 4), (1, 4, 2), (1, 8, 1), (2, 1, 4), (2, 2, 2), (2, 4, 1)]:
            plan = BatchPlan(9210, n, b, k, 42, 3, "manifest")
            self.assertEqual((plan.steps, plan.epochs * plan.steps), (1151, 3453))
            ids = []
            for rank in range(n):
                batches = plan.rank_batches(1, rank)
                self.assertEqual(plan.rank_batches(1, rank, 7 * k), batches[7 * k :])
                self.assertNotEqual(batches, plan.rank_batches(2, rank))
                self.assertTrue(all(len(batch) == b for batch in batches))
                ids.extend(idx for batch in batches for idx in batch)
            self.assertEqual((len(ids), len(set(ids))), (9208, 9208))
            self.assertEqual(plan.effective_batch, 8)

    def test_small_window_and_invalid_parameters(self):
        small = BatchPlan(11, 2, 2, 8, 42, 1, "cache")
        self.assertEqual((small.steps, small.accumulation, small.effective_batch), (1, 2, 8))
        for overrides in (
            {"samples": 3},
            {"micro_batch_size": 3},
            {"micro_batch_size": True},
            {"micro_batch_size": 1.5},
            {"gradient_accumulation_steps": 0},
            {"gradient_accumulation_steps": 257},
        ):
            with self.assertRaises(ValueError):
                replace(small, **overrides)
        legacy = BatchPlan(1, 2, 1, 4, 42, 1, "cache")
        self.assertEqual(legacy.rank_batches(0, 1), [[0]])

    def test_resume_rejects_changed_plan_even_at_equal_effective_batch(self):
        plan = BatchPlan(67, 2, 2, 2, 42, 3, "manifest")
        meta = {"step": 10, "epoch_index": 1, "micro_batch_in_epoch": 4}
        with self.assertRaises(ValueError):
            plan.check_resume(meta)
        replace(plan, micro_batch_size=1, gradient_accumulation_steps=4).check_resume(
            {**meta, "micro_batch_in_epoch": 8}
        )
        meta["batch_plan"] = plan.metadata()
        plan.check_resume(meta)
        for overrides in (
            {"world_size": 1, "gradient_accumulation_steps": 4},
            {"seed": 43},
            {"micro_batch_size": 1, "gradient_accumulation_steps": 4},
            {"cache_manifest": "other"},
        ):
            with self.assertRaises(ValueError):
                replace(plan, **overrides).check_resume(meta)
        with self.assertRaises(ValueError):
            plan.check_resume({**meta, "micro_batch_in_epoch": 3})


def tiny_pipeline(dtype):
    from diffsynth.models.minimax_h3_image_dit import (
        MiniMaxH3ImageDiT,
        MiniMaxH3ImagePDDHeads,
    )
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline

    pipe = MiniMaxH3ImagePipeline(device="cpu", torch_dtype=dtype)
    pipe.dit = (
        MiniMaxH3ImageDiT(
            num_layers=2,
            token_refiner_num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            attention_head_dim=8,
            ffn_hidden_size=32,
            text_dim=12,
            timestep_input_dim=8,
            time_embed_hidden_size=16,
            time_embed_dim=8,
            adaln_out_features=288,
            final_adaln_out_features=32,
            rope_inv_freq_len=1,
        )
        .to(dtype)
        .requires_grad_(False)
    )
    pipe.pdd_heads = MiniMaxH3ImagePDDHeads(hidden_size=16).requires_grad_(False)
    pipe.scheduler.set_timesteps(6, training=True, distilled=True)
    trainer._apply_timestep_weighting(pipe.scheduler, "pdd_balanced")
    return pipe


def cached_sample(i, dtype):
    import torch
    from diffsynth.pipelines.minimax_h3_image import (
        MiniMaxH3ImageUnit_PackedSequenceBuilder,
    )

    height, width, length = 4 + 2 * (i % 2), 6 + 2 * (i % 3), i + 2
    tags = torch.ones(length, dtype=torch.long)
    pos, tokens, image_idx, text_idx, _ = MiniMaxH3ImageUnit_PackedSequenceBuilder().build_packed_sequence(
        tags, [], height, width
    )
    shared = {"input_latents": torch.randn(1, 24, 1, height, width, dtype=dtype)}
    positive = {
        "prompt_embeds": torch.randn(length, 12, dtype=dtype),
        "text_token_tags": tags,
        "position_ids": pos.unsqueeze(0),
        "token_tags": tokens,
        "image_indices": image_idx,
        "text_indices": text_idx,
    }
    return shared, positive, {}


def run_tiny(rank, root, name, b, k, resume=None, n=1):
    import torch
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline

    if n > 1:
        os.environ.update(
            RANK=str(rank),
            WORLD_SIZE=str(n),
            LOCAL_RANK=str(rank),
            LOCAL_WORLD_SIZE=str(n),
            MASTER_ADDR="127.0.0.1",
            OMP_NUM_THREADS="1",
        )
        torch.distributed.init_process_group(
            "gloo", init_method=(root / name).as_uri(), rank=rank, world_size=n, timeout=timedelta(seconds=60)
        )
    output = root / f"{name}-{rank}"
    output.mkdir()
    (output / f"effective_config_rank{rank}.json").write_text("{}", encoding="utf-8")
    spec = {
        "model_id": "h3",
        "model_profile_id": "minimax_h3_image",
        "components": {"dit_subpath": "dit"},
        "world_size": n,
        "node_rank": rank,
        "output_dir": str(output),
        "train_cache_dir": str(root / "train_cache"),
        "train_cache_item_count": 8 * n + 1,
        "training_adapter_path": str(root / "adapter.safetensors") if b > 1 else None,
        "training": {
            "micro_batch_size": b,
            "gradient_accumulation_steps": k,
            "epochs": 1,
            "optimizer": "adamw",
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0,
            "caption_dropout": 0.45,
            "save_every_steps": 1,
            "eval_every_steps": 1,
        },
        "lora": {"rank": 4, "alpha": 2, "target_modules": ["qkv_proj", "fc2"]},
        "resume_mode": "exact_state" if resume else "none",
        "resume_state_dir": str(resume) if resume else None,
    }
    # Only weight resolution/loading is substituted. Exercise the real PEFT, Accelerate,
    # BF16 blocks, activation recomputation, optimizer, hooks and snapshot reader.
    torch.manual_seed(2)
    pipe = tiny_pipeline(torch.bfloat16)
    random.seed(2 + rank)
    torch.manual_seed(17 + rank)
    with (
        patch.dict(os.environ, ACCELERATE_USE_CPU="true"),
        patch.object(trainer, "resolve_weight_paths", return_value="toy.safetensors"),
        patch.object(
            MiniMaxH3ImagePipeline,
            "from_pretrained",
            return_value=pipe,
        ),
    ):
        assert trainer._train(spec) == 0
    if rank:
        from safetensors.torch import load_file

        # With distinct noise, captions and samples, agreement requires DDP synchronization.
        worker = trainer._extract_lora_state_dict(pipe.dit.module.dit)
        states = root / f"{name}-0/resume_states"
        latest = json.loads((states / "latest.json").read_text(encoding="utf-8"))
        master = load_file(str(states / latest["state_dir"] / "lora_model_0.safetensors"))
        assert worker.keys() == master.keys()
        for key, weights in worker.items():
            torch.testing.assert_close(weights, master[key], atol=0, rtol=0)
    return output


HAS_RUNTIME = all(importlib.util.find_spec(pkg) is not None for pkg in ("torch", "diffsynth", "peft", "accelerate"))


@unittest.skipUnless(HAS_RUNTIME, "requires the H3 training image or equivalent CPU dependencies")
class TestPackedH3(unittest.TestCase):
    def test_real_loop_resume_and_legacy_export(self):
        self.check_loop(1)

    def test_two_rank_ddp_resume(self):
        import torch

        if not torch.distributed.is_gloo_available():
            self.skipTest("requires Gloo")
        self.check_loop(2)

    def check_loop(self, n):
        import torch
        from safetensors.torch import load_file, save_file

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cache = root / "train_cache"
        cache.mkdir()
        torch.manual_seed(9)
        for i in range(8 * n + 1):
            torch.save(cached_sample(i, torch.bfloat16), cache / f"{i}.pth")
        torch.save(
            [
                {
                    "prompt_embeds": torch.randn(1, 12),
                    "text_token_tags": torch.ones(1, dtype=torch.long),
                }
            ],
            cache / "empty_prompt_embed.pt",
        )
        adapter = root / "adapter.safetensors"
        save_file(
            {
                "blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(2, 16) * 0.01,
                "blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(48, 2) * 0.01,
            },
            str(adapter),
        )

        def run(name, b, k, resume=None):
            if n == 1:
                return run_tiny(0, root, name, b, k, resume)
            torch.multiprocessing.spawn(run_tiny, args=(root, name, b, k, resume, n), nprocs=n)
            return root / f"{name}-0"

        def metrics(folder):
            return [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]

        full = run("full", 2, 2)
        self.assertEqual([x["step"] for x in metrics(full)], [1, 2])
        resumed = run("resumed", 2, 2, full / "resume_states/step_000001")
        for key in ("step", "loss", "ema_loss", "lr", "epoch"):
            self.assertEqual(metrics(full)[-1][key], metrics(resumed)[0][key])
        state = "resume_states/step_000002/lora_model_0.safetensors"
        uninterrupted, restored = (
            load_file(str(full / state)),
            load_file(str(resumed / state)),
        )
        self.assertTrue(uninterrupted)
        self.assertEqual(uninterrupted.keys(), restored.keys())
        for key, weights in uninterrupted.items():
            self.assertEqual(weights.dtype, torch.float32)
            torch.testing.assert_close(weights, restored[key], rtol=0, atol=0)
        if n == 2:
            self.assertTrue((full / "resume_states/step_000001/random_states_1.pkl").is_file())
        else:
            legacy = run("legacy", 1, 4)
            for folder in (full, legacy):
                exported = load_file(str(folder / "checkpoints/step_000002.safetensors"))
                self.assertEqual(exported.keys(), uninterrupted.keys())
                self.assertTrue(all(x.dtype == torch.bfloat16 for x in exported.values()))
        for size in ((4, 8) if n == 2 else (2, 4, 8)):
            tiny = run(f"short-{size}", size, 8)
            plan = json.loads((tiny / "effective_config_rank0.json").read_text())["batch_plan"]
            self.assertEqual((plan["actual_accumulation_steps"], plan["effective_batch_size"]), (8 // size, 8 * n))
            self.assertEqual(len(metrics(tiny)), 1)

    def test_single_forward_and_isolation_after_dropout(self):
        import torch
        from diffsynth.pipelines.minimax_h3_image import (
            MiniMaxH3ImageUnit_PackedSequenceBuilder,
        )
        from h3_packed import PackedH3, check_layout, packed_losses

        torch.manual_seed(23)
        pipe = tiny_pipeline(torch.float32)
        pipe.dit = PackedH3(pipe.dit)
        builder = MiniMaxH3ImageUnit_PackedSequenceBuilder()
        empty = {
            "prompt_embeds": torch.randn(1, 12),
            "text_token_tags": torch.ones(1, dtype=torch.long),
        }
        with patch.object(trainer.random, "random", side_effect=[0.0, 0.9]):
            items = [trainer._sample_inputs(cached_sample(i, torch.float32), empty, 0.5, builder) for i in range(2)]
        self.assertEqual([len(x["prompt_embeds"]) for x in items], [1, 3])
        for item in items:
            check_layout(item)
        with self.assertRaises(ValueError):
            check_layout({**items[0], "image_indices": items[1]["image_indices"]})
        items[0]["max_timestep_boundary"] = 1 / 6
        items[1]["min_timestep_boundary"] = 5 / 6
        calls, predictions = [], []
        pipe.dit.dit.blocks[0].register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        pipe.dit.register_forward_hook(lambda _m, _args, out: predictions.append(out[0]))
        torch.manual_seed(17)
        first = packed_losses(pipe, items)
        self.assertEqual(calls, [sum(len(x["token_tags"]) for x in items)])
        items[1]["input_latents"].mul_(10)
        items[1]["prompt_embeds"].zero_()
        items[1].update(min_timestep_boundary=0, max_timestep_boundary=1 / 6)
        torch.manual_seed(17)
        second = packed_losses(pipe, items)
        torch.testing.assert_close(predictions[0], predictions[1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(first[0], second[0])
        self.assertNotEqual(first[1].item(), second[1].item())

    def test_eight_images_match_upstream_loss_gradients_and_update(self):
        import torch

        for dtype in [torch.float32, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                self.compare_updates(dtype)

    def compare_updates(self, dtype):
        import torch
        from diffsynth.diffusion import FlowMatchSFTLoss
        from h3_packed import packed_losses
        from peft import LoraConfig, inject_adapter_in_model

        torch.manual_seed(31)
        pipe = tiny_pipeline(dtype)
        base = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=2, target_modules=["qkv_proj", "fc2"]), pipe.dit)
        params = [p for p in base.parameters() if p.requires_grad]
        for param in params:
            param.data = param.data.float()
        trainer._attach_lora_output_dtype_hooks(base)
        initial = [p.detach().clone() for p in params]
        samples = [trainer._sample_inputs(cached_sample(i, dtype), None, 0, None) for i in range(8)]

        def run(b):
            adapter = trainer.make_adapter({"training": {"micro_batch_size": b}})
            pipe.dit = adapter.wrap_dit(base)
            self.assertIs(adapter.unwrap_dit(pipe.dit), base)
            opt = torch.optim.AdamW(params, lr=3e-5)
            opt.zero_grad()
            torch.manual_seed(7)
            losses = []
            for i in range(0, 8, b):
                batch = (
                    FlowMatchSFTLoss(pipe, **samples[i]).view(1)
                    if b == 1
                    else packed_losses(pipe, samples[i : i + b])
                )
                losses.extend(batch.detach().tolist())
                (batch.mean() / (8 // b)).backward()
            gradients = torch.cat([p.grad.flatten() for p in params])
            torch.nn.utils.clip_grad_norm_(params, 1)
            opt.step()
            return (
                torch.tensor(losses),
                gradients,
                torch.cat([p.detach().flatten() for p in params]),
            )

        reference = run(1)
        for size in (2, 4, 8):
            with self.subTest(size=size):
                with torch.no_grad():
                    for param, original in zip(params, initial):
                        param.copy_(original)
                result = run(size)
                for key, actual, expected in zip(("loss", "gradient", "weight"), result, reference):
                    print(f"{dtype} B={size} {key} max abs diff = {(actual - expected).abs().max().item():.3g}")
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
