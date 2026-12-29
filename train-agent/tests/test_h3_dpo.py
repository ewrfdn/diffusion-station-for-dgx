"""CPU checks for the image's H3 objective. Torch is optional on the orchestration host."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / sub) for sub in ("docker/common", "docker/diffsynth")]

import diffsynth_h3_train as train
from contract_sdk import sha256_file

try:
    import h3_pair_loss as dpo
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file
    from torch.utils.checkpoint import checkpoint
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "safetensors"):
        raise
    torch = None


class Scheduler:
    training = True

    def __init__(self):
        self.sigmas = torch.tensor(dpo._SIGMAS)
        self.timesteps = self.sigmas * 1000
        self.draws = []

    def add_noise(self, z, noise, t):
        self.draws.append((noise, t))
        return (1 - t / 1000) * z + (t / 1000) * noise

    @staticmethod
    def training_target(z, noise, t):
        return noise - z


class TinyDiT(torch.nn.Module if torch else object):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Linear(4, 4).requires_grad_(False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False)})

    def forward(self, x, recompute):
        def block(t):
            return self.frozen(t) + self.lora_B.default(self.lora_A.default(t))

        return checkpoint(block, x, use_reentrant=False) if recompute else block(x)


class Accumulation:
    """Stub only Accelerate's accumulation scaling and synchronization, using a real DDP reducer."""

    def __init__(self, accumulation=1):
        self.steps = accumulation

    def backward(self, loss):
        (loss / self.steps).backward()

    @staticmethod
    def unwrap_model(model):
        return getattr(model, "module", model)

    @staticmethod
    def no_sync(model):
        return model.no_sync() if hasattr(model, "no_sync") else nullcontext()


def fixture(root, rank=None):
    torch.manual_seed(312)
    model = TinyDiT()
    path = root / "parent.safetensors"
    if rank is None or rank == 0:
        save_file({k: p for k, p in model.named_parameters() if p.requires_grad}, str(path), metadata={
            "model_profile_id": "h3", "format_version": "diffsynth_h3_v1", "lora_rank": "2", "lora_alpha": "1",
        })
    if rank is not None:
        dist.barrier()
    digest = sha256_file(path)
    spec = {
        "model_profile_id": "h3", "model_id": "base", "lora": {"rank": 2, "alpha": 1},
        "init_lora_path": str(path), "init_checkpoint_sha256": digest,
        "training": {"objective": "flow_dpo", "dpo_mode": "standard", "dpo_beta": 3.0,
                     "micro_batch_size": 1, "caption_dropout": 0, "timestep_weighting": "uniform",
                     "gradient_accumulation_steps": 2, "seed": 4},
        "preference": {"reference_lora_path": str(path), "reference_sha256": digest,
                       "pair_count": 9, "version_id": "pv1"},
    }
    reference = dpo.FrozenReference(model, spec)
    calls = []

    def model_fn(dit, latents, timestep, pdd_heads, use_gradient_checkpointing,
                 use_gradient_checkpointing_offload, **conditions):
        assert set(conditions) == set(dpo._CONDITIONS)
        assert timestep.dtype == torch.float32 and pdd_heads.num_heads == 6
        assert torch.is_grad_enabled() == use_gradient_checkpointing
        assert not use_gradient_checkpointing_offload
        calls.append(latents)
        return dit(latents, use_gradient_checkpointing)

    heads = torch.nn.Identity()
    heads.num_heads = 6
    wrapped = model if rank is None else torch.nn.parallel.DistributedDataParallel(model)
    pipe = SimpleNamespace(dit=wrapped, scheduler=Scheduler(), pdd_heads=heads, model_fn=model_fn, calls=calls)
    return pipe, reference, spec


def pair(i=0):
    gen = torch.Generator().manual_seed(1000 + i)
    cond = {key: torch.zeros(1) for key in dpo._CONDITIONS}
    examples = [({"input_latents": torch.randn((1, 4), generator=gen)}, cond, {}) for _ in range(2)]
    return dpo.pair_tensors({"chosen": examples[0], "rejected": examples[1]})


def spatial_pair():
    gen = torch.Generator().manual_seed(32)
    cond = {key: torch.zeros(1) for key in dpo._CONDITIONS}
    item = {side: ({"input_latents": torch.randn((1, 24, 1, 2, 4), generator=gen)}, cond, {})
            for side in ("chosen", "rejected")}
    item["mask"] = torch.tensor([1., 0., 0.25, 0., 0., 0., 0.5, 0.]).view(1, 1, 1, 2, 4)
    return dpo.pair_tensors(item)


def gradients(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])


def train_window(pipe, ref, cfg, ids):
    with torch.no_grad():
        ref.model.lora_A.default.weight.add_(0.2)
    accel = Accumulation(len(ids))
    for index, i in enumerate(ids):
        with accel.no_sync(pipe.dit) if index + 1 < len(ids) else nullcontext():
            tensors = spatial_pair() if cfg.get("dpo_mask_ratio") and i % 2 == 0 else pair(i)
            dpo.pair_backward(pipe, ref, accel, tensors, pair_id=f"p{i}", epoch=2, cfg=cfg)
    return gradients(pipe.dit)


def ddp_worker(rank, root):
    dist.init_process_group("gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2)
    try:
        for ratio in (0, 0.8):
            for mode in ("standard", "low_memory"):
                pipe, ref, spec = fixture(root, rank)
                cfg = dict(spec["training"], dpo_mode=mode, dpo_mask_ratio=ratio)
                grad = train_window(pipe, ref, cfg, [rank, rank + 2])
                torch.save(grad, root / f"{rank}-{mode}-{ratio}.pt")
                dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(torch, "requires torch and safetensors in the training image")
class H3FlowDPO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pipe, self.ref, self.spec = fixture(self.root)
        self.cfg = self.spec["training"]

    def run_pair(self, tensors, epoch=0):
        return dpo.pair_backward(self.pipe, self.ref, Accumulation(), tensors, pair_id="p0", epoch=epoch, cfg=self.cfg)

    def test_shared_draws_and_direction(self):
        chosen, rejected, cond = pair()
        dpo.check_schedule(self.pipe)
        stats = self.run_pair((chosen, rejected, cond))
        self.assertAlmostEqual(stats[6].item(), math.log(2), places=6)
        self.assertGreater(gradients(self.pipe.dit).norm().item(), 0)
        self.assertIsNone(self.pipe.dit.frozen.weight.grad)
        self.assertEqual(len(self.pipe.calls), 4)
        self.assertIs(self.pipe.calls[0], self.pipe.calls[2])
        self.assertIs(self.pipe.calls[1], self.pipe.calls[3])
        first, second = self.pipe.scheduler.draws
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        torch.optim.SGD(self.pipe.dit.parameters(), lr=0.01).step()
        torch.manual_seed(789)
        good = self.run_pair((chosen, rejected, cond))
        bad = self.run_pair((rejected, chosen, cond))
        self.assertGreater(good[5].item(), 0)
        torch.testing.assert_close(good[5], -bad[5])
        torch.testing.assert_close(stats[2:4], good[2:4])
        self.run_pair((chosen, rejected, cond), epoch=1)
        self.assertFalse(torch.equal(self.pipe.scheduler.draws[-1][0], first[0]))
        metrics = dpo.step_metrics(torch.stack([stats, good, bad]))
        self.assertAlmostEqual(metrics["positive_fraction"], 1 / 3)
        self.assertEqual(sum(metrics["bins"]), 3)

    def test_low_memory_matches_standard_after_policy_changes(self):
        expected = train_window(self.pipe, self.ref, self.cfg, [0, 1])
        pipe, ref, spec = fixture(self.root)
        cfg = dict(spec["training"], dpo_mode="low_memory")
        low = train_window(pipe, ref, cfg, [0, 1])
        self.assertEqual(len(pipe.calls), 12)
        torch.testing.assert_close(low, expected)

    def test_soft_mask_weights_all_four_errors_and_low_memory_replay(self):
        tensors = spatial_pair()
        chosen, rejected, _, mask = tensors
        with torch.no_grad():
            self.pipe.dit.lora_B.default.weight.add_(0.5)
        for ratio in (1.0, 0.8):
            self.cfg.update(dpo_mode="standard", dpo_mask_ratio=ratio, dpo_anchor_ratio=0.2)
            self.pipe.dit.zero_grad()
            stats = self.run_pair(tensors)
            grad = gradients(self.pipe.dit)
            eps, t = self.pipe.scheduler.draws[-1]
            with torch.no_grad():
                expected = []
                for model in (self.pipe.dit, self.ref):
                    for z in (chosen, rejected):
                        x = (1 - t / 1000) * z + (t / 1000) * eps
                        error = (model(x, False) - (eps - z)).square().mean(dim=1, keepdim=True)
                        local = (error * mask).sum() / mask.sum()
                        expected.append(ratio * local + (1 - ratio) * error.mean())
            torch.testing.assert_close(stats[:4], torch.stack(expected))
            self.assertGreater(grad.norm().item(), 0)
            self.cfg["dpo_mode"] = "low_memory"
            self.pipe.dit.zero_grad()
            torch.testing.assert_close(self.run_pair(tensors), stats)
            torch.testing.assert_close(gradients(self.pipe.dit), grad)

    def test_missing_mask_zero_ratio_and_white_mask_preserve_global_loss(self):
        tensors = spatial_pair()
        full = tensors[:3]
        expected = self.run_pair(full)
        grad = gradients(self.pipe.dit)
        for ratio, inputs in ((0.0, tensors), (0.8, full), (1.0, (*full, torch.ones_like(tensors[3])))):
            self.cfg["dpo_mask_ratio"] = ratio
            self.pipe.dit.zero_grad()
            torch.testing.assert_close(self.run_pair(inputs), expected, atol=0, rtol=0)
            torch.testing.assert_close(gradients(self.pipe.dit), grad)

    def test_mask_contract_and_resume_identity(self):
        original = dpo.validate_job(self.spec, 2)
        pref = self.spec["preference"]
        pref.update(mask_count=2, masks_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "Mask DPO"):
            dpo.validate_job(self.spec, 2)
        for ratio in (None, -0.1, 1.1, True, float("nan")):
            self.cfg["dpo_mask_ratio"] = ratio
            with self.assertRaisesRegex(ValueError, "Mask DPO"):
                dpo.validate_job(self.spec, 2)
        self.cfg["dpo_mask_ratio"] = 0
        zero = dpo.validate_job(self.spec, 2)
        self.cfg["dpo_mask_ratio"] = 0.8
        masked = dpo.validate_job(self.spec, 2)
        pref["masks_sha256"] = "b" * 64
        self.assertEqual(len({original, zero, masked, dpo.validate_job(self.spec, 2)}), 4)
        for invalid in ({"mask_count": 0}, {"mask_count": 10}, {"mask_count": True}, {"masks_sha256": ""}):
            with self.assertRaisesRegex(ValueError, "Mask DPO"):
                dpo.validate_job(dict(self.spec, preference={**pref, **invalid}), 2)
        del pref["mask_count"], pref["masks_sha256"]
        with self.assertRaisesRegex(ValueError, "Mask DPO"):
            dpo.validate_job(self.spec, 2)

    def test_anchor_scale_and_backward_agree(self):
        # Force the chosen hinge active. Compare analytic replay with autograd.
        with torch.no_grad():
            self.pipe.dit.lora_B.default.weight.add_(4.0)
        self.cfg.update(dpo_anchor_ratio=0.2, dpo_beta=10.0)
        stats = self.run_pair(pair())
        self.assertGreater(float(stats[0] - stats[2]), 0)
        self.assertAlmostEqual(stats[9].item(), float(stats[0] - stats[2]) * 0.5, places=6)
        torch.testing.assert_close(stats[6], torch.nn.functional.softplus(-stats[5]) + stats[9])
        grad = gradients(self.pipe.dit)
        self.pipe.dit.zero_grad()
        self.cfg["dpo_mode"] = "low_memory"
        torch.testing.assert_close(stats, self.run_pair(pair()))
        torch.testing.assert_close(grad, gradients(self.pipe.dit))

    def test_rotation_counts_real_visits_after_dropped_tails_and_resume(self):
        cfg = dict(self.cfg, dpo_timestep_sampling="stratified")
        plan = train.BatchPlan(9, 2, 1, 2, 42, 24, "test")
        def counter():
            return SimpleNamespace(plan=plan, dataset=SimpleNamespace(pairs=[(str(i),) for i in range(9)]),
                                   skipped={}, past_epochs=0)
        tracker = counter()
        bins = [[] for _ in range(9)]
        for epoch in range(24):
            if epoch == 9:
                tracker = counter()
            for rank in range(2):
                for (i,) in plan.rank_batches(epoch, rank):
                    visit = train.H3PreferenceAdapter.visit_index(tracker, str(i), epoch)
                    self.assertEqual(visit, len(bins[i]))
                    bins[i].append(dpo.timestep_bin(cfg, str(i), epoch, visit))
        for sequence in bins:
            self.assertGreaterEqual(len(sequence), 12)
            for start in range(0, len(sequence) - 5, 6):
                self.assertEqual(sorted(sequence[start:start + 6]), list(range(6)))

    def test_aggregates_per_bin_and_chosen_origin(self):
        rows = torch.tensor([[4., 5., 3., 3., 1., 6., 0.1, 4., 1., 0.01],
                             [1., 1., 1., 2., -1., -1., 1.3, 4., 0., 0.],
                             [1., 1., 1., 1., 0., 0., 0.7, 3., -1., 0.]])
        m = dpo.step_metrics(rows)
        self.assertEqual(m["by_bin"][4]["positive_fraction"], 0.5)
        self.assertEqual(m["by_bin"][0], {"pairs": 0})
        self.assertEqual(m["by_type"]["repair"]["saturated_fraction"], 1)
        self.assertEqual(m["by_type"]["original"]["delta_rejected"], -1)
        self.assertEqual(m["by_type"]["unknown"]["pairs"], 1)

    def test_frozen_parent_and_snapshot_policy_are_separate(self):
        reference = {key: v.clone() for key, v in self.ref.weights.items()}
        with torch.no_grad():
            self.pipe.dit.lora_A.default.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "Initial policy"):
            dpo.FrozenReference(self.pipe.dit, self.spec)
        updated = self.root / "new.safetensors"
        train._save_lora_safetensors(self.pipe.dit, updated, self.spec)
        for mode in ("exact_state", "weights_only"):
            self.spec.update(resume_mode=mode, resume_state_dir=str(self.root),
                             init_lora_path=str(updated), init_checkpoint_sha256=sha256_file(updated))
            dpo.validate_job(self.spec, 2)
            model = TinyDiT()
            dpo.load_policy(model, updated, self.spec)
            restored = dpo.FrozenReference(model, self.spec)
            torch.testing.assert_close(restored.weights, reference)
            torch.testing.assert_close(model.lora_A.default.weight, self.pipe.dit.lora_A.default.weight)
            self.assertEqual(set(train._extract_lora_state_dict(model)), set(reference))
        self.spec["lora"]["alpha"] = 2
        with self.assertRaisesRegex(ValueError, "metadata"):
            dpo.load_policy(self.pipe.dit, updated, self.spec)

    def test_reject_invalid_reference_schedule_and_training(self):
        for invalid in ({"dpo_beta": float("nan")}, {"dpo_beta": 0}, {"dpo_mode": "x"},
                        {"gradient_accumulation_steps": 5}, {"caption_dropout": 0.1}, {"micro_batch_size": 2}):
            with self.assertRaises(ValueError):
                dpo.validate_job(dict(self.spec, training={**self.cfg, **invalid}), 2)
        self.spec["preference"]["reference_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            dpo.validate_job(self.spec, 2)
        self.pipe.scheduler.timesteps[1] = 900
        with self.assertRaisesRegex(ValueError, "distilled"):
            dpo.check_schedule(self.pipe)

    def test_metrics_restart(self):
        path = self.root / "preference_metrics.jsonl"
        path.write_text("".join(json.dumps({"step": i}) + "\n" for i in range(1, 5)) + "{")
        dpo.reset_metrics(path, 2)
        self.assertEqual([json.loads(row)["step"] for row in path.read_text().splitlines()], [1, 2])

    @unittest.skipUnless(all(importlib.util.find_spec(lib) for lib in ("diffsynth", "peft")), "requires H3 runtime")
    def test_pinned_h3_six_heads_with_real_peft_and_checkpointing(self):
        from peft import LoraConfig, inject_adapter_in_model
        from test_h3_batch import cached_sample, tiny_pipeline

        pipe = tiny_pipeline(torch.bfloat16)
        train._apply_timestep_weighting(pipe.scheduler, "uniform")
        dpo.check_schedule(pipe)
        targets = ["qkv_proj", "fc2"]
        pipe.dit = inject_adapter_in_model(LoraConfig(r=2, lora_alpha=1, target_modules=targets), pipe.dit)
        for p in pipe.dit.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        train._attach_lora_output_dtype_hooks(pipe.dit)
        path = self.root / "h3.safetensors"
        train._save_lora_safetensors(pipe.dit, path, self.spec)
        self.spec["preference"]["reference_lora_path"] = str(path)
        ref = dpo.FrozenReference(pipe.dit, self.spec)
        shared, cond, _ = cached_sample(0, torch.bfloat16)
        rejected = {"input_latents": torch.randn_like(shared["input_latents"])}
        tensors = dpo.pair_tensors({"chosen": (shared, cond, {}), "rejected": (rejected, cond, {})})
        heads = []
        pipe.pdd_heads.register_forward_pre_hook(lambda _m, args: heads.append(args[1]))
        for k in range(6):
            with patch.object(torch, "randint", return_value=torch.tensor([k])):
                outputs = []
                for mode in ("standard", "low_memory"):
                    pipe.dit.zero_grad()
                    stats = dpo.pair_backward(pipe, ref, Accumulation(), tensors, pair_id="p", epoch=0,
                                              cfg=dict(self.cfg, dpo_mode=mode), check_initial=True)
                    outputs.append((stats, gradients(pipe.dit)))
                self.assertEqual(heads, [k] * 10)
                heads.clear()
                self.assertGreater(outputs[0][1].norm().item(), 0)
                torch.testing.assert_close(*outputs)

    @unittest.skipUnless(all(importlib.util.find_spec(lib) for lib in ("accelerate", "peft")), "requires PEFT/Accelerate")
    def test_real_peft_and_accelerate_resume_mid_epoch(self):
        """Run the production loop with a tiny replacement for the 33B pipeline and a synthetic feature cache."""
        from peft import LoraConfig, inject_adapter_in_model
        from safetensors.torch import load_file

        def base():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                return torch.nn.Sequential(torch.nn.Linear(4, 4)).requires_grad_(False)

        def create(**kwargs):
            scheduler = Scheduler()
            scheduler.set_timesteps = lambda *a, **kw: scheduler.draws.clear()
            heads = torch.nn.Identity()
            heads.num_heads = 6
            return SimpleNamespace(
                dit=base(), units=[], pdd_heads=heads, scheduler=scheduler,
                model_fn=lambda dit, latents, **kw: dit(latents.float()),
            )

        spec = self.spec
        spec.update(node_rank=0, world_size=1, output_dir=str(self.root), train_cache_dir=str(self.root),
                    components={"dit_subpath": "dit"}, resume_mode="none")
        spec["lora"]["target_modules"] = ["0"]
        self.cfg.update(epochs=1, dpo_mode="low_memory", dpo_anchor_ratio=0.1,
                        dpo_timestep_sampling="stratified", optimizer="adamw", weight_decay=0.01,
                        learning_rate=0.001, lr_scheduler="cosine", warmup_ratio=0.0,
                        save_every_steps=1, eval_every_steps=1, keep_last_snapshots=5)
        parent = inject_adapter_in_model(LoraConfig(r=2, lora_alpha=1, target_modules=["0"]), base())
        path = self.root / "native.safetensors"
        train._save_lora_safetensors(parent, path, spec, dtype=torch.bfloat16)
        spec.update(init_lora_path=str(path), init_checkpoint_sha256=sha256_file(path))
        spec["preference"].update(reference_lora_path=str(path), reference_sha256=sha256_file(path))
        seen = []

        class Dataset:
            def __init__(self, cache_dir, preference):
                self.n = preference["pair_count"]

            def __len__(self):
                return self.n

            def __getitem__(self, i):
                seen.append(i)
                c, r, cond = pair(i)
                return {"pair_id": str(i), "chosen": ({"input_latents": c}, cond, {}),
                        "rejected": ({"input_latents": r}, cond, {})}

        modules = {
            "pair_data": SimpleNamespace(PairDataset=Dataset),
            "diffsynth.diffusion": SimpleNamespace(FlowMatchSFTLoss=None),
            "diffsynth.pipelines.minimax_h3_image": SimpleNamespace(
                MiniMaxH3ImagePipeline=SimpleNamespace(from_pretrained=create),
                MiniMaxH3ImageUnit_PackedSequenceBuilder=object, ModelConfig=SimpleNamespace,
            ),
        }
        with patch.dict(sys.modules, modules), patch.object(train, "resolve_weight_paths", return_value="mock"):
            self.assertEqual(train._train(spec), 0)
            self.assertEqual(len(seen), 8)
            self.assertEqual(len(set(seen)), 8)
            tail = seen[4:]
            seen.clear()
            snapshots = self.root / "resume_states"
            final = snapshots / "step_000004" / "lora_model_0.safetensors"
            expected = {k: v.clone() for k, v in load_file(final).items()}
            spec.update(resume_mode="exact_state", init_lora_path=None, resume_state_dir=str(snapshots / "step_000002"))
            self.assertEqual(train._train(spec), 0)
            self.assertEqual(seen, tail)
            torch.testing.assert_close(load_file(final), expected, atol=0, rtol=0)
            metrics = (self.root / "preference_metrics.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(row)["step"] for row in metrics], [1, 2, 3, 4])
            self.cfg["dpo_beta"] *= 2
            with self.assertRaisesRegex(ValueError, "Batch plan changed"):
                train._train(spec)

    @unittest.skipUnless(torch and dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_two_rank_accumulation_and_replay_match_serial_gradient(self):
        torch.multiprocessing.spawn(ddp_worker, args=(self.root,), nprocs=2)
        # For the mixed collection rank 0 sees only masks and rank 1 only global pairs.
        for ratio in (0, 0.8):
            pipe, ref, spec = fixture(self.root)
            expected = train_window(pipe, ref, dict(spec["training"], dpo_mask_ratio=ratio), [0, 1, 2, 3])
            for mode in ("standard", "low_memory"):
                for rank in (0, 1):
                    result = torch.load(self.root / f"{rank}-{mode}-{ratio}.pt", weights_only=True)
                    torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
