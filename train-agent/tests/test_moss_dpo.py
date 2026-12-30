"""MOSS preferences through the real DiffSynth DiT, PEFT and Accelerate on CPU."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / folder) for folder in ("common", "diffsynth")]

from contract_sdk import sha256_file
from moss_image_dpo import MossImageDPO, draw_timestep
from test_moss_container import (
    PROFILE,
    RUNTIME,
    get_training_adapter,
    sample,
    spec,
    tiny_pipeline,
    training_loop,
)
from train_agent.master.orchestrator import JobOrchestrator
from train_agent.models import TrainingHyperParams
from training_data import verify_training_inputs


def _base(*args, **kwargs):
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        return tiny_pipeline()


def _fixture(root, *, count=4):
    import torch
    from PIL import Image

    cfg = spec()
    cfg.update(
        world_size=1,
        node_rank=0,
        image_digest="sha256:" + "a" * 64,
        train_cache_item_count=2 * count,
        train_cache_key="3" * 16,
        validation={"enabled": False},
        checkpoint_format=MossImageDPO.format_version,
    )
    model = root / cfg["model_id"]
    model.mkdir()
    (model / "manifest.json").write_text(
        json.dumps(
            {
                "model_profile_id": PROFILE,
                "revision_sha256": cfg["model_revision_sha256"],
            }
        )
    )
    parent = root / "sft.safetensors"
    adapter = get_training_adapter(cfg)
    with patch("moss_image_train.load_components", _base):
        adapter.export_lora(adapter.build_training_model(False).dit, parent, dtype=torch.bfloat16, step=4)
    cache = root / "cache"
    csv_hashes = []
    for rank in range(2):
        (cache / f"shard_{rank}/0").mkdir(parents=True)
        path = cache / f"metadata_shard_{rank}.csv"
        path.write_text(f"shard {rank}")
        csv_hashes.append(sha256_file(path))
    key = cfg["train_cache_key"]
    (cache / ".verified").write_text(key)
    (cache / ".precache.json").write_text(
        json.dumps(
            {
                "cache_key": key,
                "csv_sha256": csv_hashes,
                "dataset_purpose": "preference",
                "feature_version": cfg["feature_version"],
                "model_profile_id": PROFILE,
            }
        )
    )
    index = {
        "cache_key": key,
        "csv_sha256": csv_hashes,
        "dataset_id": "ds",
        "train_cache_id": cache.name,
        "archived_csvs": True,
        "schema_version": 1,
        "samples": {},
        "masks": {},
    }
    mask = Image.new("L", (80, 48))
    mask.paste(255, (0, 0, 16, 48))
    stream = io.BytesIO()
    mask.save(stream, format="PNG")
    masks = root / "masks.tar"
    masks.write_bytes(stream.getvalue())
    rows = []
    for i in range(count):
        a, b = sample(), sample()
        ids = [f"{i * 2 + j:06d}" for j in (1, 2)]
        for rank, sid in enumerate(ids):
            path = cache / f"shard_{rank}/0/{i}.pth"
            torch.save((a[0] if rank == 0 else b[0], a[1], {}), path)
            index["samples"][sid] = {
                "shard": rank,
                "row": i,
                "sha256": sha256_file(path),
                "prompt_sha256": f"{i:064x}",
                "is_repair": bool(i % 2),
            }
        row = {
            "pair_id": f"p{i}",
            "split": "train",
            "group_id": "g",
            "prompt_sha256": f"{i:064x}",
            "chosen_id": ids[0],
            "rejected_id": ids[1],
        }
        if i == 0:
            row.update(mask_sha256=sha256_file(masks), width=80, height=48)
            index["masks"]["p0"] = {"offset": 0, "size": masks.stat().st_size}
        rows.append(row)
    pairs, lookup = root / "pairs.jsonl", root / "index.json"
    pairs.write_text("\n".join(map(json.dumps, rows)))
    lookup.write_text(json.dumps(index))
    cfg["training"].update(
        objective="flow_dpo",
        dpo_mode="low_memory",
        dpo_beta=20.0,
        dpo_anchor_ratio=0.2,
        dpo_timestep_sampling="stratified",
        dpo_mask_ratio=0.8,
        timestep_weighting="uniform",
        seed=25,
        epochs=1,
        gradient_accumulation_steps=1,
        optimizer="adamw",
        learning_rate=0.01,
        weight_decay=0.0,
        lr_scheduler="constant",
        warmup_ratio=0.0,
        save_every_steps=1,
        eval_every_steps=1,
        keep_last_snapshots=5,
    )
    cfg["training"] = TrainingHyperParams.model_validate(cfg["training"]).model_dump()
    cfg.update(
        train_cache_dir=str(cache),
        init_lora_path=str(parent),
        init_checkpoint_sha256=sha256_file(parent),
        preference={
            "version_id": "v",
            "pair_count": count,
            "group_id": "g",
            "dataset_id": "ds",
            "train_cache_id": cache.name,
            "cache_key": key,
            "reference_lora_path": str(parent),
            "reference_sha256": sha256_file(parent),
            "pairs_path": str(pairs),
            "pairs_sha256": sha256_file(pairs),
            "index_path": str(lookup),
            "index_sha256": sha256_file(lookup),
            "mask_count": 1,
            "masks_path": str(masks),
            "masks_sha256": sha256_file(masks),
        },
    )
    return cfg


def _train(root, cfg):
    with (
        patch.dict(os.environ, ACCELERATE_USE_CPU="true"),
        patch("training_loop.verify_training_inputs", side_effect=lambda s: verify_training_inputs(s, root)),
        patch("moss_image_train.load_components", _base),
    ):
        return training_loop.train(get_training_adapter(cfg))


def _rank(rank, root, cfg):
    import torch

    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        ACCELERATE_USE_CPU="true",
        OMP_NUM_THREADS="1",
    )
    torch.distributed.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    cfg.update(node_rank=rank, world_size=2, output_dir=str(root / f"ddp-{rank}"))
    try:
        assert _train(root, cfg) == 0
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@unittest.skipUnless(RUNTIME, "requires the pinned DiffSynth CPU environment")
class MossDPO(unittest.TestCase):
    def setUp(self):
        import torch

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(175)
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())

    def test_reversing_preference_reverses_the_first_gradient(self):
        import torch
        from flow_dpo import FrozenReference

        cfg = _fixture(self.root, count=2)
        adapter = get_training_adapter(cfg)
        data, _ = adapter.training_data()
        with patch("moss_image_train.load_components", _base):
            pipe = adapter.build_training_model(False)
        adapter.load_lora(pipe.dit, Path(cfg["init_lora_path"]))
        reference = FrozenReference(pipe.dit, cfg)
        chosen, rejected, text = adapter.pair_tensors(data[1])
        settings = {**cfg["training"], "dpo_mode": "standard", "dpo_anchor_ratio": 0.0}
        accelerator = SimpleNamespace(backward=lambda loss: loss.backward())

        def gradient(a, b):
            pipe.dit.zero_grad(set_to_none=True)
            stats = adapter.pair_backward(
                pipe, reference, accelerator, (a, b, text),
                pair_id="p1", epoch=0, cfg=settings, check_initial=True,
            )
            self.assertEqual(float(stats[4]), 0.0)
            return torch.cat([p.grad.flatten() for p in pipe.dit.parameters() if p.requires_grad])

        forward = gradient(chosen, rejected)
        self.assertGreater(float(forward.norm()), 0)
        torch.testing.assert_close(gradient(rejected, chosen), -forward)

    def test_rotation_and_mask_geometry(self):
        cfg = _fixture(self.root)
        adapter = get_training_adapter(cfg)
        self.assertIsInstance(adapter, MossImageDPO)
        data, plan = adapter.training_data()
        self.assertEqual(plan.samples, 4)
        self.assertEqual(adapter.pair_tensors(data[0])[3].shape, (1, 1, 3, 5))
        self.assertNotIn("mask", data[1])
        draws = [draw_timestep(1000, cfg["training"], "p", i, i) for i in range(12)]
        for cycle in (draws[:6], draws[6:]):
            self.assertEqual(sorted(k for k, _ in cycle), list(range(6)))
        for k, index in draws:
            self.assertTrue(k * 1000 // 6 <= index < (k + 1) * 1000 // 6)
        self.assertGreater(len(set(draws)), 6)
        other = {**cfg["training"], "dpo_timestep_sampling": "uniform"}
        self.assertGreater(len({draw_timestep(1000, other, "p", i, i)[1] for i in range(25)}), 6)
        cfg["train_cache_item_count"] = 4
        with self.assertRaisesRegex(ValueError, "preference cache"):
            adapter.training_data()

    def test_masked_pairs_low_memory_and_exact_resume(self):
        import torch
        from safetensors.torch import load_file

        cfg = _fixture(self.root, count=2)
        full = self.root / "full"
        self.assertEqual(_train(self.root, dict(cfg, output_dir=str(full))), 0)
        # The host re-checks the actual snapshot before it can trim the history.
        params = TrainingHyperParams.model_validate(cfg["training"])
        latest = JobOrchestrator.validate_resume_state_completeness(
            full, 1, training=params, allow_legacy=False, item_count=cfg["preference"]["pair_count"]
        )
        self.assertEqual(latest["step"], 2)
        with self.assertRaisesRegex(ValueError, "batch plan"):
            JobOrchestrator.validate_resume_state_completeness(
                full, 1, training=params, allow_legacy=False, item_count=cfg["train_cache_item_count"]
            )
        metrics = [json.loads(line) for line in (full / "preference_metrics.jsonl").read_text().splitlines()]
        self.assertEqual(metrics[0]["margin"], 0.0)
        self.assertGreater(metrics[0]["grad_norm"], 0.0)
        self.assertNotEqual(metrics[1]["margin"], 0.0)
        self.assertEqual([m["pairs"] for m in metrics], [1, 1])
        file = "resume_states/step_000002/lora_model_0.safetensors"
        expected = load_file(full / file)
        for mode in ("standard", "restored"):
            out = self.root / mode
            run = dict(cfg, output_dir=str(out))
            if mode == "standard":
                run["training"] = {**cfg["training"], "dpo_mode": "standard"}
            else:
                run.update(
                    resume_mode="exact_state",
                    resume_from_step=1,
                    init_lora_path=None,
                    resume_state_dir=str(full / "resume_states/step_000001"),
                )
            self.assertEqual(_train(self.root, run), 0)
            torch.testing.assert_close(load_file(out / file), expected, atol=0, rtol=0)
        self.assertEqual(sha256_file(Path(cfg["init_lora_path"])), cfg["init_checkpoint_sha256"])

    def test_two_ranks_share_a_frozen_reference_and_sync_gradients(self):
        import torch

        if not torch.distributed.is_gloo_available():
            self.skipTest("requires Gloo")
        cfg = _fixture(self.root)
        torch.multiprocessing.spawn(_rank, args=(self.root, cfg), nprocs=2)
        out = self.root / "ddp-0"
        rows = [json.loads(line) for line in (out / "preference_metrics.jsonl").read_text().splitlines()]
        self.assertEqual([row["pairs"] for row in rows], [2, 2])
        self.assertEqual(rows[0]["margin"], 0.0)
        self.assertGreater(rows[1]["grad_norm"], 0.0)
        self.assertTrue((out / "resume_states/step_000002/random_states_1.pkl").is_file())
