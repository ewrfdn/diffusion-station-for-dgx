"""CPU integration of PairDataset, the pinned H3 forward, PEFT, Accelerate, DDP and exact resume."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from test_h3_batch import cached_sample, tiny_pipeline, trainer

HAS_RUNTIME = all(importlib.util.find_spec(lib) for lib in ("torch", "accelerate", "peft", "diffsynth"))


def _pipeline():
    import torch

    torch.manual_seed(23)
    pipe = tiny_pipeline(torch.bfloat16)
    # Keep the real H3 prompt embedding width for the actual disk feature reader.
    pipe.dit.condition_proj = torch.nn.Linear(5120, 16, dtype=torch.bfloat16).requires_grad_(False)
    return pipe


def _fixture(root: Path):
    import torch
    from contract_sdk import sha256_file
    from peft import LoraConfig, inject_adapter_in_model

    cache = root / "cache"
    for rank in range(2):
        (cache / f"shard_{rank}/0").mkdir(parents=True)
    key = "a" * 16
    (cache / ".verified").write_text(key)
    marker = {"cache_key": key, "csv_sha256": ["a" * 64, "b" * 64], "nodes": ["a", "b"]}
    (cache / ".precache.json").write_text(json.dumps(marker))
    index = dict(**marker, dataset_id="ds", train_cache_id=cache.name, archived_csvs=False,
                 schema_version=1, samples={})
    rows = []
    torch.manual_seed(29)
    for i in range(9):
        shared, positive, _ = cached_sample(i, torch.bfloat16)
        positive["prompt_embeds"] = torch.randn(len(positive["prompt_embeds"]), 5120, dtype=torch.bfloat16)
        ids = [f"{2*i + j + 1:06d}" for j in range(2)]
        for rank, sid in enumerate(ids):
            path = cache / f"shard_{rank}/0/{i}.pth"
            torch.save(({"input_latents": torch.randn_like(shared["input_latents"])}, positive, {}), path)
            index["samples"][sid] = {
                "shard": rank, "row": i, "sha256": sha256_file(path), "prompt_sha256": f"{i:064x}",
            }
        rows.append({
            "pair_id": f"p{i}", "group_id": "g", "split": "train", "prompt_sha256": f"{i:064x}",
            "chosen_id": ids[i % 2], "rejected_id": ids[1 - i % 2],
        })
    pairs, lookup = root / "pairs.jsonl", root / "index.json"
    pairs.write_text("".join(json.dumps(row) + "\n" for row in rows))
    lookup.write_text(json.dumps(index))
    path = root / "parent.safetensors"
    targets = ["qkv_proj", "fc2"]
    model = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=2, target_modules=targets), _pipeline().dit)
    spec = {
        "model_id": "base", "model_profile_id": "h3", "world_size": 2, "train_cache_dir": str(cache),
        "components": {"dit_subpath": "dit"}, "lora": {"rank": 4, "alpha": 2, "target_modules": targets},
        "training": {
            "objective": "flow_dpo", "dpo_mode": "low_memory", "dpo_beta": 1000.0, "seed": 42,
            "micro_batch_size": 1, "gradient_accumulation_steps": 2, "epochs": 1,
            "caption_dropout": 0, "timestep_weighting": "uniform", "optimizer": "adamw",
            # Deliberately large on this tiny model to exercise a nonzero preference margin after the first update.
            "learning_rate": 0.01, "weight_decay": 0.01, "lr_scheduler": "cosine", "warmup_ratio": 0,
            "save_every_steps": 1, "eval_every_steps": 1,
        },
    }
    trainer._save_lora_safetensors(model, path, spec, dtype=torch.bfloat16)
    digest = sha256_file(path)
    spec.update(init_lora_path=str(path), init_checkpoint_sha256=digest, preference={
        "version_id": "pv", "pair_count": len(rows), "group_id": "g", "train_cache_id": cache.name,
        "dataset_id": "ds", "cache_key": key, "reference_lora_path": str(path), "reference_sha256": digest,
        "pairs_path": str(pairs), "pairs_sha256": sha256_file(pairs),
        "index_path": str(lookup), "index_sha256": sha256_file(lookup),
    })
    return spec


def _worker(rank, root, name, spec):
    import torch
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", ACCELERATE_USE_CPU="true", OMP_NUM_THREADS="1")
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=(root / name).as_uri(),
                                         rank=rank, world_size=2, timeout=timedelta(seconds=90))
    spec.update(node_rank=rank, output_dir=str(root / f"{name}-{rank}"))
    with (patch.object(trainer, "resolve_weight_paths", return_value="stub"),
          patch.object(MiniMaxH3ImagePipeline, "from_pretrained", return_value=_pipeline())):
        assert trainer._train(spec) == 0


@unittest.skipUnless(HAS_RUNTIME, "requires the H3 training runtime")
class TwoRankDPO(unittest.TestCase):
    def test_cross_shard_training_and_mid_epoch_resume(self):
        import torch
        from safetensors.torch import load_file

        if not torch.distributed.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = _fixture(root)
            spec["training"].update(dpo_timestep_sampling="stratified", dpo_anchor_ratio=0.1)
            torch.multiprocessing.spawn(_worker, args=(root, "full", spec), nprocs=2)
            full = root / "full-0"
            resume = full / "resume_states/step_000001"
            self.assertTrue((resume / "random_states_1.pkl").exists())
            key = "resume_states/step_000002/lora_model_0.safetensors"
            standard = {**spec, "training": {**spec["training"], "dpo_mode": "standard"}}
            torch.multiprocessing.spawn(_worker, args=(root, "standard", standard), nprocs=2)
            torch.testing.assert_close(load_file(full / key), load_file(root / "standard-0" / key))
            spec.update(resume_mode="exact_state", resume_state_dir=str(resume), init_lora_path=None)
            torch.multiprocessing.spawn(_worker, args=(root, "restored", spec), nprocs=2)
            restored = root / "restored-0"
            torch.testing.assert_close(load_file(full / key), load_file(restored / key), rtol=0, atol=0)
            metrics = [json.loads(row) for row in (full / "preference_metrics.jsonl").read_text().splitlines()]
            self.assertEqual([(row["step"], row["pairs"]) for row in metrics], [(1, 4), (2, 4)])
            self.assertGreater(metrics[0]["grad_norm"], 0)
            self.assertEqual(metrics[0]["margin"], 0)
            self.assertNotEqual(metrics[1]["margin"], 0)
            last = json.loads((restored / "preference_metrics.jsonl").read_text())
            points = [json.loads(row) for row in (full / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(points[-1]["dpo"]["by_bin"], metrics[-1]["by_bin"])
            for field in ("loss", "margin", "bins", "grad_norm", "by_bin", "by_type", "anchor_loss"):
                self.assertEqual(last[field], metrics[-1][field])


if __name__ == "__main__":
    unittest.main()
