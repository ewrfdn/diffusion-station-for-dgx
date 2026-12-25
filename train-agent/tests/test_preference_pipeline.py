"""Job init, cross-shard feature lookup and reference preservation without a GPU."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from test_train_agent import _make_config, _write_tar
from train_agent.master.generation import training_baseline
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.master.orchestrator import JobOrchestrator
from train_agent.master.preference import prepare_preference, verify_preference_snapshot
from train_agent.models import (
    ResumeJobRequest,
    TrainingImageInfo,
    TrainJobSpec,
    WorkerHeartbeat,
)
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.plugins.dataset_views import (
    build_diffsynth_sharded_csv_view,
    write_csv,
)
from train_agent.plugins.registry import PluginRegistry
from train_agent.sync import sha256_file, verify_directory_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker/diffsynth"))
from pair_data import PairDataset

IMAGE = TrainingImageInfo(image_id="sha256:" + "a" * 64, image_digest="sha256:" + "b" * 64, h3_flow_dpo="1")
VERSION = "pv_20261221_12345678"
KEY = "e" * 16
PROMPT = '图文, "pair"\n测试'.encode()
HAS_TORCH = importlib.util.find_spec("torch") is not None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return json.dumps(data, sort_keys=True).encode()


def feature(value):
    import torch

    return ({"input_latents": torch.full((1, 24, 1, 2, 2), float(value))}, {
        "prompt_embeds": torch.ones(2, 5120, dtype=torch.bfloat16),
        "position_ids": torch.zeros((1, 3, 3), dtype=torch.float64),
        "token_tags": torch.arange(3), "text_indices": torch.arange(2), "image_indices": torch.tensor([2]),
    }, {})


class PreferencePipeline(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = cfg = _make_config(root)
        self.docker = MagicMock()
        self.docker.inspect_training_image.return_value = IMAGE
        self.docker.start.return_value = "master"
        self.orch = JobOrchestrator(cfg, PluginRegistry.default(), docker=self.docker)
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._monitor_training_until_done = AsyncMock()
        self.orch._emit_event = AsyncMock()
        self.cache = cache = cfg.paths.cache_root / "fc"
        cache.mkdir(parents=True)
        (cache / ".verified").write_text(KEY)
        model = cfg.paths.model_root / "m"
        model.mkdir(parents=True)
        (model / "manifest.json").write_bytes(json_bytes({"revision_sha256": "rev"}))
        self.orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id="spark-1", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://unused",
            hardware={}, inventory={"models": {"m": "rev"}, "caches": ["fc"]},
        ))
        ds = cfg.paths.dataset_root / "ds"
        (ds / "shards").mkdir(parents=True)
        (ds / "versions").mkdir()
        (ds / "manifest.json").write_bytes(json_bytes({
            "id": "ds", "purpose": "preference", "revision_sha256": "d" * 64, "sample_count": 4,
        }))
        _write_tar(ds / "shards/shard_000.tar", [
            (f"{i:06d}.{ext}", data) for i in range(1, 5)
            for ext, data in (("png", bytes([i])), ("txt", PROMPT))
        ])
        view = build_diffsynth_sharded_csv_view(ds, 2)
        (cache / ".precache.json").write_bytes(json_bytes({
            "cache_key": KEY, "dataset_purpose": "preference", "nodes": ["spark-0", "spark-1"],
            "csv_sha256": view.csv_sha256,
        }))
        for rank, rows in enumerate(view.shards):
            with (cache / f"metadata_shard_{rank}.csv").open("w", encoding="utf-8", newline="") as stream:
                write_csv(rows, stream)
            folder = cache / f"shard_{rank}/0"
            folder.mkdir(parents=True)
            for row, sample in enumerate(rows):
                (folder / f"{row}.pth").write_text(sample.sample_id)
        pairs_data = b"".join(json_bytes({
            "pair_id": f"p{i}", "group_id": "group", "split": "train", "prompt_sha256": sha(PROMPT),
            "chosen_id": f"{c:06d}", "rejected_id": f"{r:06d}",
        }) + b"\n" for i, (c, r) in enumerate([(1, 2), (4, 3)]))
        manifest = {
            "version_id": VERSION, "group_id": "group", "dataset_manifest_sha256": "d" * 64,
            "pairs_sha256": sha(pairs_data), "pair_count": 2,
        }
        self.archive = archive = ds / "versions" / f"{VERSION}.tar"
        _write_tar(archive, [
            ("manifest.json", json_bytes({**manifest, "schema_version": 1, "dataset_id": "ds"})),
            ("pairs.jsonl", pairs_data),
        ])
        parent = self.root / "parent.safetensors"
        parent.write_bytes(b"frozen")
        self.spec = TrainJobSpec(
            job_id="dpo", backend_id="diffsynth_studio", model_profile_id="minimax_h3_image",
            target_nodes=["spark-0", "spark-1"], dataset_id="ds", train_cache_id="fc",
            model_weights={"model_id": "m"}, init_checkpoint_id="parent", init_checkpoint_sha256=sha(b"frozen"),
            init_checkpoint_source_path=str(parent),
            training={"objective": "flow_dpo", "caption_dropout": 0, "timestep_weighting": "uniform",
                      "gradient_accumulation_steps": 1},
            preference={**manifest, "reference_source_path": str(parent), "reference_checkpoint_id": "parent",
                        "reference_sha256": sha(b"frozen"), "archive_sha256": sha256_file(archive), "cache_key": KEY},
            runtime={"trainer_image": {"id": "im", "image_ref": "h3:dpo", "expected_digest": IMAGE.image_digest},
                     "callback_url": "http://unused"},
        )
        self.init = cfg.paths.jobs_root / self.spec.job_id / "init"

    def stage(self):
        digest = prepare_preference(self.cfg.paths, self.spec, self.orch._stage_init_artifact)
        return {**self.spec.preference.model_dump(), "train_cache_id": "fc", "dataset_id": "ds",
                "pairs_path": str(self.init / "pairs.jsonl"), "index_path": str(self.init / "pair_index.json"),
                "index_sha256": digest}

    def test_invalid_objective_settings_fail_closed(self):
        data = self.spec.model_dump()
        for fields in ({"objective": "sft"}, {"dpo_beta": float("inf")}, {"dpo_beta": 0},
                       {"micro_batch_size": 2}, {"caption_dropout": .1}, {"dpo_mode": "unknown"},
                       {"gradient_accumulation_steps": 2}, {"timestep_weighting": "pdd_balanced"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                TrainJobSpec.model_validate({**data, "training": {**data["training"], **fields}})
        for fields in ({"preference": None}, {"init_checkpoint_id": "other"}, {"init_checkpoint_sha256": "0" * 64}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                TrainJobSpec.model_validate({**data, **fields})

    async def test_both_ranks_get_same_version_and_reference_even_on_cache_hit(self):
        with (patch.object(RemoteWorkerClient, "inspect_training_image", return_value=IMAGE) as inspect,
              patch.object(RemoteWorkerClient, "start_container", return_value="worker") as launch,
              patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")) as pull):
            inspect.return_value = IMAGE.model_copy(update={"h3_flow_dpo": None})
            with self.assertRaisesRegex(BackendValidationError, "spark-1"):
                await self.orch.submit_train_job(self.spec)
            self.docker.start.assert_not_called()
            inspect.return_value = IMAGE
            job = await self.orch.submit_train_job(self.spec)
            await self.orch._tasks[job.job_id]
            self.assertEqual(job.status, "succeeded", job.error_detail)
            self.assertEqual([call.args[0].scope for call in pull.await_args_list], ["job_init"])
            verify_directory_manifest(self.init)
            configs = []
            for rank, event in enumerate([self.docker.start.call_args.args[0], launch.call_args.args[0].docker_spec]):
                self.assertEqual(event.image_ref, IMAGE.image_id)
                path = self.init.parent / f"run_spec_rank{rank}.json"
                config = json.loads(event.staged_files[str(path)])
                self.assertEqual(config["training"]["dpo_mode"], "low_memory")
                self.assertNotIn("reference_source_path", config["preference"])
                configs.append(config["preference"])
            self.assertEqual(configs[0], configs[1])
            self.assertEqual(configs[0]["index_sha256"], sha256_file(self.init / "pair_index.json"))

            job.status = "failed"
            policy = self.root / "policy.safetensors"
            policy.write_bytes(b"updated")
            metrics = self.init.parent / "metrics.jsonl"
            metrics.write_bytes(b'{"step":9}\n')
            with self.assertRaisesRegex(ValueError, "Policy"):
                await self.orch.resume_train_job(job.job_id, ResumeJobRequest(resume_mode="weights_only"))
            job = await self.orch.resume_train_job(job.job_id, ResumeJobRequest(
                resume_mode="weights_only", weights_fallback_checkpoint_path=str(policy),
                weights_fallback_checkpoint_sha256=sha256_file(policy), weights_fallback_checkpoint_id="updated",
            ))
            await self.orch._tasks[job.job_id]
            self.assertEqual(job.status, "succeeded", job.error_detail)
            self.assertEqual((self.init / "init_lora.safetensors").read_bytes(), b"updated")
            self.assertEqual((self.init / "reference_lora.safetensors").read_bytes(), b"frozen")
            self.assertEqual(training_baseline(self.cfg, job)["offset"], metrics.stat().st_size)

    def test_dpo_snapshot_is_checked_before_resume(self):
        folder = self.root / "step_000001"
        folder.mkdir()
        latest = {"complete_ranks": [0, 1], "files": []}
        for name in ("lora_model_0.safetensors", "trainer_meta.json", "random_states_0.pkl", "random_states_1.pkl"):
            (folder / name).write_bytes(b"abc")
            latest["files"].append({"rel_path": name, "size": 3, "sha256": sha(b"abc")})
        verify_preference_snapshot(folder, latest)
        (folder / "random_states_1.pkl").write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "random_states_1"):
            verify_preference_snapshot(folder, latest)
        latest["files"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_preference_snapshot(folder, latest)

    async def test_no_restart_accepted_for_different_step_or_corrupt_cache(self):
        self.spec.target_nodes = ["spark-0"]
        job = await self.orch.submit_train_job(self.spec)
        await self.orch._tasks[job.job_id]
        self.assertEqual(job.status, "succeeded", job.error_detail)
        job.status = "failed"
        folder = self.init.parent / "resume_states" / "step_000001"
        folder.mkdir(parents=True)
        plan = {"world_size": 1, "micro_batch_size": 1, "gradient_accumulation_steps": 1}
        (folder / "trainer_meta.json").write_bytes(json_bytes({"step": 1, "batch_plan": plan}))
        (folder / "lora_model_0.safetensors").write_bytes(b"policy")
        (folder / "random_states_0.pkl").write_bytes(b"rng")
        latest = {"complete_ranks": [0], "state_dir": folder.name, "step": 1, "files": [
            {"rel_path": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)} for p in folder.iterdir()
        ]}
        (folder.parent / "latest.json").write_bytes(json_bytes(latest))
        history = self.init.parent / "metrics.jsonl"
        history.write_bytes(b'{"step":2}\n')
        with self.assertRaisesRegex(ValueError, "snapshot step"):
            await self.orch.resume_train_job(job.job_id, ResumeJobRequest(expected_resume_step=2))
        feature_file = self.cache / "shard_0/0/0.pth"
        original = feature_file.read_bytes()
        feature_file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pair_index"):
            await self.orch.resume_train_job(job.job_id, ResumeJobRequest(expected_resume_step=1))
        self.assertIs(self.orch._jobs[job.job_id], job)
        self.assertEqual(history.read_bytes(), b'{"step":2}\n')
        feature_file.write_bytes(original)
        resumed = await self.orch.resume_train_job(job.job_id, ResumeJobRequest(expected_resume_step=1))
        await self.orch._tasks[resumed.job_id]
        self.assertEqual(resumed.status, "succeeded", resumed.error_detail)
        self.assertEqual(resumed.spec["resume_from_step"], 1)
        self.assertEqual(history.read_bytes(), b"")

    def test_repair_provenance_is_frozen_in_index(self):
        import tarfile

        with tarfile.open(self.archive) as archive:
            pairs = archive.extractfile("pairs.jsonl").read()
            manifest = json.load(archive.extractfile("manifest.json"))
        mapping = b"".join(json_bytes(dict(sample_id=f"{i:06d}", source_candidate_id="pc" if i == 4 else None))
                           + b"\n" for i in range(1, 5))
        manifest["files"] = {"export_items.jsonl": sha(mapping)}
        _write_tar(self.archive, [("manifest.json", json_bytes(manifest)), ("pairs.jsonl", pairs),
                                  ("export_items.jsonl", mapping)])
        self.spec.preference.archive_sha256 = sha256_file(self.archive)
        pref = self.stage()
        index = json.loads(Path(pref["index_path"]).read_bytes())
        self.assertEqual([x["is_repair"] for x in index["samples"].values()], [False, False, False, True])
        self.spec.resume_mode = "exact_state"
        self.assertEqual(self.stage(), pref)

    def test_archive_csv_and_resumed_features_are_immutable(self):
        pref = self.stage()
        self.spec.resume_mode = "exact_state"
        self.assertEqual(self.stage(), pref)
        feature_path = self.cache / "shard_1/0/0.pth"
        feature_path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pair_index"):
            self.stage()
        self.spec.resume_mode = "none"
        self.archive.write_bytes(b"different version")
        with self.assertRaisesRegex(ValueError, "archive digest"):
            self.stage()
        (self.cache / "metadata_shard_1.csv").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "DPO index"):
            self.stage()

    @unittest.skipUnless(HAS_TORCH, "Torch runs inside the training image")
    def test_two_encoding_shards_join_by_id_with_one_training_rank(self):
        import torch

        self.spec.target_nodes = ["spark-0"]
        for index in range(4):
            torch.save(feature(index + 1), self.cache / f"shard_{index % 2}/0/{index // 2}.pth")
        pref = self.stage()
        dataset = PairDataset(self.cache, pref)
        def read(item):
            return [int(item[arm][0]["input_latents"].flatten()[0]) for arm in ("chosen", "rejected")]
        self.assertEqual([read(item) for item in dataset], [[1, 2], [4, 3]])
        pairs = Path(pref["pairs_path"])
        original = pairs.read_bytes()
        for changed in (original.replace(b"000002", b"000001"), original.replace(b"train", b"test"),
                        original.replace(sha(PROMPT).encode(), b"a" * 64)):
            pairs.write_bytes(changed)
            with self.assertRaises(ValueError):
                PairDataset(self.cache, {**pref, "pairs_sha256": sha(changed)})
        pairs.write_bytes(original)
        path = self.cache / "shard_0/0/0.pth"
        corrupt = feature(1)
        corrupt[1]["prompt_embeds"].zero_()
        torch.save(corrupt, path)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            PairDataset(self.cache, pref)
        with self.assertRaisesRegex(ValueError, "prompt embeddings"):
            PairDataset(self.cache, self.stage())

    def test_old_untyped_cache_reconstructs_original_plan_without_reencoding(self):
        marker = self.cache / ".precache.json"
        info = json.loads(marker.read_bytes())
        info.pop("dataset_purpose")
        marker.write_bytes(json_bytes(info))
        for rank in (0, 1):
            (self.cache / f"metadata_shard_{rank}.csv").unlink()
        pref = self.stage()
        self.assertFalse(json.loads(Path(pref["index_path"]).read_bytes())["archived_csvs"])
        marker.write_bytes(json_bytes({**info, "csv_sha256": info["csv_sha256"][::-1]}))
        with self.assertRaisesRegex(ValueError, "CSV order"):
            self.stage()

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "diffsynth", "peft", "accelerate")),
                         "requires the pinned DiffSynth checkout and training dependencies")
    def test_real_h3_schedule_pdd_peft_and_cross_shard_cache_in_both_modes(self):
        import diffsynth_h3_train as trainer
        import torch
        from diffsynth.pipelines.minimax_h3_image import (
            MiniMaxH3ImagePipeline,
            MiniMaxH3ImageUnit_PackedSequenceBuilder,
        )
        from peft import LoraConfig, inject_adapter_in_model
        from safetensors.torch import load_file
        from test_h3_batch import tiny_pipeline

        def small_h3():
            torch.manual_seed(19)
            pipe = tiny_pipeline(torch.bfloat16)
            pipe.dit.condition_proj = torch.nn.Linear(5120, 16).bfloat16()
            return pipe

        torch.manual_seed(54)
        shared = torch.randn(2, 5120, dtype=torch.bfloat16)
        pos, tags, images, text, _ = MiniMaxH3ImageUnit_PackedSequenceBuilder().build_packed_sequence(
            torch.ones(2, dtype=torch.long), [], 4, 6,
        )
        for i in range(4):
            item = ({"input_latents": torch.randn(1, 24, 1, 4, 6)}, {
                "prompt_embeds": shared, "position_ids": pos.unsqueeze(0), "token_tags": tags,
                "image_indices": images, "text_indices": text,
            }, {})
            torch.save(item, self.cache / f"shard_{i % 2}/0/{i // 2}.pth")
        cfg = self.spec.training.model_dump()
        cfg.update(optimizer="adamw", learning_rate=1e-5, epochs=1, save_every_steps=1)
        spec = {
            "model_id": "m", "model_profile_id": self.spec.model_profile_id, "world_size": 1, "node_rank": 0,
            "components": {"dit_subpath": "dit"}, "resume_mode": "none", "training": cfg,
            "train_cache_dir": str(self.cache), "lora": {"rank": 4, "alpha": 2, "target_modules": ["qkv_proj", "fc2"]},
        }
        path = Path(self.spec.init_checkpoint_source_path)
        parent = inject_adapter_in_model(
            LoraConfig(r=4, lora_alpha=2, target_modules=spec["lora"]["target_modules"]),
            small_h3().dit.requires_grad_(False),
        )
        trainer._save_lora_safetensors(parent, path, spec, dtype=torch.bfloat16)
        self.spec.preference.reference_sha256 = sha256_file(path)
        pref = self.stage()
        pref["reference_lora_path"] = str(self.init / "reference_lora.safetensors")
        spec.update(init_lora_path=str(path), init_checkpoint_sha256=sha256_file(path), preference=pref)
        results = []
        for mode in ("standard", "low_memory"):
            output = self.root / mode
            cfg["dpo_mode"] = mode
            with (patch.object(trainer, "resolve_weight_paths", return_value="mock"),
                  patch.object(MiniMaxH3ImagePipeline, "from_pretrained", return_value=small_h3())):
                self.assertEqual(trainer._train({**spec, "output_dir": str(output)}), 0)
            rows = [json.loads(line) for line in (output / "preference_metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["pairs"] for r in rows], [1, 1])
            self.assertAlmostEqual(rows[0]["loss"], 0.693147, places=5)
            self.assertGreater(rows[0]["grad_norm"], 0)
            results.append(load_file(output / "resume_states/step_000002/lora_model_0.safetensors"))
        torch.testing.assert_close(*results)
