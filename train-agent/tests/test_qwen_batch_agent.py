"""Agent capability negotiation and cache binding for Qwen multi-image SFT."""
from __future__ import annotations

import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from pydantic import ValidationError
from test_precache_shard import _write_archive
from test_qwen_precache import FEATURE, H3, PROFILE
from test_qwen_training import DIGEST, IMAGE, P2_DIGEST, REF, QwenTrainingFixtures
from test_train_agent import _make_config
from test_training_batches import make_spec
from train_agent.docker_runner import DockerRunner
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.models import TrainingAssetsRequest, TrainingHyperParams
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.plugins.backends import precache_runner
from train_agent.sync import sha256_file
from train_agent.training_assets import inspect_training_assets
from train_agent.worker.api import create_worker_app

SIZES = [1, 2, 4, 8]
DUAL = ["spark-0", "spark-1"]
MULTI = IMAGE.model_copy(update={"qwen_image_21_micro_batch_sizes": "1,2,4,8"})


class TestQwenBatchAgent(QwenTrainingFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_worker_negotiates_label_without_breaking_older_masters(self):
        info = {
            "Id": IMAGE.image_id, "RepoDigests": ["registry:5000/diffsynth@" + DIGEST],
            "Config": {"Labels": {
                "org.diffusionstation.model_profiles": PROFILE,
                "org.diffusionstation.profile." + PROFILE: IMAGE.profile_tasks[PROFILE],
                "org.diffusionstation.profile." + PROFILE + ".encoder_digest": P2_DIGEST,
                "org.diffusionstation.qwen_image_21.micro_batch_sizes": "1,2,4,8",
            }},
        }
        docker = DockerRunner()
        with patch.object(docker, "_run_cmd", return_value=subprocess.CompletedProcess([], 0, json.dumps([info]))):
            observed = docker.inspect_training_image(REF)
        self.assertEqual(observed, MULTI)
        self.docker.inspect_training_image.return_value = observed
        app = create_worker_app(_make_config(self.root, "worker"), docker=self.docker, enable_heartbeat_loop=False)
        remote = self.orch._executor_for("spark-1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://worker",
            headers={"X-Cluster-Secret": "cls-sec"},
        ) as client:
            for suffix in ("", "?profiles=true"):
                r = await client.post("/worker/v1/images/inspect" + suffix, json={"image_ref": REF})
                self.assertNotIn("qwen_image_21_micro_batch_sizes", r.json())
        with patch("train_agent.master.node_executor.httpx.AsyncClient",
                   return_value=httpx.AsyncClient(transport=httpx.ASGITransport(app=app))):
            self.assertEqual(await remote.inspect_training_image(REF), MULTI)

    async def test_verified_intersection_and_encoder_identity(self):
        self.assertEqual(self.model.to_discovery_dict()["capabilities"]["micro_batch_sizes"], SIZES)
        h3 = self.orch.registry.get_model(H3)
        self.assertEqual(self.backend.micro_batch_sizes(h3, MULTI), [1])
        self.assertEqual(self.backend.micro_batch_sizes(h3, MULTI.model_copy(
            update={"h3_micro_batch_sizes": "1,2"})), [1, 2])
        query = {
            "backend_id": self.backend.id, "model_profile_id": PROFILE, "target_nodes": DUAL,
            "image_ref": REF, "expected_digest": DIGEST,
        }
        path = "/api/v1/training/batch-sizes"
        for primary, secondary, expected in (
            (MULTI, MULTI, SIZES), (MULTI, IMAGE, [1]), (IMAGE, MULTI, [1]), (IMAGE, IMAGE, [1]),
        ):
            self.docker.inspect_training_image.return_value = primary
            with patch.object(RemoteWorkerClient, "inspect_training_image", return_value=secondary):
                reply = (await self.client.post(path, json=query)).json()
                self.assertEqual(reply, {"micro_batch_sizes": expected, "image_digest": DIGEST,
                                         "reason": None, "encoder_image_digest": P2_DIGEST})
                if expected == [1]:
                    with self.assertRaisesRegex(BackendValidationError, "micro_batch_size=8"):
                        await self.orch.submit_train_job(self.spec(
                            target_nodes=DUAL, train_cache_item_count=16, training={"micro_batch_size": 8},
                        ))
        self.docker.inspect_training_image.return_value = MULTI
        for key, value in (("image_id", DIGEST), ("image_digest", P2_DIGEST),
                           ("profile_tasks", {PROFILE: "v1:train_dit"})):
            with patch.object(RemoteWorkerClient, "inspect_training_image", return_value=MULTI.model_copy(
                update={key: value},
            )):
                self.assertTrue((await self.client.post(path, json=query)).json()["reason"])
        for label in ("1,2", "2,4,8", "1,2,4,8,16", "1,2,4,8 ", None):
            image = IMAGE.model_copy(update={"h3_micro_batch_sizes": "1,2", "qwen_image_21_micro_batch_sizes": label})
            self.assertEqual(self.backend.micro_batch_sizes(self.model, image), [1])
        self.assertFalse(self.orch._jobs)
        self.orch.local_executor.start_container.assert_not_awaited()

    async def test_strict_size_and_cache_cardinality(self):
        for value in (True, "4", 8.0, 0, 3, 5, 6, 7, 9, 16):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                TrainingHyperParams(micro_batch_size=value)
        for value in (4, 8):
            with self.assertRaises(BackendValidationError):
                await self.orch.submit_train_job(make_spec(batch=value))
            with self.assertRaises(ValidationError):
                TrainingHyperParams(micro_batch_size=value, objective="flow_dpo", timestep_weighting="uniform",
                                    caption_dropout=0)
        self.docker.inspect_training_image.return_value = MULTI
        for width in SIZES:
            for nodes in (DUAL[:1], DUAL):
                count = width * len(nodes)
                if count > 1:
                    small = self.spec(target_nodes=nodes, train_cache_item_count=count - 1,
                                      training={"micro_batch_size": width})
                    with self.assertRaisesRegex(BackendValidationError, "Not enough samples"):
                        self.backend.validate_train(small.with_profile_defaults(self.model), self.model, MULTI)
                full = self.spec(target_nodes=nodes, train_cache_item_count=count, training={"micro_batch_size": width})
                self.backend.validate_train(full.with_profile_defaults(self.model), self.model, MULTI)

    async def test_dual_b8_reuses_1080p_p2_cache_and_pins_rank_specs(self):
        # Frozen P2 1080p_ar key for the fixture dataset, independent of trainer and world size.
        self.key = "4762b25401e985d2"
        self.cache = self.cfg.paths.cache_root / "fc_1080p_ar_4762b254"
        rows = self.cache / "shard_0" / "0"
        rows.mkdir(parents=True)
        for dest in [*(rows / f"{i}.pth" for i in range(17)), self.cache / "empty_prompt_embed.pt"]:
            source = self.root / "temporary"
            _write_archive(source)
            precache_runner.publish(source, dest, self.key)
        (self.cache / ".verified").write_text(self.key)
        (self.cache / ".precache.json").write_text(json.dumps({
            "cache_key": self.key, "model_profile_id": PROFILE, "feature_version": FEATURE,
            "nodes": ["spark-0"], "csv_sha256": ["1" * 64], "image": P2_DIGEST,
        }))

        def hashes():
            # The launch refreshes LRU bookkeeping, never feature bytes or their identity.
            return {p: sha256_file(p) for p in self.cache.rglob("*") if p.is_file() and p.name != ".last_used_at"}

        original = hashes()
        self.docker.inspect_training_image.return_value = MULTI
        job = self.spec(
            target_nodes=DUAL, train_cache_item_count=17, training={"micro_batch_size": 8},
            resolution_profile={"name": "1080p_ar", "mode": "max_pixels", "max_pixels": 2073600, "align_multiple": 32},
        )
        report = inspect_training_assets(self.cfg.paths, TrainingAssetsRequest.from_job(job))
        self.assertFalse(report.cache_error)
        with (
            patch.object(RemoteWorkerClient, "inspect_training_image", return_value=MULTI),
            patch.object(RemoteWorkerClient, "inspect_training_assets", return_value=report),
            patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")) as sync,
            patch.object(RemoteWorkerClient, "start_container", return_value="worker"),
        ):
            rank0 = await self.complete(await self.orch.submit_train_job(job))
        self.assertFalse(any(call.args[0].scope == "cache_shard" for call in sync.await_args_list))
        self.assertEqual(hashes(), original)
        rank1 = json.loads((self.job / "run_spec_rank1.json").read_text(encoding="utf-8"))
        for spec in (rank0, rank1):
            self.assertEqual(spec["train_cache_key"], self.key)
            self.assertEqual(spec["train_cache_item_count"], 17)
            self.assertEqual(spec["training"]["micro_batch_size"], 8)
            self.assertEqual(spec["world_size"], 2)

    def test_resume_checks_batch_size_across_ranks_and_actual_accumulation(self):
        # 68 inputs yield four full B8 dual microbatches, one shortened update and four dropped samples.
        training = TrainingHyperParams(micro_batch_size=8, gradient_accumulation_steps=8)
        step = self.job / "resume_states" / "step_000001"
        step.mkdir(parents=True)
        for name in ("lora_model_0.safetensors", "optimizer.bin", "custom_checkpoint_0.pkl",
                     "random_states_0.pkl", "random_states_1.pkl"):
            (step / name).write_bytes(b"state")
        plan = {"world_size": 2, "micro_batch_size": 8, "gradient_accumulation_steps": 8, "samples": 68,
                "epochs": 2, "seed": 42, "actual_accumulation_steps": 4, "steps_per_epoch": 1, "effective_batch_size": 64}

        def check(**changes):
            (step / "trainer_meta.json").write_text(json.dumps({
                "step": 1, "epoch_index": 0, "micro_batch_in_epoch": 4, "batch_plan": {**plan, **changes},
                "training_config": training.model_dump(exclude={"objective", "dpo_beta", "dpo_mode"}),
            }))
            (step.parent / "latest.json").write_text(json.dumps({
                "step": 1, "state_dir": step.name, "complete_ranks": [0, 1],
                "files": [{"rel_path": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)} for p in step.iterdir()],
            }))
            return self.orch.validate_resume_state_completeness(
                self.job, 2, training=training, item_count=68, allow_legacy=False,
            )

        self.assertEqual(check()["step"], 1)
        for update in ({"micro_batch_size": 4}, {"effective_batch_size": 128}, {"actual_accumulation_steps": 8}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                check(**update)
