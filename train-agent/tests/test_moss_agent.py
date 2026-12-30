"""Exercise host-side image gating, cache purpose and versioned pair counts without torch."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from test_model_profiles import DIGEST, IMAGE_ID, REF
from test_train_agent import _make_config
from train_agent.docker_runner import DockerRunner
from train_agent.master.orchestrator import JobOrchestrator
from train_agent.models import (
    BatchSizeRequest,
    PrecacheJobSpec,
    TrainingAssetsRequest,
    TrainingImageInfo,
    TrainJobSpec,
)
from train_agent.plugins.backend_base import (
    BackendValidationError,
    PrecacheContext,
    TrainJobContext,
)
from train_agent.plugins.backends.diffsynth_studio import runtime_environment
from train_agent.plugins.registry import PluginRegistry
from train_agent.training_assets import inspect_training_assets

PROFILE = "moss_image_base"
BACKEND = "diffsynth_studio"
IMAGE = {"id": "img", "image_ref": REF, "expected_digest": DIGEST}


class MossAgent(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = _make_config(self.root)
        self.registry = PluginRegistry.default()
        self.model = self.registry.get_model(PROFILE)
        self.backend = self.registry.get_backend(BACKEND)
        labels = {PROFILE: "v1:" + ",".join(self.model.capabilities.tasks), PROFILE + ".flow_dpo": "3"}
        self.image = TrainingImageInfo(
            image_id=IMAGE_ID, image_digest=DIGEST, model_profiles=PROFILE, profile_tasks=labels
        )
        self.docker = MagicMock(spec=DockerRunner)
        self.orch = JobOrchestrator(self.cfg, self.registry, docker=self.docker)

    async def test_h3_dpo_flag_never_authorizes_moss(self):
        req = BatchSizeRequest(
            backend_id=BACKEND,
            model_profile_id=PROFILE,
            target_nodes=["spark-0"],
            expected_digest=DIGEST,
            image_ref=REF,
            objective="flow_dpo",
        )
        self.docker.inspect_training_image.return_value = self.image.model_copy(
            update={
                "h3_flow_dpo": "3",
                "profile_tasks": {PROFILE: "v1:train_dit"},
            }
        )
        self.assertIn("Flow-DPO", (await self.orch.training_batch_sizes(req)).reason)
        sft = await self.orch.training_batch_sizes(req.model_copy(update={"objective": "sft"}))
        self.assertIsNone(sft.reason)
        self.docker.inspect_training_image.return_value = self.image
        checked = await self.orch.training_batch_sizes(req)
        self.assertEqual(checked.encoder_image_digest, DIGEST)
        self.assertEqual(checked.micro_batch_sizes, [1])
        self.assertIsNone(checked.reason)
        self.assertTrue(self.backend.supports_flow_dpo(self.model, self.image, masked=True))

    def test_dpo_binding_counts_images_on_disk_and_pairs_in_snapshots(self):
        common = {
            "job_id": "job",
            "model_profile_id": PROFILE,
            "backend_id": BACKEND,
            "dataset_id": "ds",
            "model_revision_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
            "target_nodes": ["spark-0"],
            "resolution_profile": {"name": "1024_ar", "max_pixels": 1048576, "align_multiple": 16},
            "feature_version": self.model.capabilities.feature_version,
            "cache_schema_version": "v1",
        }
        cache = PrecacheJobSpec(
            **common,
            model_id="base",
            feature_cache_id="pending",
            trainer_image=IMAGE,
            callback_url="http://unused",
            cache_type="train_feature",
        )
        key = self.backend.compute_cache_key(cache, self.model)
        cache.feature_cache_id = "fc_1024_ar_" + key[:8]
        self.backend.validate_precache(cache, self.model)
        folder = self.cfg.paths.cache_root / cache.feature_cache_id
        folder.mkdir(parents=True)
        marker = {
            "cache_key": key,
            "model_profile_id": PROFILE,
            "feature_version": common["feature_version"],
            "dataset_purpose": "preference",
            "nodes": ["spark-0"],
            "csv_sha256": ["f" * 64],
        }
        (folder / ".precache.json").write_text(json.dumps(marker))
        (folder / ".verified").write_text(key)
        pre = PrecacheContext(cache, self.model, self.cfg, "token", 1, self.root / "pre", folder, {})
        launch = self.backend.build_train_precache_container(pre, 0)
        self.assertTrue(launch.env["PYTHONPATH"].startswith("/opt/moss_transformers:"))
        self.assertEqual(runtime_environment("qwen_image_21"), {})
        self.assertEqual(runtime_environment("minimax_h3_image"), {})
        digest = "c" * 64
        pref = {
            "version_id": "pv_20261230_12345678",
            "group_id": "g",
            "pair_count": 3,
            "pairs_sha256": "d" * 64,
            "archive_sha256": "e" * 64,
            "dataset_manifest_sha256": common["dataset_manifest_sha256"],
            "cache_key": key,
            "reference_checkpoint_id": "p",
            "reference_sha256": digest,
            "reference_source_path": "/parent",
        }
        job = TrainJobSpec(
            **common,
            train_cache_id=folder.name,
            train_cache_key=key,
            train_cache_item_count=6,
            model_weights={"model_id": "base"},
            init_checkpoint_id="p",
            init_checkpoint_sha256=digest,
            init_checkpoint_source_path="/parent",
            preference=pref,
            training={
                "objective": "flow_dpo",
                "caption_dropout": 0,
                "timestep_weighting": "uniform",
                "gradient_accumulation_steps": 1,
            },
            runtime={"trainer_image": IMAGE, "callback_url": "http://unused"},
        ).with_profile_defaults(self.model)
        self.backend.validate_train(job, self.model, self.image)
        self.assertEqual(job.batch_plan_samples, 3)
        assets = TrainingAssetsRequest.from_job(job)
        self.assertEqual(assets.train_cache_item_count, 6)
        self.assertIsNone(inspect_training_assets(self.cfg.paths, assets, deep=False).cache_error)
        assets.dataset_purpose = "sft"
        self.assertIn("purpose", inspect_training_assets(self.cfg.paths, assets, deep=False).cache_error)
        with self.assertRaisesRegex(BackendValidationError, "cache and dataset"):
            self.backend.validate_train(job.model_copy(update={"train_cache_item_count": 3}), self.model, self.image)
        ctx = TrainJobContext(job, self.model, self.cfg, "token", self.root / "job", preference_index_sha256=digest)
        train = self.backend.build_train_container(ctx, 0, 1)
        self.assertEqual(train.env["PYTHONPATH"], launch.env["PYTHONPATH"])
        payload = json.loads((ctx.job_output_dir / "run_spec.json").read_bytes())
        self.assertEqual(payload["training"]["objective"], "flow_dpo")
        self.assertEqual(payload["training"]["optimizer"], "adamw")
        self.assertEqual(payload["checkpoint_format"], "diffsynth_moss_image_v1")
        self.assertEqual(payload["components"]["tokenizer_subpath"], "tokenizer")
        self.assertEqual(payload["preference"]["pair_count"], 3)
        self.assertNotIn("reference_source_path", payload["preference"])
