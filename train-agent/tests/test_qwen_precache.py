"""Qwen-Image-2.1 cache contracts, including unmodified legacy H3 identities."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from test_precache_shard import _write_archive
from test_train_agent import _make_config
from test_val_cache import FakeTorch
from train_agent.docker_runner import DockerRunner
from train_agent.master.api import create_master_app
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.master.precache import validate_precache_inputs
from train_agent.master.val_cache import plan_embeddings, publish_manifest
from train_agent.models import (
    PrecacheJobSpec,
    PrecacheShardRequest,
    TrainingImageInfo,
    WorkerHeartbeat,
)
from train_agent.plugins.backend_base import BackendValidationError, PrecacheContext
from train_agent.plugins.backends import precache_runner, val_cache
from train_agent.plugins.registry import PluginRegistry
from train_agent.precache import inspect_precache_shard
from train_agent.sync import verify_directory_manifest

PROFILE = "qwen_image_21"
H3 = "minimax_h3_image"
FEATURE = "qwen_image_21_sft_v1"
ENCODING = "qwen_image_21_prompt_v1"
DIGEST = "sha256:8fb98c803bab672f562268cff9e5ba2e6da959f7a69ff94b327635f849b14d38"
IMAGE = {"id": "img", "image_ref": "registry:5000/diffsynth:v2", "expected_digest": DIGEST}
BASE = {
    "job_id": "cache_job", "backend_id": "diffsynth_studio", "model_profile_id": PROFILE,
    "model_id": "model", "model_revision_sha256": "rev", "trainer_image": IMAGE,
    "target_nodes": ["spark-0"], "callback_url": "http://test.invalid",
}


def feature_request(profile=PROFILE):
    params = {
        "cache_type": "train_feature", "dataset_manifest_sha256": "ds_rev", "model_revision_sha256": "rev",
        "model_profile_id": profile, "text_encoder_precision": "bf16", "cache_schema_version": "v1",
        "resolution_profile": {"name": "1024_ar", "mode": "max_pixels", "max_pixels": 1048576,
                               "width": None, "height": None, "align_multiple": 32},
        "backend_id": "diffsynth_studio",
    }
    if profile == PROFILE:
        params["feature_version"] = FEATURE
    key = hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    job = PrecacheJobSpec(**{**BASE, **params}, dataset_id="ds", feature_cache_id="fc_1024_ar_" + key[:8])
    return job, key


def prompt_request():
    encoder = {
        "model_profile_id": PROFILE, "encoding_version": ENCODING, "backend_id": BASE["backend_id"],
        "model_revision_sha256": "rev", "cache_schema_version": "v1", "image_digest": DIGEST,
        "text_encoder_precision": "bf16",
    }
    prompts = [
        {"index": i, "text": text, "label": str(i), "seed": 42 + i,
         "encoding_key": val_cache.digest({"kind": "val_embedding_v2", "text": text, "encoder": encoder})}
        for i, text in enumerate(["梅花", "orchid", "梅花"])
    ]
    key = val_cache.manifest_key("set", "model", prompts, encoder)
    return PrecacheJobSpec(
        **BASE, cache_type="val_prompt", val_prompt_set_id="set", feature_cache_id="vc2_" + key[5:29],
        prompts=prompts, encoder_config=encoder,
    ), key


class TestQwenPrecache(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = _make_config(self.root)
        self.registry = PluginRegistry.default()
        self.model = self.registry.get_model(PROFILE)
        self.backend = self.registry.get_backend(BASE["backend_id"])

    def test_registered_for_bf16_caches_and_sft_only(self):
        caps = self.model.to_discovery_dict()["capabilities"]
        self.assertEqual(caps["required_components"], ["transformer", "text_encoder", "vae", "processor"])
        self.assertEqual(caps["tasks"], ["precache_train", "precache_val", "train_dit", "evaluation", "batch"])
        self.assertEqual(caps["objectives"], ["sft"])
        self.assertEqual(caps["text_encoder_precisions"], ["bf16"])
        self.assertEqual((caps["feature_version"], caps["encoding_version"]), (FEATURE, ENCODING))
        self.assertEqual(caps["checkpoint_format"], "diffsynth_qwen_image_21_v1")
        for task in ("evaluation", "batch"):
            self.backend.validate_task(self.model, task)
        for job, _ in (feature_request(), prompt_request()):
            self.backend.validate_precache(job, self.model)
            for precision in ("int8", "fp8"):
                with self.assertRaisesRegex(BackendValidationError, "precision"):
                    self.backend.validate_precache(job.model_copy(update={"text_encoder_precision": precision}), self.model)

    def test_feature_identity_and_container_metadata(self):
        for profile in (H3, PROFILE):
            job, key = feature_request(profile)
            model = self.registry.get_model(profile)
            self.assertEqual(self.backend.compute_cache_key(job, model), key)
            self.backend.validate_precache(job, model)
            ctx = PrecacheContext(job, model, self.config, "cache_job:r0", 1, self.root, self.root, shard_plan={})
            self.backend.build_train_precache_container(ctx, 0)
            run = json.loads((self.root / "run_spec.json").read_text(encoding="utf-8"))
            if profile == H3:
                self.assertNotIn("feature_version", run)
                self.assertNotIn("feature_version", model.to_discovery_dict()["capabilities"])
            else:
                self.assertEqual((run["feature_version"], run["cache_key"]), (FEATURE, key))
                self.assertEqual(run["components"]["processor_subpath"], "processor")
        for update in ({"feature_version": None}, {"feature_version": "stale"}, {"feature_cache_id": "fc_old"}):
            with self.assertRaises(BackendValidationError):
                self.backend.validate_precache(job.model_copy(update=update), self.model)
        fixed = job.resolution_profile.model_copy(update={"mode": "fixed", "width": 1025, "height": 1024})
        with self.assertRaisesRegex(BackendValidationError, "multiples of 32"):
            self.backend.validate_precache(job.model_copy(update={"resolution_profile": fixed}), self.model)

    def test_inputs_include_registration_revision_even_without_file_hashes(self):
        spec, _ = feature_request()
        paths = self.config.paths
        model = paths.model_root / spec.model_id
        model.mkdir(parents=True)
        (model / "weights").write_bytes(b"abc")
        revision = hashlib.sha256(b'[["weights",3,""]]model').hexdigest()
        spec.model_revision_sha256 = revision
        manifest = {"model_profile_id": PROFILE, "revision_sha256": revision,
                    "files": [{"rel_path": "weights", "size": 3, "sha256": ""}]}
        (model / "manifest.json").write_text(json.dumps(manifest))
        (model / ".verified").write_text(revision)
        self.assertEqual(verify_directory_manifest(model, revision), revision)
        dataset = paths.dataset_root / spec.dataset_id / "manifest.json"
        dataset.parent.mkdir(parents=True)
        dataset.write_text('{"revision_sha256":"ds_rev"}')
        validate_precache_inputs(paths, spec, allow_preference=False)
        dataset.write_text('{"revision_sha256":"ds_rev","purpose":"preference"}')
        with self.assertRaisesRegex(BackendValidationError, "preference"):
            validate_precache_inputs(paths, spec, allow_preference=False)
        (model / ".verified").write_text("other-revision")
        with self.assertRaisesRegex(BackendValidationError, "revision"):
            validate_precache_inputs(paths, spec, allow_preference=False)
        (model / ".verified").write_text(revision)
        (model / "manifest.json").write_text(json.dumps({**manifest, "model_profile_id": H3}))
        with self.assertRaisesRegex(BackendValidationError, "profile"):
            validate_precache_inputs(paths, spec, allow_preference=False)

    def test_resume_rejects_substituted_archive_bad_empty_and_other_keys(self):
        spec, key = feature_request()
        cache = self.root / spec.feature_cache_id
        rows = cache / "shard_0" / "0"
        rows.mkdir(parents=True)
        req = PrecacheShardRequest(feature_cache_id=cache.name, rank=0, expected_count=2, verify=True, cache_key=key)
        for path in (rows / "0.pth", rows / "1.pth", cache / "empty_prompt_embed.pt"):
            src = self.root / "tmp"
            _write_archive(src)
            precache_runner.publish(src, path, key)
        status = inspect_precache_shard(self.root, req)
        self.assertEqual(status.valid_indices, [0, 1])
        self.assertTrue(status.empty_prompt_ready)
        # Still valid PyTorch ZIPs, but not the tensors published by this encoder.
        with zipfile.ZipFile(rows / "0.pth", "a") as archive:
            archive.writestr("original/data/1", b"foreign tensor")
        (cache / "empty_prompt_embed.pt.sha256").unlink()
        status = inspect_precache_shard(self.root, req)
        self.assertEqual(status.invalid_indices, [0])
        self.assertEqual(status.valid_indices, [1])
        self.assertFalse(status.empty_prompt_ready)
        req.cache_key = "0" * 16
        self.assertEqual(inspect_precache_shard(self.root, req).invalid_indices, [0, 1])
        req.cache_key = None  # H3 still uses the original ZIP + CRC inspection.
        self.assertEqual(inspect_precache_shard(self.root, req).valid_indices, [0, 1])

    def test_prompt_cache_reuses_text_preserves_mask_and_repairs_one_file(self):
        spec, key = prompt_request()
        root = self.config.paths.val_cache_root
        directory = root / spec.feature_cache_id
        self.assertEqual(self.backend.compute_cache_key(spec, self.model), key)
        ready, missing = plan_embeddings(root, spec)
        self.assertFalse(ready)
        self.assertEqual([p.text for p in missing], ["梅花", "orchid"])
        ctx = PrecacheContext(spec.model_copy(update={"prompts": missing}), self.model, self.config,
                              "cache_job:r0", 1, self.root, directory)
        container = self.backend.build_val_precache_container(ctx)
        self.assertIn(str(self.root / "val_cache.py"), container.staged_files)
        run = json.loads((self.root / "run_spec.json").read_text(encoding="utf-8"))
        run["val_cache_dir"] = str(directory)
        self.assertEqual(run["encoder_config"], spec.encoder_config)

        def encode(inputs):
            return [dict(p, prompt_embeds=p["text"], edit_image_pad_mask=[False], prompt_embeds_mask=None)
                    for p in inputs["prompts"]]

        modules = {
            "torch": FakeTorch, "val_precache": SimpleNamespace(_encode_prompts_with_diffsynth=encode),
            PROFILE: SimpleNamespace(validate_prompt=MagicMock()),
        }
        with patch.dict(sys.modules, modules):
            val_cache.encode_missing(run)
            ready, missing = plan_embeddings(root, spec)
            self.assertEqual((len(ready), len(missing)), (2, 0))
            publish_manifest(directory, spec, key, ready)
            rows = val_cache.load_cached_prompts(directory, PROFILE)
            self.assertEqual([r["seed"] for r in rows], [42, 43, 44])
            self.assertEqual(rows[0]["prompt_embeds"], rows[2]["prompt_embeds"])
            self.assertIsNone(rows[0]["prompt_embeds_mask"])
            self.assertEqual(rows[0]["edit_image_pad_mask"], [False])
            self.assertNotIn("text_token_tags", rows[0])
            with self.assertRaisesRegex(ValueError, "encoding"):
                val_cache.load_cached_prompts(directory, H3)
            val_cache.verify_entry(root, ready[1]).write_bytes(b"corrupt")
            self.assertEqual([p.text for p in plan_embeddings(root, spec)[1]], ["orchid"])
        spec.encoder_config.pop("encoding_version")
        with self.assertRaisesRegex(BackendValidationError, "encoding_version"):
            self.backend.validate_precache(spec, self.model)


class TestPrecacheImageCheck(unittest.IsolatedAsyncioTestCase):
    async def test_check_each_selected_image_before_a_job_can_be_created(self):
        config = _make_config(Path(self.enterContext(tempfile.TemporaryDirectory())))
        docker = MagicMock(spec=DockerRunner)
        app = create_master_app(config, docker=docker, enable_watchdog=False)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://master",
        ))
        orch = app.state.orchestrator
        orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id="spark-1", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker",
            hardware={}, inventory={},
        ))
        path = "/api/v1/images/check-precache"
        query = {
            "backend_id": BASE["backend_id"], "model_profile_id": PROFILE, "task": "precache_train",
            "target_nodes": ["spark-0"], "image_ref": IMAGE["image_ref"], "expected_digest": DIGEST,
        }
        legacy = TrainingImageInfo(image_id="sha256:" + "b" * 64, image_digest=DIGEST)
        capable = legacy.model_copy(update={
            "model_profiles": H3 + "," + PROFILE, "profile_tasks": {PROFILE: "v1:precache_train,precache_val"},
        })
        docker.inspect_training_image.return_value = legacy
        self.assertEqual((await client.post(path, json=query)).status_code, 401)
        client.headers["Authorization"] = "Bearer srv-tok"
        self.assertEqual((await client.post(path, json=query)).status_code, 409)
        self.assertEqual((await client.post(path, json={**query, "model_profile_id": H3})).status_code, 200)
        docker.inspect_training_image.return_value = capable
        self.assertEqual((await client.post(path, json={**query, "task": "precache_val"})).status_code, 200)
        query["target_nodes"].append("spark-1")
        self.assertEqual((await client.post(path, json={**query, "task": "precache_val"})).status_code, 409)
        with patch.object(RemoteWorkerClient, "inspect_training_image", return_value=capable) as remote:
            self.assertEqual((await client.post(path, json=query)).json(), {
                "model_profile_id": PROFILE, "task": "precache_train", "image_digest": DIGEST,
            })
            for incompatible in (legacy, capable.model_copy(update={"image_id": DIGEST}),
                                 capable.model_copy(update={"profile_tasks": {PROFILE: "v1:precache_val"}}), None):
                remote.return_value = incompatible
                failed = await client.post(path, json=query)
                self.assertEqual(failed.status_code, 409)
                self.assertIn("spark-1", failed.json()["detail"])
        self.assertFalse(orch._jobs)
        docker.pull_image.assert_not_called()
        docker.start.assert_not_called()
