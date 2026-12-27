"""Model capabilities, legacy image compatibility and immutable dispatch."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from test_train_agent import _make_config
from train_agent.docker_runner import DockerRunner
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState
from train_agent.models import (
    ImagePullResponse,
    PreflightResponse,
    ResumeJobRequest,
    TrainingImageInfo,
    TrainJobSpec,
)
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.plugins.backends.diffsynth_studio import DiffSynthStudioBackend
from train_agent.plugins.model_schema import ModelProfile
from train_agent.plugins.registry import PluginRegistry
from train_agent.worker.api import create_worker_app

H3 = "minimax_h3_image"
REF = "registry.example.org/trainer:2026"
DIGEST = "sha256:" + "1" * 64
IMAGE_ID = "sha256:" + "2" * 64
LEGACY = TrainingImageInfo(image_id=IMAGE_ID, image_digest=DIGEST)


class TestBackend(DiffSynthStudioBackend):
    implemented_profiles = frozenset({H3, "tiny"})


def tiny_profile():
    return ModelProfile.model_validate({
        "id": "tiny", "display_name": "Tiny", "family": "test",
        "compatible_backends": ["diffsynth_studio"],
        "architecture": {"type": "tiny", "resolution_multiple": 16, "vae_scale_factor": 8, "latent_channels": 4},
        "components": {"text_encoder_type": "test"},
        "memory": {"min_available_gb": 1, "precache_peak_gb": 1},
        "lora": {"default_rank": 8, "default_alpha": 8, "target_modules": ["linear"]},
        "validation": {"default_steps": 40, "default_cfg": 1.0, "default_width": 512, "default_height": 512},
        "comfyui_lora_format": {"key_prefix": "tiny."},
        "capabilities": {
            "tasks": ["train_dit", "precache_train"], "required_components": ["transformer"],
            "encoding_version": "tiny_v1", "checkpoint_format": "tiny_lora_v1",
            "default_timestep_weighting": "model_default", "timestep_weightings": ["model_default"],
            "default_learning_rate": 0.0001,
        },
    })


def make_job(profile_id=H3, **overrides):
    return TrainJobSpec(
        job_id="job", backend_id="diffsynth_studio", model_profile_id=profile_id,
        target_nodes=["spark-0"], dataset_id="ds", train_cache_id="fc",
        model_weights={"model_id": "m"},
        runtime={"trainer_image": {"id": "image", "image_ref": REF, "expected_digest": DIGEST},
                 "callback_url": "http://unused"},
        **overrides,
    )


class TestModelProfiles(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = _make_config(self.root)
        self.registry = PluginRegistry.default()
        self.docker = MagicMock(spec=DockerRunner)
        self.orch = JobOrchestrator(self.cfg, self.registry, docker=self.docker)
        self.orch._emit_event = AsyncMock()
        self.orch.local_executor.preflight = AsyncMock(return_value=PreflightResponse(node_id="spark-0", ok=True))

    def test_unknown_implementation_and_duplicate_declarations_cannot_register(self):
        with self.assertRaisesRegex(ValueError, "implementation"):
            self.registry.register_model(tiny_profile())
        with self.assertRaisesRegex(ValueError, "Duplicate backend"):
            self.registry.register_backend(DiffSynthStudioBackend())
        source = Path(__file__).parents[1] / "src/train_agent/plugins/models/minimax_h3_image.toml"
        (self.root / "renamed.toml").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate model"):
            PluginRegistry.default(self.root)
        with self.assertRaisesRegex(ValueError, "implementation"):
            self.registry.register_model(tiny_profile().model_copy(update={"compatible_backends": ["missing"]}))

    def test_incomplete_profile_never_inherits_h3_architecture_or_defaults(self):
        for group, field in (("architecture", "latent_channels"), ("components", "text_encoder_type"),
                             ("memory", "min_available_gb"), ("memory", "precache_peak_gb"),
                             ("validation", "default_steps"), ("validation", "default_width"),
                             ("lora", "default_rank"), ("comfyui_lora_format", "key_prefix")):
            data = tiny_profile().model_dump()
            del data[group][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                ModelProfile.model_validate(data)

    async def test_registered_profile_supplies_partial_defaults_and_rejects_h3_overrides(self):
        reg = PluginRegistry()
        reg.register_backend(TestBackend())
        reg.register_model(tiny_profile())
        self.orch.registry = reg
        self.orch._run_train_pipeline = AsyncMock()
        profile = reg.to_discovery_payload()["models"][0]
        self.assertEqual(profile["capabilities"]["resolution_multiple"], 16)
        self.assertEqual(profile["defaults"]["validation_steps"], 40)
        for field, invalid in (
            ("training", {"timestep_weighting": "pdd_balanced"}),
            ("lora", {"target_modules": ["attn.qkv_proj"]}),
            ("validation", {"enabled": True, "val_cache_id": "vc2_a", "parallel_generation": True}),
        ):
            with self.subTest(field=field), self.assertRaises(BackendValidationError):
                await self.orch.submit_train_job(make_job("tiny", **{field: invalid}))
        self.assertFalse(self.orch._jobs)
        spec = make_job("tiny", lora={"rank": 16}, training={"caption_dropout": 0},
                        validation={"enabled": False, "eval_at_step_zero": False})
        state = await self.orch.submit_train_job(spec)
        await self.orch._tasks["job"]
        self.assertEqual(state.spec["lora"], {
            "rank": 16, "alpha": 8, "target_modules": ["linear"], "extra_exclude": [], "layer_range": None,
        })
        self.assertEqual(state.spec["training"]["timestep_weighting"], "model_default")
        self.assertEqual(state.spec["training"]["learning_rate"], 0.0001)
        self.assertEqual(state.spec["training"]["caption_dropout"], 0)
        self.assertEqual(state.spec["validation"]["steps"], 40)
        self.assertFalse(state.spec["validation"]["eval_at_step_zero"])

    def test_declared_tasks_cannot_expand_static_capabilities_or_fall_back_to_h3(self):
        image = {"Id": IMAGE_ID, "RepoDigests": ["registry.example.org/trainer@" + DIGEST], "Config": {"Labels": {
            "org.diffusionstation.model_profiles": "tiny",
            "org.diffusionstation.profile.tiny": "v1:train_dit,evaluation",
            "org.diffusionstation.h3.micro_batch_sizes": "1,2",
            "private-data": "unrelated",
        }}}
        with patch.object(DockerRunner, "_run_cmd", return_value=subprocess.CompletedProcess([], 0, json.dumps([image]))):
            info = DockerRunner().inspect_training_image(REF)
        self.assertNotIn("private", info.model_dump_json())
        tiny, backend = tiny_profile(), TestBackend()
        backend.validate_image(tiny, "train_dit", info)
        self.assertEqual(backend.micro_batch_sizes(tiny, info), [1])
        h3 = self.registry.get_model(H3)
        backend.validate_image(h3, "train_dit", LEGACY)
        for model, task, candidate in [
            (tiny, "precache_train", info), (tiny, "evaluation", info),
            (tiny, "train_dit", LEGACY), (h3, "train_dit", info),
            (tiny, "train_dit", info.model_copy(update={"profile_tasks": {"tiny": "v2:train_dit"}})),
        ]:
            with self.subTest(model=model.id, task=task), self.assertRaises(BackendValidationError):
                backend.validate_image(model, task, candidate)

    def test_h3_4k_dynamic_preset_allows_verified_bf16_sft_batches(self):
        model = self.registry.get_model(H3)
        self.assertEqual(model.to_discovery_dict()["capabilities"]["micro_batch_sizes"], [1, 2, 4, 8])
        presets = model.to_discovery_dict()["resolution_presets"]
        preset = next(p for p in presets if p["name"] == "4k_ar")
        self.assertNotIn("B=1", preset["label"])
        self.assertEqual((preset["mode"], preset["max_pixels"], preset["align_multiple"]),
                         ("max_pixels", 3840 * 2160, 32))
        backend = self.registry.get_backend("diffsynth_studio")
        old = LEGACY.model_copy(update={"h3_micro_batch_sizes": "1,2", "qwen_image_21_micro_batch_sizes": "1,2,4,8"})
        current = LEGACY.model_copy(update={"h3_micro_batch_sizes": "1,2,4,8"})
        for batch in (1, 2, 4, 8):
            with self.subTest(batch=batch):
                job = make_job(resolution_profile={k: v for k, v in preset.items() if k != "label"},
                               training={"micro_batch_size": batch}, train_cache_item_count=batch)
                backend.validate_train(job, model, current)
                if batch <= 2:
                    backend.validate_train(job, model, old)
                else:
                    with self.assertRaisesRegex(BackendValidationError, "verified"):
                        backend.validate_train(job, model, old)
                    with self.assertRaisesRegex(BackendValidationError, "Not enough samples"):
                        backend.validate_train(job.model_copy(update={"train_cache_item_count": batch - 1}), model, current)

    def test_v2_encoder_identity_preserves_only_legacy_omissions(self):
        backend = self.registry.get_backend("diffsynth_studio")
        model = self.registry.get_model(H3)
        backend.validate_prompt_encoder(model, {}, cache_schema="v1")
        backend.validate_prompt_encoder(model, {"model_profile_id": H3, "encoding_version": "minimax_h3_prompt_v2"})
        for wrong in ({"model_profile_id": "other"}, {"backend_id": "other"},
                      {"encoding_version": "other"}, {"cache_schema_version": "other"}):
            with self.subTest(**wrong), self.assertRaises(BackendValidationError):
                backend.validate_prompt_encoder(model, wrong, cache_schema="v1")
        with self.assertRaises(BackendValidationError):
            backend.validate_prompt_encoder(tiny_profile(), {})

    async def test_mixed_agent_versions_negotiate_image_labels(self):
        self.docker.inspect_training_image.return_value = LEGACY.model_copy(
            update={"model_profiles": H3, "profile_tasks": {H3: "v1:train_dit"}}
        )
        app = create_worker_app(_make_config(self.root, "worker"), docker=self.docker, enable_heartbeat_loop=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker",
                                     headers={"X-Cluster-Secret": "cls-sec"}) as client:
            old = await client.post("/worker/v1/images/inspect", json={"image_ref": REF})
            new = await client.post("/worker/v1/images/inspect?profiles=true", json={"image_ref": REF})
        self.assertEqual(old.status_code, 200)
        self.assertNotIn("profile_tasks", old.json())
        self.assertNotIn("model_profiles", old.json())
        self.assertEqual(new.json()["profile_tasks"], {H3: "v1:train_dit"})

        worker = AsyncMock()
        worker.inspect_training_image.side_effect = httpx.HTTPStatusError(
            "older worker", request=httpx.Request("POST", "http://worker"), response=httpx.Response(404),
        )
        job = ManagedJobState("job", "train", "job:r0", "running", "preflight", ["spark-0", "spark-1"],
                              make_job().model_dump(), "")
        with patch.object(self.orch, "_executor_for", side_effect=[self.orch.local_executor, worker] * 2):
            self.assertEqual(await self.orch._inspect_launch_image(job, REF, DIGEST), IMAGE_ID)
            with self.assertRaises(httpx.HTTPStatusError):
                await self.orch._inspect_launch_image(job, REF, "any")

    async def test_reject_foreign_resume_before_trimming_history(self):
        self.orch._run_train_pipeline = AsyncMock()
        job = await self.orch.submit_train_job(make_job())
        await self.orch._tasks["job"]
        job.status = "failed"
        directory = self.cfg.paths.jobs_root / job.job_id
        step = directory / "resume_states/step_000001"
        step.mkdir(parents=True)
        (step.parent / "latest.json").write_text(json.dumps({
            "step": 1, "state_dir": step.name, "complete_ranks": [0],
        }))
        (step / "random_states_0.pkl").touch()
        (directory / "metrics.jsonl").write_text('{"step":2}\n')
        identity = TrainJobSpec.model_validate(job.spec).model_identity(self.registry.get_model(H3))
        for field in ("model_id", "model_profile_id", "lora", "image_digest"):
            (step / "trainer_meta.json").write_text(json.dumps({
                "step": 1, "model_identity": {**identity, field: "different"},
            }))
            with self.subTest(field=field), self.assertRaisesRegex(BackendValidationError, "snapshot model"):
                await self.orch.resume_train_job(job.job_id, ResumeJobRequest(expected_resume_step=1))
            self.assertEqual((directory / "metrics.jsonl").read_text(), '{"step":2}\n')
        (step / "trainer_meta.json").write_text(json.dumps({"step": 1, "model_identity": identity}))
        await self.orch.resume_train_job(job.job_id, ResumeJobRequest(expected_resume_step=1))
        await self.orch._tasks["job"]
        self.assertNotIn('"step":2', (directory / "metrics.jsonl").read_text())

    async def test_sft_restart_uses_selected_weights_with_or_without_parent(self):
        self.orch._run_train_pipeline = AsyncMock()
        job = await self.orch.submit_train_job(make_job())
        await self.orch._tasks["job"]
        source = self.root / "selected.safetensors"
        source.write_bytes(b"selected")
        request = ResumeJobRequest(
            resume_mode="weights_only", weights_fallback_checkpoint_id="selected",
            weights_fallback_checkpoint_path=str(source),
            weights_fallback_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        for parent in (None, "original"):
            job.status = "failed"
            job.spec.update(init_checkpoint_id=parent, init_checkpoint_sha256="1" * 64 if parent else None)
            job = await self.orch.resume_train_job(job.job_id, request)
            await self.orch._tasks["job"]
            self.assertEqual(job.spec["init_checkpoint_id"], "selected")
            self.assertEqual(job.spec["init_checkpoint_sha256"], request.weights_fallback_checkpoint_sha256)
            self.assertEqual(job.spec["init_checkpoint_source_path"], str(source))
        job.status = "failed"
        source.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            await self.orch.resume_train_job(job.job_id, request)
        self.assertIs(self.orch._jobs[job.job_id], job)

    async def test_legacy_single_sample_pulls_then_rechecks_and_launches_by_id(self):
        cache = self.cfg.paths.cache_root / "fc"
        cache.mkdir(parents=True)
        (cache / ".verified").touch()
        model = self.cfg.paths.model_root / "m"
        model.mkdir(parents=True)
        (model / "manifest.json").write_text('{"revision_sha256":"rev"}')
        self.orch._monitor_training_until_done = AsyncMock()
        self.docker.start.return_value = "container"
        ex = self.orch.local_executor
        ex.preflight.side_effect = [
            PreflightResponse(node_id="spark-0", ok=False, needs_image_pull=True),
            PreflightResponse(node_id="spark-0", ok=True),
        ]
        ex.pull_image = AsyncMock(return_value=ImagePullResponse(image_ref=REF, actual_digest=DIGEST, matched=True))
        self.docker.inspect_training_image.return_value = LEGACY
        job = await self.orch.submit_train_job(make_job(
            model_revision_sha256="rev", cache_schema_version="v1", upstream_commit="ref",
        ))
        await self.orch._tasks[job.job_id]
        self.assertEqual(job.status, "succeeded", job.error_detail)
        ex.pull_image.assert_awaited_once()
        self.assertEqual(self.docker.inspect_training_image.call_count, 2)
        self.assertEqual(self.docker.start.call_args.args[0].image_ref, IMAGE_ID)
        self.assertEqual(job.spec["runtime"]["trainer_image"]["image_ref"], REF)
        run = json.loads((self.cfg.paths.jobs_root / "job/run_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(run["model_revision_sha256"], "rev")
        self.assertEqual(run["upstream_commit"], "ref")
        self.assertEqual(run["image_digest"], DIGEST)
        self.assertEqual(run["text_encoder_precision"], "bf16")
        self.assertEqual(run["checkpoint_format"], "diffsynth_h3_v1")

    async def test_cache_and_model_identity_conflicts_are_rejected_before_registration(self):
        cache = self.cfg.paths.cache_root / "fc"
        cache.mkdir(parents=True)
        (cache / ".verified").write_text("different")
        model = self.cfg.paths.model_root / "m"
        model.mkdir(parents=True)
        (model / "manifest.json").write_text('{"revision_sha256":"rev","model_profile_id":"tiny"}')
        for bad in ({"model_revision_sha256": "rev"}, {"train_cache_key": "wanted"}):
            with self.subTest(**bad), self.assertRaises(BackendValidationError):
                await self.orch.submit_train_job(make_job(**bad))
        self.assertFalse(self.orch._jobs)
        self.docker.start.assert_not_called()

    async def test_each_launch_checks_task_labels_and_stale_worker(self):
        image = LEGACY.model_copy(update={"model_profiles": H3, "profile_tasks": {H3: "v1:train_dit"}})
        self.docker.inspect_training_image.return_value = image
        for kind, fields in [
            ("precache", {"cache_type": "train_feature"}), ("precache", {"cache_type": "val_prompt"}),
            ("eval", {"type": "batch"}), ("eval", {"type": "evaluation"}),
        ]:
            job = ManagedJobState("job", kind, "job:r0", "running", "preflight", ["spark-0"],
                                  {**make_job().model_dump(), **fields}, "")
            with self.subTest(kind=kind, fields=fields), self.assertRaisesRegex(BackendValidationError, "v1 support"):
                await self.orch._run_preflight_and_align_images(
                    job=job, image_ref=REF, expected_digest=DIGEST, min_mem_gb=0, require_rdma=False,
                )
        job = ManagedJobState("job", "train", "job:r0", "running", "preflight", ["spark-0", "spark-1"],
                              make_job().model_dump(), "")
        worker = AsyncMock()
        worker.inspect_training_image.return_value = image.model_copy(update={"model_profiles": "other"})
        with (patch.object(self.orch, "_executor_for", side_effect=[self.orch.local_executor, worker]),
              self.assertRaisesRegex(BackendValidationError, "spark-1")):
            await self.orch._inspect_launch_image(job, REF, DIGEST)
        job.target_nodes = ["spark-0"]
        job.launch_image_id = IMAGE_ID
        with self.assertRaisesRegex(BackendValidationError, "digest mismatch"):
            await self.orch._recheck_launch_image(job, REF, IMAGE_ID)
        self.docker.start.assert_not_called()
