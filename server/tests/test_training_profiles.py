"""The Server resolves model defaults from the selected resource, not the first plugin."""

import hashlib
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from server.app.services.train_agent_client import FALLBACK_PLUGINS
from server.tests.test_evaluations import API, CACHE, EvaluationFixture

JOBS = "/api/training/jobs"


class TrainingProfilesTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.profile = deepcopy(FALLBACK_PLUGINS["models"][0])
        self.profile.update(id="test_model", family="test", display_name="Test model")
        self.profile["defaults"].update(
            target_modules=["image.test"], forbidden_modules=[], lora_rank=8, lora_alpha=4.0,
            timestep_weighting="native", learning_rate=1e-4,
            validation_steps=40, validation_cfg=2.0, validation_width=1024, validation_height=768,
        )
        self.profile["capabilities"].update(
            objectives=["sft"], micro_batch_sizes=[1], timestep_weightings=["native"],
            model_precisions=["bf16"], text_encoder_precisions=["bf16"], custom_target_modules=False,
            training_adapter=False, parallel_steps=[40], cfg_scale=[1.0, 2.0],
            encoding_version="test_prompt_v1", checkpoint_format="test_lora_v1",
        )
        self.profile["comfyui_lora_format"]["key_prefix"] = "test."
        self.agent.get_plugins.return_value = {"models": [*FALLBACK_PLUGINS["models"], self.profile]}
        with self.db:
            self.db.execute("UPDATE local_models SET model_profile_id='test_model' WHERE id='m'")
            self.db.execute("UPDATE lora_assets SET model_profile_id='test_model' WHERE id='lora_test'")
            self.db.execute("UPDATE trainer_images SET image_digest=?", ("sha256:" + "a" * 64,))
        self.request = {"display_name": "test", "train_cache_id": "fc_old", "validation": {"enabled": False}}

    def test_resolve_partial_defaults_and_freeze_model_identity(self):
        cache = self.client.get(CACHE).json()["items"][0]
        self.assertEqual(cache["model_profile_id"], self.profile["id"])
        result = self.client.post(JOBS, json={
            **self.request, "lora": {"rank": 16}, "training": {"caption_dropout": 0},
        })
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.agent.submit_train_job.call_args.args[0]
        self.assertEqual(spec["model_profile_id"], self.profile["id"])
        self.assertEqual(spec["train_cache_key"], "train")
        self.assertEqual(spec["model_revision_sha256"], "rev")
        self.assertEqual(spec["lora"], {"rank": 16, "alpha": 4.0, "target_modules": ["image.test"], "extra_exclude": []})
        self.assertEqual(spec["training"]["learning_rate"], 1e-4)
        self.assertEqual(spec["training"]["timestep_weighting"], "native")
        self.assertEqual(spec["training"]["caption_dropout"], 0)
        self.assertFalse(spec["validation"]["enabled"])
        self.assertEqual(spec["validation"]["steps"], 40)
        frozen = self.repo.train_jobs.get(spec["job_id"])["spec"]
        self.assertEqual(frozen["comfyui_lora_format"]["key_prefix"], "test.")
        self.assertEqual(frozen["checkpoint_format"], "test_lora_v1")
        self.assertNotIn("comfyui_lora_format", spec)

    def test_non_h3_validation_and_evaluation_share_the_same_manifest(self):
        self.cache(self.sid)
        cached = self.complete_cache()
        self.assertEqual(cached["encoder_config"]["encoding_version"], "test_prompt_v1")
        result = self.client.post(JOBS, json={
            **self.request, "val_cache_id": cached["feature_cache_id"],
            "validation": {"enabled": True, "parallel_generation": True},
        })
        self.assertEqual(result.status_code, 202, result.text)
        val = result.json()["spec"]["validation"]
        self.assertEqual((val["steps"], val["cfg_scale"], val["width"], val["height"]), (40, 2.0, 1024, 768))
        self.post_runs(val_cache_id=cached["feature_cache_id"], weights=[1])
        evaluation = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(evaluation["inference_steps"], 40)
        self.assertEqual(evaluation["cfg_scale"], 2.0)
        self.assertEqual(evaluation["model_profile_id"], "test_model")
        self.agent.submit_precache_job.assert_called_once()
        self.profile["capabilities"]["encoding_version"] = "test_prompt_v2"
        for url, body in ((JOBS, self.request), (API, self.body)):
            response = self.client.post(url, json={**body, "val_cache_id": cached["feature_cache_id"]})
            self.assertEqual(response.status_code, 409, response.text)

    def test_unsupported_combinations_do_not_create_jobs(self):
        sizes = self.client.get("/api/training/batch-sizes", params={"train_cache_id": "fc_old"})
        self.assertEqual(sizes.json()["micro_batch_sizes"], [1])
        for conflict in (
            {"model_precision": "fp8"},
            {"training": {"micro_batch_size": 2}},
            {"training": {"timestep_weighting": "pdd_balanced"}},
            {"training_adapter": "h3.safetensors"},
            {"lora": {"target_modules": ["attn.qkv_proj"]}},
            {"validation": {"enabled": True, "parallel_generation": True, "steps": 6}},
            {"validation": {"width": 1025}},
            {"training": {"objective": "flow_dpo"}, "preference_version_id": "v"},
        ):
            with self.subTest(conflict=conflict):
                response = self.client.post(JOBS, json={**self.request, **conflict})
                self.assertEqual(response.status_code, 422, response.text)
        self.agent.get_batch_sizes.assert_not_called()
        self.agent.submit_train_job.assert_not_called()
        self.assertEqual(len(self.repo.train_jobs.list()), 1)

    def test_unknown_duplicate_and_offline_profiles_never_default_to_h3(self):
        for data in ({}, {"models": [self.profile, self.profile]}, {"source": "fallback", **FALLBACK_PLUGINS}):
            self.agent.get_plugins.return_value = data
            for url, body in ((JOBS, self.request), (API, self.body),
                              (CACHE + "/val", {"model_id": "m", "val_prompt_set_id": self.sid})):
                result = self.client.post(url, json=body)
                self.assertEqual(result.status_code, 409, result.text)
        self.agent.submit_train_job.assert_not_called()
        self.agent.submit_precache_job.assert_not_called()

    def test_legacy_images_do_not_bypass_compatibility_checks_at_batch_one(self):
        for option in ({"status": "deprecated"}, {"backend_id": "other"}, {"cache_schema_version": "v3"}):
            image = self.repo.trainer_images.create({
                "backend_id": "diffsynth_studio", "image_ref": "test:" + next(iter(option)),
                "image_digest": "sha256:test", **option,
            })
            result = self.client.post(JOBS, json={**self.request, "trainer_image_id": image["id"]})
            self.assertEqual(result.status_code, 409, result.text)
        self.agent.submit_train_job.assert_not_called()

    def test_only_legacy_h3_can_fall_back_to_the_pre_profile_contract(self):
        with self.db:
            self.db.execute("UPDATE local_models SET model_profile_id='minimax_h3_image' WHERE id='m'")
        self.agent.get_plugins.return_value = {"models": [{"id": "minimax_h3_image"}]}
        result = self.client.post(JOBS, json=self.request)
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.agent.submit_train_job.call_args.args[0]
        self.assertEqual(spec["validation"]["steps"], 6)
        self.assertEqual(spec["training"]["timestep_weighting"], "pdd_balanced")
        self.assertEqual(spec["lora"]["rank"], 64)
        self.assertNotIn("model_revision_sha256", spec)
        self.assertNotIn("train_cache_key", spec)

    def test_weights_only_binds_selected_checkpoint_instead_of_stale_parent(self):
        result = self.client.post(JOBS, json=self.request)
        self.assertEqual(result.status_code, 202, result.text)
        job = result.json()["id"]
        self.repo.train_jobs.update(job, status="failed")
        path = self.root / "jobs" / job / "checkpoints" / "step_000001.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"selected")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint = self.repo.lora_checkpoints.upsert(job, {
            "step": 1, "file_path": str(path), "sha256": digest, "file_size_bytes": path.stat().st_size,
        })
        response = self.client.post(f"{JOBS}/{job}/resume", json={
            "resume_mode": "weights_only", "weights_fallback_checkpoint_id": checkpoint["id"],
        })
        self.assertEqual(response.status_code, 202, response.text)
        binding = self.agent.resume_job.call_args.args[1]
        self.assertEqual(binding["weights_fallback_checkpoint_id"], checkpoint["id"])
        self.assertEqual(binding["weights_fallback_checkpoint_path"], str(path))
        self.assertEqual(binding["weights_fallback_checkpoint_sha256"], digest)
        self.assertEqual(self.repo.train_jobs.get(job)["spec"]["init_checkpoint_sha256"], digest)

    def test_h3_high_resolution_presets_match_fallback_and_precache(self):
        agent_src = str(Path(__file__).resolve().parents[2] / "train-agent" / "src")
        with patch.object(sys, "path", [agent_src, *sys.path]):
            from train_agent.models import PrecacheJobSpec
            from train_agent.plugins.registry import PluginRegistry

        registry = PluginRegistry.default()
        model = registry.get_model("minimax_h3_image")
        backend = registry.get_backend("diffsynth_studio")
        presets = model.to_discovery_dict()["resolution_presets"]
        self.assertEqual(presets, FALLBACK_PLUGINS["models"][0]["resolution_presets"])
        self.assertEqual(presets[0]["name"], "720p_ar")
        with self.db:
            self.db.execute("UPDATE local_models SET model_profile_id='minimax_h3_image' WHERE id='m'")
        self.agent.get_plugins.return_value = {"source": "fallback", **FALLBACK_PLUGINS}
        source = {"dataset_id": "d", "model_id": "m"}
        for name, pixels in (("2k_ar", 2560 * 1440), ("4k_ar", 3840 * 2160)):
            with self.subTest(name=name):
                preset, = [p for p in presets if p["name"] == name]
                resolution = {k: v for k, v in preset.items() if k != "label"}
                self.assertEqual(resolution, {
                    "name": name, "mode": "max_pixels", "max_pixels": pixels, "align_multiple": 32,
                })
                response = self.client.post(CACHE + "/train", json={
                    **source, "resolution_profile": {"name": name},
                })
                self.assertEqual(response.status_code, 202, response.text)
                spec = PrecacheJobSpec.model_validate(self.agent.submit_precache_job.call_args.args[0])
                backend.validate_precache(spec, model)
                self.assertEqual(spec.resolution_profile.model_dump(exclude_none=True), resolution)
                cache = response.json()["feature_cache"]
                self.assertEqual(cache["resolution_profile"], name)
                self.assertEqual(cache["cache_key"], backend.compute_cache_key(spec, model))
                self.repo.feature_caches.update_status(cache["id"], status="ready")
                explicit = self.client.post(CACHE + "/train", json={**source, "resolution_profile": resolution})
                self.assertTrue(explicit.json()["reused"], explicit.text)
                self.assertEqual(explicit.json()["feature_cache"]["id"], cache["id"])

    def test_h3_profile_round_trip_with_current_agent(self):
        source = str(Path(__file__).resolve().parents[2] / "train-agent" / "src")
        with patch.object(sys, "path", [source, *sys.path]):
            from train_agent.models import TrainJobSpec
            from train_agent.plugins.registry import PluginRegistry

        with self.db:
            self.db.execute("UPDATE local_models SET model_profile_id='minimax_h3_image' WHERE id='m'")
        registry = PluginRegistry.default()
        self.agent.get_plugins.return_value = registry.to_discovery_payload()
        result = self.client.post(JOBS, json={**self.request, "training": {"caption_dropout": 0}})
        self.assertEqual(result.status_code, 202, result.text)
        spec = TrainJobSpec.model_validate(self.agent.submit_train_job.call_args.args[0])
        model = registry.get_model(spec.model_profile_id)
        registry.get_backend(spec.backend_id).validate_train(spec, model)
        self.assertEqual(spec.lora.target_modules, model.lora.target_modules)
        self.assertEqual(spec.validation.steps, model.validation.default_steps)
        self.assertEqual(spec.training.timestep_weighting, model.capabilities.default_timestep_weighting)
        self.assertEqual(spec.training.caption_dropout, 0)
        self.assertEqual(spec.model_revision_sha256, "rev")
        self.assertEqual(spec.train_cache_key, "train")
