"""Qwen registration and both cache contracts using the installed Agent's real profile."""

import hashlib
import json
import struct
import sys
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from server.app.services.qwen_image_21 import P2_ENCODER, PROFILE_ID
from server.app.utils.errors import ServiceError
from server.tests.test_evaluations import API, CACHE, EvaluationFixture

MODELS = "/api/training/models"
TRAIN = CACHE + "/train"
VAL = CACHE + "/val"
JOBS = "/api/training/jobs"
PUBLISH = "/api/loras/assets/publish"
PROBE = "/api/training/generation-image"
P3 = "sha256:" + "b" * 64
PRESET = {"name": "1024_ar", "mode": "max_pixels", "max_pixels": 1048576, "align_multiple": 32}
HD_PRESET = {**PRESET, "name": "1080p_ar", "max_pixels": 1920 * 1080}
SIZES = "/api/training/batch-sizes"


def config(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def weight(path, name):
    header = json.dumps({name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")


def make_bundle(root):
    classes = {
        "text_encoder": "Qwen3VLForConditionalGeneration", "processor": "Qwen3VLProcessor",
        "transformer": "QwenImage21Transformer2DModel", "vae": "AutoencoderKLQwenImage21",
    }
    config(root / "model_index.json", {
        "_class_name": "QwenImage21Pipeline", **{k: ["library", v] for k, v in classes.items()},
    })
    config(root / "transformer/config.json", {"_class_name": classes["transformer"], "num_layers": 32, "in_channels": 64})
    config(root / "vae/config.json", {"_class_name": classes["vae"], "z_dim": 64, "in_channels": 4, "out_channels": 4})
    config(root / "text_encoder/config.json", {
        "model_type": "qwen3_vl", "text_config": {"hidden_size": 4096, "num_hidden_layers": 36},
    })
    config(root / "processor/preprocessor_config.json", {"processor_class": classes["processor"]})
    config(root / "processor/tokenizer_config.json", {"chat_template": "test"})
    config(root / "processor/tokenizer.json", {"model": {}})
    weight(root / "transformer/diffusion_pytorch_model.safetensors", "proj")
    weight(root / "vae/diffusion_pytorch_model.safetensors", "conv")
    shards = {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
    config(root / "text_encoder/model.safetensors.index.json", {"weight_map": shards})
    for name, filename in shards.items():
        weight(root / "text_encoder" / filename, name)
    config(root / ".cache/huggingface/junk.json", {})
    config(root / "third_party/training/args.json", {})


class QwenFixture(EvaluationFixture):
    def setUp(self):
        super().setUp()
        src = Path(__file__).resolve().parents[2] / "train-agent/src"
        with patch.object(sys, "path", [str(src), *sys.path]):
            from train_agent.models import (
                EvalJobSpec,
                GenerationImageRequest,
                PrecacheImageRequest,
                PrecacheJobSpec,
                TrainingImageInfo,
                TrainJobSpec,
            )
            from train_agent.plugins.registry import PluginRegistry

        self.registry = PluginRegistry.default()
        self.agent.get_plugins.return_value = self.registry.to_discovery_payload()
        self.spec_type = PrecacheJobSpec
        self.train_spec_type = TrainJobSpec
        self.eval_spec_type = EvalJobSpec
        self.training_image = TrainingImageInfo(
            image_id="sha256:" + "c" * 64, image_digest=P3, model_profiles=PROFILE_ID,
            profile_tasks={PROFILE_ID: "v1:precache_train,precache_val,train_dit,evaluation,batch",
                           PROFILE_ID + ".encoder_digest": P2_ENCODER},
        )

        def preflight(body):
            probe = PrecacheImageRequest.model_validate(body)
            return {"image_digest": probe.expected_digest, "task": probe.task, "model_profile_id": probe.model_profile_id}

        self.agent.check_precache_image.side_effect = preflight

        def generation(body):
            probe = GenerationImageRequest.model_validate(body)
            return {
                "image_digest": probe.expected_digest, "task": probe.task, "model_profile_id": probe.model_profile_id,
                "encoder_image_digest": P2_ENCODER,
            }

        self.agent.check_generation_image.side_effect = generation
        self.agent.get_cluster_status.return_value = {
            "agent_online": True, "supports_checkpoint_evaluation": True, "supports_batch_evaluation": True,
        }
        with self.db:
            self.db.execute("UPDATE trainer_images SET image_digest=?", (P2_ENCODER,))
        self.bundle = self.root / "repo/snapshots/version"
        make_bundle(self.bundle)
        self.request = {
            "display_name": "Qwen", "model_profile_id": PROFILE_ID, "source_paths": {"root": str(self.bundle)},
        }

    def register(self, **overrides):
        response = self.client.post(MODELS, json={**self.request, **overrides})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()


class QwenCacheTests(QwenFixture):
    def test_register_and_assemble_only_required_files(self):
        first = self.register()
        mounted = Path(first["mount_dir"])
        self.assertEqual((mounted / ".verified").read_text().strip(), first["revision_sha256"])
        self.assertFalse((mounted / "files/.cache").exists())
        self.assertFalse((mounted / "files/third_party").exists())
        assembled = self.register(bind_mode="component_assembly", source_paths={
            k: str(self.bundle / k) for k in ("text_encoder", "transformer", "processor", "vae")
        })
        self.assertEqual(assembled["revision_sha256"], first["revision_sha256"])

    def test_snapshot_blobs_are_copied_without_links_but_external_files_are_rejected(self):
        tokenizer = self.bundle / "processor/tokenizer.json"
        blob = self.bundle.parents[1] / "blobs/hash"
        blob.parent.mkdir()
        tokenizer.rename(blob)
        try:
            tokenizer.symlink_to(blob)
        except OSError:
            self.skipTest("file symlinks unavailable")
        mounted = Path(self.register()["mount_dir"]) / "files/processor/tokenizer.json"
        self.assertFalse(mounted.is_symlink())
        self.assertEqual(mounted.read_bytes(), blob.read_bytes())
        tokenizer.unlink()
        external = self.root / "external"
        external.write_bytes(b"private")
        tokenizer.symlink_to(external)
        self.assertEqual(self.client.post(MODELS, json=self.request).status_code, 400)

    def test_bad_bundle_never_creates_a_model_or_keeps_staging(self):
        for name, replacement in (
            ("model_index.json", b'{"_class_name":"QwenImagePipeline"}'),
            ("transformer/config.json", b"{}"), ("vae/config.json", b"{}"),
            ("processor/tokenizer.json", None), ("processor/tokenizer_config.json", None),
            ("text_encoder/model-00002-of-00002.safetensors", None),
            ("text_encoder/model-00001-of-00002.safetensors", b"version https://git-lfs.github.com/spec/v1"),
        ):
            with self.subTest(name=name):
                path = self.bundle / name
                before = path.read_bytes()
                if replacement is None:
                    path.unlink()
                else:
                    path.write_bytes(replacement)
                self.assertEqual(self.client.post(MODELS, json=self.request).status_code, 400)
                path.write_bytes(before)
                self.assertFalse(list((self.settings.train_model_root / ".staging").iterdir()))
                self.assertEqual(len(self.repo.local_models.list()), 1)

    def test_unhashed_same_size_models_have_distinct_revisions(self):
        a = self.register(compute_file_hashes=False)
        path = self.bundle / "vae/diffusion_pytorch_model.safetensors"
        changed = path.read_bytes()[:-2] + b"\1\2"
        path.unlink()
        path.write_bytes(changed)
        b = self.register(compute_file_hashes=False)
        self.assertEqual(a["total_bytes"], b["total_bytes"])
        self.assertNotEqual(a["revision_sha256"], b["revision_sha256"])

    def checked_spec(self):
        spec = self.spec_type.model_validate(self.agent.submit_precache_job.call_args.args[0])
        model = self.registry.get_model(spec.model_profile_id)
        backend = self.registry.get_backend(spec.backend_id)
        backend.validate_precache(spec, model)
        cache = self.repo.feature_caches.get(spec.feature_cache_id)
        self.assertEqual(backend.compute_cache_key(spec, model), cache["cache_key"])
        return spec

    def test_training_cache_matches_agent_and_p2_image_is_not_trainable(self):
        body = {"dataset_id": "d", "model_id": self.register()["id"], "resolution_profile": PRESET}
        result = self.client.post(TRAIN, json=body)
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.checked_spec()
        self.assertEqual(spec.feature_version, "qwen_image_21_sft_v1")
        self.assertEqual(spec.target_nodes, ["spark-0", "spark-1"])
        self.repo.feature_caches.update_status(spec.feature_cache_id, status="ready")
        self.assertTrue(self.client.post(TRAIN, json=body).json()["reused"])
        self.agent.submit_precache_job.assert_called_once()
        result = self.client.post("/api/training/jobs", json={
            "train_cache_id": spec.feature_cache_id, "display_name": "not yet", "validation": {"enabled": False},
        })
        self.assertEqual(result.status_code, 409, result.text)
        self.agent.submit_train_job.assert_not_called()
        self.agent.check_precache_image.side_effect = ServiceError(409, "older image")
        self.assertEqual(self.client.post(TRAIN, json=body).status_code, 409)

    def test_1080p_dynamic_uses_h3_geometry_and_its_own_cache(self):
        profiles = self.registry.to_discovery_payload()["models"]
        presets = {p["id"]: p["resolution_presets"] for p in profiles}
        self.assertEqual(presets[PROFILE_ID][0]["name"], "1024_ar")
        geometry = HD_PRESET
        for profile in (PROFILE_ID, "minimax_h3_image"):
            preset, = [p for p in presets[profile] if p["name"] == "1080p_ar"]
            self.assertEqual({k: v for k, v in preset.items() if k != "label"}, geometry)

        source = {"dataset_id": "d", "model_id": self.register()["id"]}
        for resolution in (PRESET, geometry):
            body = {**source, "resolution_profile": resolution}
            result = self.client.post(TRAIN, json=body)
            self.assertEqual(result.status_code, 202, result.text)
            spec = self.checked_spec()
            self.assertTrue(spec.feature_cache_id.startswith(f"fc_{resolution['name']}_"))
            self.assertEqual(spec.resolution_profile.model_dump(exclude_none=True), resolution)
            self.repo.feature_caches.update_status(spec.feature_cache_id, status="ready")
            self.assertTrue(self.client.post(TRAIN, json=body).json()["reused"])
        self.assertEqual(self.agent.submit_precache_job.call_count, 2)

    def test_prompt_cache_reuses_only_matching_encoder_and_rejects_unrelated_asset(self):
        model_id = self.register()["id"]
        body = {"model_id": model_id, "val_prompt_set_id": self.sid}
        result = self.client.post(VAL, json=body)
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.checked_spec()
        self.assertEqual(spec.encoder_config["encoding_version"], "qwen_image_21_prompt_v1")
        self.assertEqual(spec.target_nodes, ["spark-0"])
        self.complete_cache()
        self.assertTrue(self.client.post(VAL, json={**body, "reuse_only": True}).json()["reused"])
        self.agent.submit_precache_job.assert_called_once()
        self.cache(self.sid)
        h3 = self.checked_spec()
        self.assertNotEqual(h3.prompts[0].encoding_key, spec.prompts[0].encoding_key)
        with self.db:
            self.db.execute("UPDATE lora_assets SET model_profile_id=?, base_model_id=?", (PROFILE_ID, model_id))
        self.assertEqual(self.client.post(API, json=self.body).status_code, 409)
        self.agent.submit_eval_job.assert_not_called()

    def test_incompatible_images_and_bad_dimensions_do_not_create_cache_rows(self):
        model_id = self.register()["id"]
        body = {"dataset_id": "d", "model_id": model_id, "resolution_profile": PRESET}
        for payload in (
            {**body, "text_encoder_precision": "fp8"},
            {**body, "resolution_profile": {**PRESET, "mode": "fixed", "width": 1023, "height": 512}},
            {**body, "resolution_profile": {**PRESET, "max_pixels": 0}},
        ):
            self.assertEqual(self.client.post(TRAIN, json=payload).status_code, 422)
        self.agent.check_precache_image.side_effect = ServiceError(409, "unsupported image")
        self.assertEqual(self.client.post(TRAIN, json=body).status_code, 409)
        self.assertEqual(self.client.post(VAL, json={"model_id": model_id, "val_prompt_set_id": self.sid}).status_code, 409)
        self.assertFalse(any(c["model_id"] == model_id for c in self.repo.feature_caches.list()))
        self.agent.submit_precache_job.assert_not_called()


class QwenTrainingTests(QwenFixture):
    def setUp(self):
        super().setUp()
        self.model = self.register()
        model_id = self.model["id"]
        result = self.client.post(TRAIN, json={"model_id": model_id, "dataset_id": "d", "resolution_profile": PRESET})
        self.assertEqual(result.status_code, 202, result.text)
        self.cache_id = result.json()["feature_cache"]["id"]
        self.repo.feature_caches.update_status(self.cache_id, status="ready", item_count=1)
        self.prompt_req = {"model_id": model_id, "val_prompt_set_id": self.sid}
        self.client.post(VAL, json=self.prompt_req)
        self.val_id = self.complete_cache()["feature_cache_id"]
        self.image = self.repo.trainer_images.create({
            "image_ref": "test:p3", "image_digest": P3, "backend_id": "diffsynth_studio",
        })
        self.agent.get_batch_sizes.return_value = {
            "image_digest": P3, "micro_batch_sizes": [1], "reason": None, "encoder_image_digest": P2_ENCODER,
        }
        self.query = {"train_cache_id": self.cache_id, "trainer_image_id": self.image["id"], "target_nodes": ["spark-0"]}
        self.job = {**self.query, "display_name": "Qwen SFT", "val_cache_id": self.val_id}

    def submit(self, **overrides):
        result = self.client.post(JOBS, json={**self.job, **overrides})
        self.assertEqual(result.status_code, 202, result.text)
        raw = self.agent.submit_train_job.call_args.args[0]
        spec = self.train_spec_type.model_validate(raw)
        self.registry.get_backend(spec.backend_id).validate_train(spec, self.registry.get_model(PROFILE_ID),
                                                                  self.training_image)
        return result.json()

    def use_1080p_cache(self, count):
        # Populate the P2 cache with the original default image before switching trainers.
        with self.db:
            self.db.execute("UPDATE exported_datasets SET sample_count=? WHERE id='d'", (count,))
        body = {"model_id": self.model["id"], "dataset_id": "d", "resolution_profile": HD_PRESET}
        result = self.client.post(TRAIN, json=body)
        self.assertEqual(result.status_code, 202, result.text)
        cache = result.json()["feature_cache"]
        self.repo.feature_caches.update_status(cache["id"], status="ready", item_count=count)
        self.query.update(train_cache_id=cache["id"], target_nodes=["spark-0", "spark-1"])
        self.job.update(self.query)
        self.agent.submit_precache_job.reset_mock()
        self.training_image = self.training_image.model_copy(update={"qwen_image_21_micro_batch_sizes": "1,2,4,8"})
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = self.registry.get_backend(
            "diffsynth_studio",
        ).micro_batch_sizes(self.registry.get_model(PROFILE_ID), self.training_image)
        return cache

    def test_1080p_cache_supports_all_verified_batches_without_reencoding(self):
        cache = self.use_1080p_cache(7163)
        for nodes in (["spark-0"], ["spark-0", "spark-1"]):
            sizes = self.client.get(SIZES, params={**self.query, "target_nodes": nodes}).json()
            self.assertEqual(sizes["micro_batch_sizes"], [1, 2, 4, 8])
            self.assertEqual(sizes["encoder_image_digest"], P2_ENCODER)
            for batch in sizes["micro_batch_sizes"]:
                with self.subTest(nodes=nodes, batch=batch):
                    self.agent.get_batch_sizes.reset_mock()
                    training = {"micro_batch_size": batch, "gradient_accumulation_steps": 4}
                    job = self.submit(target_nodes=nodes, training=training)
                    self.agent.get_batch_sizes.assert_called_once()
                    self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["target_nodes"], nodes)
                    spec = job["spec"]
                    self.assertEqual(spec["training"]["micro_batch_size"], batch)
                    self.assertEqual(spec["training"]["gradient_accumulation_steps"], 4)
                    self.assertEqual(spec["train_cache_key"], cache["cache_key"])
                    self.assertEqual(spec["train_cache_id"], cache["id"])
                    self.assertEqual(spec["train_cache_item_count"], 7163)
                    self.assertEqual(spec["feature_version"], "qwen_image_21_sft_v1")
                    self.assertEqual(spec["resolution_profile"]["max_pixels"], 1920 * 1080)
                    self.assertEqual(spec["validation"]["val_cache_id"], self.val_id)
                    self.assertEqual(self.repo.train_jobs.get(job["id"])["spec"]["training"], spec["training"])
        self.agent.submit_precache_job.assert_not_called()

    def test_qwen_probe_intersects_node_capacity_and_requires_a_complete_forward(self):
        self.use_1080p_cache(15)
        self.assertEqual(self.client.get(SIZES, params=self.query).json()["micro_batch_sizes"], [1, 2, 4])
        single = {**self.query, "target_nodes": ["spark-0"]}
        self.assertEqual(self.client.get(SIZES, params=single).json()["micro_batch_sizes"], [1, 2, 4, 8])
        body = {**self.job, "training": {"micro_batch_size": 8, "gradient_accumulation_steps": 8}}
        self.assertEqual(self.client.post(JOBS, json=body).status_code, 409)
        self.agent.submit_train_job.assert_not_called()
        self.submit(**{**body, **single})
        self.submit(training={"micro_batch_size": 4, "gradient_accumulation_steps": 8})
        self.agent.submit_precache_job.assert_not_called()

    def test_qwen_legacy_and_malformed_probes_cannot_enable_new_sizes(self):
        self.use_1080p_cache(16)
        reply = self.agent.get_batch_sizes.return_value
        before = len(self.repo.train_jobs.list())
        for sizes in ([1], [1, 2], [1, 4], [1, 2, 4, 8, 16], [True, 2, 4, 8], []):
            with self.subTest(sizes=sizes), patch.dict(reply, micro_batch_sizes=sizes):
                result = self.client.get(SIZES, params=self.query).json()
                self.assertEqual(result["micro_batch_sizes"], [1])
                for batch in (2, 4, 8):
                    body = {**self.job, "training": {"micro_batch_size": batch}}
                    self.assertEqual(self.client.post(JOBS, json=body).status_code, 409)
        for bad in (0, 3, 5, 6, 7, 9, 16, True, "4", 8.0):
            with self.subTest(batch=bad):
                self.assertEqual(self.client.post(JOBS, json={**self.job, "training": {"micro_batch_size": bad}}).status_code, 422)
        self.assertEqual(len(self.repo.train_jobs.list()), before)
        self.agent.submit_train_job.assert_not_called()

    def test_qwen_multi_image_resume_rechecks_original_image_and_snapshot_plan(self):
        self.use_1080p_cache(32)
        training = {"micro_batch_size": 8, "gradient_accumulation_steps": 2}
        job = self.submit(training=training)
        directory = self.root / "jobs" / job["id"] / "resume_states"
        state = directory / "step_000001"
        config(directory / "latest.json", {"state_dir": state.name, "step": 1, "complete_ranks": [0, 1]})
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=1, latest_resume_state_dir=str(state))
        self.repo.trainer_images.update_status(self.image["id"], "deprecated")
        endpoint = f"{JOBS}/{job['id']}/resume"
        plan = {**training, "samples": 32, "world_size": 2, "actual_accumulation_steps": 2,
                "effective_batch_size": 32, "steps_per_epoch": 1}
        config(directory.parent / "effective_config_rank0.json", {
            "job_id": job["id"], "run_token": job["id"] + ":r0", "task_type": "train_dit",
            "world_size": 2, "node_rank": 0, "batch_plan": plan,
        })
        self.assertEqual(self.client.get(f"{JOBS}/{job['id']}").json()["batch_plan"], plan)
        for change in ({"micro_batch_size": 4}, {"samples": 16}, {"gradient_accumulation_steps": 1}, {"world_size": 1}):
            config(state / "trainer_meta.json", {"batch_plan": {**plan, **change}})
            self.assertEqual(self.client.post(endpoint, json={}).status_code, 409)
        config(state / "trainer_meta.json", {"batch_plan": plan})
        with patch.dict(self.agent.get_batch_sizes.return_value, micro_batch_sizes=[1]):
            self.assertEqual(self.client.post(endpoint, json={}).status_code, 409)
        self.agent.resume_job.assert_not_called()
        result = self.client.post(endpoint, json={})
        self.assertEqual(result.status_code, 202, result.text)
        self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["expected_digest"], P3)
        self.assertEqual(result.json()["spec"]["training"]["micro_batch_size"], 8)
        self.assertEqual(self.agent.resume_job.call_args.args[1]["expected_resume_step"], 1)

    def test_h3_requires_its_own_probe_even_when_qwen_supports_the_same_sizes(self):
        self.repo.feature_caches.update_status("fc_old", status="ready", item_count=32)
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2, 4, 8]
        query = {**self.query, "train_cache_id": "fc_old"}
        self.assertEqual(self.client.get(SIZES, params=query).json()["micro_batch_sizes"], [1])
        self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["model_profile_id"], "minimax_h3_image")
        for batch in (4, 8):
            result = self.client.post(JOBS, json={
                **query, "display_name": "H3", "training": {"micro_batch_size": batch}, "validation": {"enabled": False},
            })
            self.assertEqual(result.status_code, 409, result.text)
        self.agent.submit_train_job.assert_not_called()
        self.agent.get_batch_sizes.return_value = {"image_digest": P3, "micro_batch_sizes": [1, 2, 4, 8]}
        self.assertEqual(self.client.get(SIZES, params=query).json()["micro_batch_sizes"], [1, 2, 4, 8])

    def test_p3_reuses_p2_features_and_validated_encoder(self):
        response = self.client.get("/api/training/batch-sizes", params=self.query)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["encoder_image_digest"], P2_ENCODER)
        self.assertEqual(response.json()["cache_schema_version"], self.image["cache_schema_version"])
        self.agent.check_precache_image.side_effect = None
        self.agent.check_precache_image.return_value = {
            "image_digest": P3, "encoder_image_digest": P2_ENCODER,
            "task": "precache_val", "model_profile_id": PROFILE_ID,
        }
        result = self.client.post(VAL, json={**self.prompt_req, "trainer_image_id": self.image["id"], "reuse_only": True})
        self.assertEqual(result.status_code, 202, result.text)
        self.assertTrue(result.json()["reused"])
        spec = self.submit()["spec"]
        self.assertEqual(spec["runtime"]["trainer_image"]["expected_digest"], P3)
        self.assertEqual(spec["feature_version"], "qwen_image_21_sft_v1")
        self.assertEqual(spec["train_cache_item_count"], 1)
        self.assertEqual(spec["validation"]["steps"], 40)
        self.assertEqual(spec["validation"]["val_cache_id"], self.val_id)
        self.assertFalse(spec["validation"]["parallel_generation"])
        self.assertEqual(spec["training"]["timestep_weighting"], "model_default")
        self.assertEqual(spec["training"]["learning_rate"], 1e-4)
        self.assertEqual(spec["lora"]["rank"], 32)
        self.assertEqual(spec["lora"]["extra_exclude"], [])
        for digest in (P3, "sha256:" + "d" * 64):
            self.agent.get_batch_sizes.return_value["encoder_image_digest"] = digest
            self.assertEqual(self.client.post(JOBS, json=self.job).status_code, 409)
        self.agent.submit_train_job.assert_called_once()

    def test_reject_incompatible_jobs_before_insertion(self):
        jobs = len(self.repo.train_jobs.list())
        for override in (
            {"model_precision": "fp8"}, {"training_adapter": "h3.safetensors"}, {"lora": {"target_modules": []}},
            {"lora": {"target_modules": ["attn.qkv_proj"]}}, {"lora": {"extra_exclude": ["adaln_proj"]}},
            {"training": {"micro_batch_size": 3}}, {"training": {"timestep_weighting": "pdd_balanced"}},
            {"validation": {"cfg_scale": 10.1}}, {"validation": {"cfg_scale": 1, "negative_prompt": "bad"}},
            {"validation": {"width": 1000}}, {"parent_job_id": "h3"},
        ):
            with self.subTest(override=override):
                result = self.client.post(JOBS, json={**self.job, **override})
                self.assertEqual(result.status_code, 422, result.text)
        result = self.client.post(JOBS, json={**self.job, "target_nodes": ["spark-0", "spark-1"]})
        self.assertEqual(result.status_code, 409, result.text)
        for bad_reply in ({"reason": "old image"}, {"image_digest": P2_ENCODER}, {"encoder_image_digest": None}):
            with self.subTest(bad_reply=bad_reply), patch.dict(self.agent.get_batch_sizes.return_value, bad_reply):
                self.assertEqual(self.client.post(JOBS, json=self.job).status_code, 409)
        with self.db:
            self.db.execute("UPDATE feature_caches SET cache_key='wrong' WHERE id=?", (self.cache_id,))
        self.assertEqual(self.client.post(JOBS, json=self.job).status_code, 409)
        self.assertEqual(len(self.repo.train_jobs.list()), jobs)
        self.agent.submit_train_job.assert_not_called()

    def checkpoint(self, job, step=2, *, missing=False, metadata=None):
        path = self.root / "jobs" / job["id"] / "checkpoints" / f"step_{step:06d}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"__metadata__": {
            "lora_rank": "4", "lora_alpha": str(job["spec"]["lora"]["alpha"]), "format_version": job["spec"]["checkpoint_format"],
            "model_revision_sha256": self.model["revision_sha256"], "model_profile_id": PROFILE_ID,
            **(metadata or {}),
        }}
        size = 0
        for layer in range(31 if missing else 32):
            for target in job["spec"]["lora"]["target_modules"]:
                inputs = 12288 if target == "img_mlp.out" else 4096
                outputs = 12288 if target in {"img_mlp.proj", "img_mlp.gate_layer"} else 4096
                for side, shape in (("A", [4, inputs]), ("B", [outputs, 4])):
                    end = size + 2 * shape[0] * shape[1]
                    header[f"transformer_blocks.{layer}.{target}.lora_{side}.default.weight"] = {
                        "shape": shape, "dtype": "BF16", "data_offsets": [size, end],
                    }
                    size = end
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        data = len(raw).to_bytes(8, "little") + raw + bytes(range(256)) * (size // 256)
        path.write_bytes(data)
        return self.repo.lora_checkpoints.upsert(job["id"], {
            "step": step, "file_path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "file_size_bytes": len(data),
        })

    def test_child_and_weights_only_require_verified_native_checkpoint(self):
        self.job["lora"] = {"rank": 4, "alpha": 8, "target_modules": ["attn.to_q"]}
        parent = self.submit()
        source = self.checkpoint(parent)
        partial = self.checkpoint(parent, step=3, missing=True)
        body = {**self.job, "init_checkpoint_id": source["id"]}
        for override in (
            {"init_checkpoint_id": partial["id"]}, {"parent_job_id": "wrong"},
            {"lora": {**self.job["lora"], "alpha": 4}}, {"lora": {**self.job["lora"], "rank": 8}},
        ):
            self.assertEqual(self.client.post(JOBS, json={**body, **override}).status_code, 409)
        child = self.submit(init_checkpoint_id=source["id"])
        self.assertEqual(child["parent_job_id"], parent["id"])
        self.assertEqual(child["spec"]["init_checkpoint_sha256"], source["sha256"])
        self.assertNotIn("init_checkpoint_source_path", child["spec"])
        self.assertIn(source["id"], self.repo.lora_checkpoints.in_use(parent["id"]))
        self.assertEqual(self.repo.lora_checkpoints.mark_pruned([source["id"]]), 0)
        self.repo.train_jobs.update(child["id"], status="failed")
        self.assertNotIn(source["id"], self.repo.lora_checkpoints.in_use(parent["id"]))
        resume = f"{JOBS}/{child['id']}/resume"
        self.assertEqual(self.client.post(resume, json={"resume_mode": "weights_only"}).status_code, 400)
        payload = {"resume_mode": "weights_only", "weights_fallback_checkpoint_id": source["id"]}
        with Path(source["file_path"]).open("r+b") as stream:
            stream.write(b"bad")
        self.assertEqual(self.client.post(resume, json=payload).status_code, 409)
        self.agent.resume_job.assert_not_called()
        current = self.checkpoint(child)
        result = self.client.post(resume, json={**payload, "weights_fallback_checkpoint_id": current["id"]})
        self.assertEqual(result.status_code, 202, result.text)
        sent = self.agent.resume_job.call_args.args[1]
        for key, field in (("id", "id"), ("path", "file_path"), ("sha256", "sha256")):
            self.assertEqual(sent[f"weights_fallback_checkpoint_{key}"], current[field])
        self.assertEqual(result.json()["spec"]["init_checkpoint_id"], current["id"])
        publish = self.client.post("/api/loras/assets/publish", json={"name": "qwen", "checkpoint_id": current["id"]})
        self.assertEqual(publish.status_code, 409)

    def test_exact_resume_checks_original_digest_and_waits_for_agent_before_pruning(self):
        job = self.submit()
        root = self.root / "jobs" / job["id"] / "resume_states"
        folder = root / "step_000002"
        folder.mkdir(parents=True)
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=2,
                                    latest_resume_state_dir=str(folder))
        resume = f"{JOBS}/{job['id']}/resume"
        self.assertEqual(self.client.post(resume, json={}).status_code, 409)
        config(root / "latest.json", {"state_dir": folder.name, "step": 2, "complete_ranks": [0]})
        self.assertEqual(self.client.post(resume, json={"weights_fallback_checkpoint_id": "bad"}).status_code, 400)
        self.agent.resume_job.assert_not_called()
        self.agent.resume_job.side_effect = ServiceError(409, "snapshot incomplete")
        with patch.object(self.repo.train_metrics, "prune_job_tail_after_step") as prune:
            self.assertEqual(self.client.post(resume, json={}).status_code, 409)
            prune.assert_not_called()
            self.assertEqual(self.repo.train_jobs.get(job["id"])["retry_count"], 0)
            self.agent.resume_job.side_effect = None
            result = self.client.post(resume, json={})
            self.assertEqual(result.status_code, 202, result.text)
            self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["expected_digest"], P3)
            self.assertEqual(self.agent.resume_job.call_args.args[1]["expected_resume_step"], 2)
            self.assertEqual(result.json()["spec"]["resume_mode"], "exact_state")
            self.assertEqual(result.json()["spec"]["expected_resume_step"], 2)
            self.assertEqual(result.json()["spec"]["retry_count"], 1)
            prune.assert_called_once_with(job["id"], 2)

    def generation_source(self, *, all_targets=False):
        lora = {"rank": 4, "alpha": 2}
        if not all_targets:
            lora["target_modules"] = ["attn.to_q"]
        job = self.submit(lora=lora)
        self.repo.train_jobs.update(job["id"], status="succeeded")
        return job, self.checkpoint(job)

    def publish(self, source, **extra):
        result = self.client.post(PUBLISH, json={"checkpoint_id": source["id"], "name": "qwen", **extra})
        self.assertEqual(result.status_code, 201, result.text)
        return result.json()

    def test_publish_224_native_pairs_preserves_scaling_and_provenance(self):
        job, source = self.generation_source(all_targets=True)
        self.agent.get_plugins.side_effect = AssertionError("frozen format should suffice")
        published = self.publish(source, link_to_comfyui=True)
        path = Path(published["file_path"])
        self.assertTrue(path.samefile(published["comfyui_link_path"]))
        self.assertEqual(published["verification"]["layer_pairs"], 224)
        meta = published["verification"]["metadata"]
        self.assertEqual(meta["source_sha256"], source["sha256"])
        self.assertEqual(meta["source_job_id"], job["id"])
        self.assertEqual(meta["source_step"], "2")
        self.assertEqual(meta["model_revision_sha256"], self.model["revision_sha256"])

        def read(filename):
            content = Path(filename).read_bytes()
            end = 8 + int.from_bytes(content[:8], "little")
            header = json.loads(content[8:end])
            header.pop("__metadata__")
            data = memoryview(content)[end:]
            return {k: data[slice(*v["data_offsets"])] for k, v in header.items()}

        original = read(source["file_path"])
        converted = read(path)
        self.assertEqual(len(converted), 3 * 224)
        for key, value in original.items():
            prefix, side = key.split(".lora_")
            base = f"transformer.{prefix}"
            field = "down" if side.startswith("A") else "up"
            self.assertEqual(converted[f"{base}.lora_{field}.weight"], value)
            alpha = struct.unpack("<f", converted[f"{base}.alpha"])[0]
            self.assertEqual(0.5 * alpha / 4, 0.25)
        self.assertTrue(self.repo.lora_checkpoints.get(source["id"])["published_once"])
        request = {"checkpoint_id": source["id"], "name": "duplicate"}
        self.assertEqual(self.client.post(PUBLISH, json=request).status_code, 409)

    def test_invalid_metadata_and_link_conflicts_roll_back_publication(self):
        job, source = self.generation_source()
        malformed = self.checkpoint(job, step=3, metadata={"source_job_id": "wrong"})
        missing = self.checkpoint(job, step=4, missing=True)
        directory = self.settings.comfyui_loras_dir
        directory.mkdir(exist_ok=True)
        link = directory / "qwen_v1.safetensors"
        link.write_bytes(b"user file")
        initial = set(self.settings.lora_assets_root.iterdir())
        marker_dir = self.root / "jobs" / job["id"] / ".published-checkpoints"
        for ckpt in (malformed, missing, source):
            request = {"name": "qwen", "checkpoint_id": ckpt["id"], "link_to_comfyui": True}
            response = self.client.post(PUBLISH, json=request)
            self.assertEqual(response.status_code, 409, response.text)
            self.assertFalse(self.repo.lora_checkpoints.get(ckpt["id"])["published_once"])
            self.assertFalse((marker_dir / f"{ckpt['step']}.lock").exists())
            self.assertEqual(set(self.settings.lora_assets_root.iterdir()), initial)
            self.assertEqual(hashlib.sha256(Path(ckpt["file_path"]).read_bytes()).hexdigest(), ckpt["sha256"])
        self.assertEqual(link.read_bytes(), b"user file")
        with patch.object(self.repo.lora_assets, "create", side_effect=ServiceError(409, "DB conflict")):
            result = self.client.post(PUBLISH, json={
                "checkpoint_id": source["id"], "name": "new", "link_to_comfyui": True,
            })
            self.assertEqual(result.status_code, 409)
        self.assertEqual(list(directory.iterdir()), [link])
        self.assertEqual(set(self.settings.lora_assets_root.iterdir()), initial)
        self.publish(source)

    def test_native_published_and_batch_generation_have_pinned_qwen_conditions(self):
        _, source = self.generation_source()
        published = self.publish(source)
        options = {"trainer_image_id": self.image["id"], "node_mode": "dual"}
        probe = self.client.get(PROBE, params={**options, "task": "evaluation", "model_profile_id": PROFILE_ID})
        self.assertEqual(probe.status_code, 200, probe.text)
        self.assertEqual(probe.json()["encoder_image_digest"], P2_ENCODER)
        for weights in ({"checkpoint_id": source["id"]}, {"lora_asset_id": published["id"]}):
            for batch in (False, True):
                request = {
                    **options, **weights, "val_prompt_set_id": self.sid, "val_cache_id": self.val_id,
                    "cfg_scale": 3.25, "negative_prompt": "水印", "weights": [0.5],
                }
                if batch:
                    request.update(type="batch", group_type="DPO", images_per_prompt=2, seed_mode="random")
                result = self.client.post(API, json=request)
                self.assertEqual(result.status_code, 202, result.text)
                runtime = result.json()["items"][0]["runtime"]
                self.assertEqual(runtime["negative_prompt"], "水印")
                self.assertEqual(runtime["encoder"]["image_digest"], P2_ENCODER)
                self.assertEqual(self.agent.check_generation_image.call_args.args[0]["target_nodes"], ["spark-0", "spark-1"])
                spec = self.eval_spec_type.model_validate(self.agent.submit_eval_job.call_args.args[0])
                self.registry.get_backend(spec.backend_id).validate_eval(spec, self.registry.get_model(PROFILE_ID))
                self.assertEqual(spec.inference_steps, 40)
                self.assertEqual(spec.negative_prompt, "水印")
                self.assertEqual(len(spec.images), 4 if batch else 2)
                self.assertEqual(spec.cache_schema_version, self.image["cache_schema_version"])
                if "checkpoint_id" in weights:
                    self.assertEqual(spec.checkpoint.target_modules, ["attn.to_q"])
                else:
                    self.assertEqual(spec.lora_asset_id, published["id"])
                for item in spec.images:
                    self.assertEqual(item.params["negative_prompt"], "水印")
                    self.assertEqual(item.params["runtime"]["model_revision_sha256"], self.model["revision_sha256"])
                    self.assertEqual(item.params["runtime"]["lora_sha256"], spec.lora_sha256)
                    self.assertEqual(item.params["source"]["cache_key"], runtime["cache_key"])

    def test_invalid_evaluation_never_dispatches_or_changes_prompts(self):
        _, source = self.generation_source()
        published = self.publish(source)
        body = {**self.body, "lora_asset_id": published["id"], "trainer_image_id": self.image["id"]}
        for overrides in (
            {"negative_prompt": "invalid"}, {"cfg_scale": 10.01}, {"inference_steps": 101},
            {"negative_prompt": "x"*4001, "cfg_scale": 2}, {"width": 999},
        ):
            self.assertEqual(self.client.post(API, json={**body, **overrides}).status_code, 422)
        self.agent.check_generation_image.side_effect = ServiceError(409, "old image")
        self.assertEqual(self.client.post(API, json=body).status_code, 409)
        with Path(published["file_path"]).open("r+b") as stream:
            stream.write(b"bad")
        self.agent.check_generation_image.reset_mock()
        self.assertEqual(self.client.post(API, json=body).status_code, 409)
        self.agent.check_generation_image.assert_not_called()
        self.agent.submit_eval_job.assert_not_called()

    def test_auto_prompt_lookup_rgba_transfer_and_sparse_retry(self):
        _, source = self.generation_source()
        self.agent.check_precache_image.side_effect = None
        self.agent.check_precache_image.return_value = {
            "model_profile_id": PROFILE_ID, "task": "precache_val", "image_digest": P3,
            "encoder_image_digest": P2_ENCODER,
        }
        self.agent.submit_precache_job.reset_mock()
        response = self.client.post(API, json={
            "checkpoint_id": source["id"], "val_prompt_set_id": self.sid, "trainer_image_id": self.image["id"],
            "weights": [0], "node_mode": "dual", "width": 256, "height": 256, "cfg_scale": 2.5,
            "negative_prompt": "文字",
        })
        self.assertEqual(response.status_code, 202, response.text)
        self.agent.submit_precache_job.assert_not_called()
        raw = self.agent.submit_eval_job.call_args.args[0]
        run_id = raw["job_id"]
        self.assertEqual(raw["val_cache_id"], self.val_id)
        first, second = raw["images"]
        gid = first["generated_image_id"]
        image_file = self.root / "generation/incoming" / raw["round_id"] / gid / "image.png"
        image_file.parent.mkdir(parents=True)
        image = Image.new("RGBA", (256, 256), (42, 52, 62, 73))
        image.putpixel((0, 0), (199, 15, 83, 0))
        image.save(image_file)
        data = image_file.read_bytes()
        payload = {
            "job_id": run_id, "run_token": f"{run_id}:r0", "round_id": raw["round_id"],
            "generated_image_id": gid, "prompt_index": first["prompt_index"], "retry_count": 0,
            "width": 256, "height": 256, "status": "succeeded",
            "file_sha256": hashlib.sha256(data).hexdigest(), "file_size_bytes": len(data),
        }
        for _ in range(2):
            saved = self.client.post("/api/internal/generation/results", json=payload,
                                     headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token})
            self.assertEqual(saved.status_code, 200, saved.text)
        archived = self.root / "generated" / gid / "image.png"
        self.assertEqual(data, archived.read_bytes())
        with Image.open(archived) as restored:
            self.assertEqual(restored.mode, "RGBA")
            self.assertEqual(restored.tobytes(), image.tobytes())
        self.event(run_id, 1, "job_finished", status="partial").raise_for_status()
        self.agent.submit_eval_job.side_effect = lambda spec: {"status": "queued", "run_token": run_id + ":r1"}
        result = self.client.post(f"{API}/{run_id}/retry")
        self.assertEqual(result.status_code, 202, result.text)
        retry = self.agent.submit_eval_job.call_args.args[0]
        self.eval_spec_type.model_validate(retry)
        self.assertEqual(retry["images"], [{**second, "retry_count": 1}])
        self.assertEqual(retry["negative_prompt"], "文字")
        self.assertEqual(retry["trainer_image"], raw["trainer_image"])

    def test_image_training_inherits_guided_cache_and_checks_unguided_renderer(self):
        from server.tests.test_shared_images import png
        from server.tests.test_validation_archive import API as SETS
        from server.tests.test_validation_archive import case, package

        self.agent.get_cluster_status.return_value.update(
            supports_image_validation=True, supports_training_image_validation=True,
        )
        a, b = "images/a.png", "images/b.png"
        data = package([("1.json", case("edit", [a])), ("2.json", case("reference", [b, a])),
                        (a, png("red")), (b, png("blue"))])
        saved = self.client.post(SETS + "/import", files={"file": ("test.zip", data)}).json()
        for negative in ("签名", None):
            cache = self.client.post(VAL, json={"model_id": self.model["id"], "val_prompt_set_id": saved["id"],
                "width": 512, "height": 768, "cfg_scale": 2 if negative else 1, "negative_prompt": negative or ""})
            self.assertEqual(cache.status_code, 202, cache.text)
            self.job["val_cache_id"] = self.complete_cache()["feature_cache_id"]
            if negative:
                invalid = self.client.post(JOBS, json={**self.job, "validation": {"negative_prompt": "other"}})
                self.assertEqual(invalid.status_code, 409, invalid.text)
            self.agent.check_generation_image.reset_mock()
            job = self.submit(validation={"enabled": True, "steps": 4})
            self.agent.check_generation_image.assert_called_once()
            val = job["spec"]["validation"]
            self.assertEqual((val["width"], val["height"], val["cfg_scale"]), (512, 768, 2 if negative else 1))
            self.assertEqual(val["image_conditioning"]["negative_prompt"], negative)
            self.assertFalse(val["parallel_generation"])
            result = self.client.post("/api/internal/training/validation-requests", json={
                "job_id": job["id"], "run_token": job["id"] + ":r0", "request_id": "first" + job["id"],
                "step": 0, "total_steps": 1, "reason": "initial",
            }, headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token})
            self.assertEqual(result.status_code, 200, result.text)
            params = result.json()["images"][1]["params"]
            self.assertEqual((params["mode"], len(params["image_sha256s"])), ("reference", 2))
            self.assertEqual(params["negative_prompt"], negative)
            self.repo.train_jobs.update(job["id"], status="succeeded")

    def test_parallel_validation_freezes_model_and_negative_prompt(self):
        with self.db:
            self.db.execute("UPDATE exported_datasets SET sample_count=2 WHERE id='d'")
        self.repo.feature_caches.update_status(self.cache_id, status="ready", item_count=2)
        val = {"enabled": True, "cfg_scale": 2.25, "negative_prompt": "签名", "parallel_generation": True}
        job = self.submit(target_nodes=["spark-0", "spark-1"], validation=val)
        self.assertEqual(self.agent.check_generation_image.call_args.args[0]["target_nodes"], ["spark-0", "spark-1"])
        request = {
            "job_id": job["id"], "run_token": job["id"] + ":r0", "request_id": "initial",
            "step": 0, "total_steps": 1, "reason": "initial",
        }
        result = self.client.post("/api/internal/training/validation-requests", json=request,
                                  headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["action"], "generate")
        for image in result.json()["images"]:
            params = image["params"]
            self.assertEqual(params["negative_prompt"], "签名")
            self.assertEqual(params["cfg_scale"], 2.25)
            self.assertEqual(params["steps"], 40)
            self.assertEqual(params["runtime"]["model_revision_sha256"], self.model["revision_sha256"])
            self.assertEqual(params["source"]["cache_key"], self.repo.feature_caches.get(self.val_id)["cache_key"])
