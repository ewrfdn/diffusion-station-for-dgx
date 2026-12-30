"""HTTP to real Train Agent contracts using small local MOSS fixtures and no GPU."""

import json
from pathlib import Path

from server.app.services.moss_image_base import (
    CHECKPOINT_FORMAT,
    ENCODING_VERSION,
    FEATURE_VERSION,
    PROFILE_ID,
)
from server.tests.test_evaluations import API, sha
from server.tests.test_mask_dpo import RL, png, zip_of
from server.tests.test_qwen_image_21 import (
    JOBS,
    P3,
    PROBE,
    PUBLISH,
    SIZES,
    TRAIN,
    VAL,
    QwenFixture,
    config,
    weight,
)


def make_bundle(root):
    components = {
        "transformer": "MOSSImageTransformer", "vae": "AutoencoderKLFlux2",
        "text_encoder": "Qwen3_5Model", "tokenizer": "Qwen2Tokenizer",
    }
    config(root / "model_index.json", {
        "_class_name": "MOSSImagePipeline", **{k: ["library", v] for k, v in components.items()},
    })
    config(root / "transformer/config.json", {
        "_class_name": components["transformer"], "num_layers": 42, "num_heads": 24,
        "dim": 3072, "ffn_dim": 8192, "latent_channels": 128, "text_dim": 4096,
    })
    config(root / "text_encoder/config.json", {
        "model_type": "qwen3_5", "text_config": {"hidden_size": 4096, "num_hidden_layers": 32},
    })
    config(root / "vae/config.json", {
        "_class_name": components["vae"], "in_channels": 3, "out_channels": 3, "patch_size": [2, 2], "latent_channels": 32,
    })
    config(root / "tokenizer/tokenizer_config.json", {"tokenizer_class": components["tokenizer"]})
    config(root / "tokenizer/tokenizer.json", {"model": {"type": "BPE"}})
    (root / "tokenizer/chat_template.jinja").write_text("{{ messages }}")
    (root / "pipeline_moss_image.py").write_text("raise RuntimeError")
    for name in ("transformer", "vae", "text_encoder"):
        weight(root / name / "model.safetensors", name)


class MossTests(QwenFixture):
    def setUp(self):
        super().setUp()
        self.bundle = self.root / "moss/snapshots/version"
        make_bundle(self.bundle)
        self.request = {
            "display_name": "MOSS", "model_profile_id": PROFILE_ID, "source_paths": {"root": str(self.bundle)},
        }
        self.image = self.repo.trainer_images.create({
            "image_ref": "test:moss", "image_digest": P3, "backend_id": "diffsynth_studio", "is_default": True,
        })
        self.nodes = ["spark-0"]
        self.training_image = self.training_image.model_copy(update={
            "model_profiles": PROFILE_ID, "profile_tasks": {
                PROFILE_ID: "v1:precache_train,precache_val,train_dit,evaluation,batch", PROFILE_ID + ".flow_dpo": "3",
            },
        })
        self.profile = self.registry.get_model(PROFILE_ID)
        self.backend = self.registry.get_backend("diffsynth_studio")

        def probe(body):
            return {
                "image_digest": P3, "task": body["task"], "model_profile_id": body["model_profile_id"],
                "encoder_image_digest": P3,
            }

        self.agent.check_generation_image.side_effect = self.agent.check_precache_image.side_effect = probe
        self.agent.get_batch_sizes.return_value = {
            "micro_batch_sizes": [1], "image_digest": P3, "encoder_image_digest": P3,
        }
        self.model = self.register()

    def test_components_tokenizer_and_no_hub_code(self):
        files = Path(self.model["mount_dir"]) / "files"
        self.assertFalse((files / "pipeline_moss_image.py").exists())
        self.assertTrue((files / "tokenizer/chat_template.jinja").is_file())
        paths = {name: str(self.bundle / name) for name in ("vae", "transformer", "text_encoder", "tokenizer")}
        self.assertEqual(self.register(bind_mode="component_assembly", source_paths=paths)["revision_sha256"],
                         self.model["revision_sha256"])
        for filename in ("tokenizer/tokenizer.json", "transformer/config.json", "vae/model.safetensors"):
            path = self.bundle / filename
            original = path.read_bytes()
            path.write_bytes(b"{}")
            result = self.client.post("/api/training/models", json=self.request)
            self.assertEqual(result.status_code, 400, result.text)
            path.write_bytes(original)

    def train_cache(self, dataset="d", count=1):
        response = self.client.post(TRAIN, json={
            "dataset_id": dataset, "model_id": self.model["id"], "target_nodes": self.nodes,
            "resolution_profile": {"name": "1024_ar"},
        })
        self.assertEqual(response.status_code, 202, response.text)
        spec = self.spec_type.model_validate(self.agent.submit_precache_job.call_args.args[0])
        self.backend.validate_precache(spec, self.profile)
        self.assertEqual(spec.resolution_profile.align_multiple, 16)
        self.assertEqual(spec.resolution_profile.max_pixels, 1048576)
        self.assertEqual(spec.feature_version, FEATURE_VERSION)
        self.repo.feature_caches.update_status(spec.feature_cache_id, status="ready", item_count=count)
        return spec.feature_cache_id

    def submit(self, cache, **extra):
        response = self.client.post(JOBS, json={
            "display_name": "MOSS", "train_cache_id": cache, "target_nodes": self.nodes,
            "validation": {"enabled": False}, **extra,
        })
        self.assertEqual(response.status_code, 202, response.text)
        spec = self.train_spec_type.model_validate(self.agent.submit_train_job.call_args.args[0])
        self.backend.validate_train(spec, self.profile, self.training_image)
        self.assertEqual(spec.feature_version, FEATURE_VERSION)
        self.assertEqual(spec.model_profile_id, PROFILE_ID)
        self.assertEqual(spec.training.optimizer, extra.get("training", {}).get("optimizer", "adamw"))
        job = response.json()
        self.assertEqual(job["spec"]["checkpoint_format"], CHECKPOINT_FORMAT)
        return job

    def checkpoint(self, job, *, step=2, layers=42):
        path = self.root / "jobs" / job["id"] / "checkpoints" / f"step_{step:06d}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = job["spec"]["lora"]
        header = {"__metadata__": {
            "lora_rank": str(cfg["rank"]), "lora_alpha": str(cfg["alpha"]), "format_version": CHECKPOINT_FORMAT,
            "source_step": str(step), "source_job_id": job["id"], "tensor_dtype": "bf16",
            "target_modules": json.dumps(cfg["target_modules"]), "model_profile_id": PROFILE_ID,
            "model_revision_sha256": self.model["revision_sha256"],
        }}
        size = 0
        for layer in range(layers):
            for target in cfg["target_modules"]:
                inputs = 8192 if target == "proj.ffn_down" else 3072
                outputs = 16384 if target == "proj.ffn_up_gate" else 3072
                for side, shape in (("A", [cfg["rank"], inputs]), ("B", [outputs, cfg["rank"]])):
                    end = size + 2 * shape[0] * shape[1]
                    header[f"layers.{layer}.{target}.lora_{side}.default.weight"] = {
                        "shape": shape, "dtype": "BF16", "data_offsets": [size, end],
                    }
                    size = end
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        data = len(raw).to_bytes(8, "little") + raw + bytes(size)
        path.write_bytes(data)
        return self.repo.lora_checkpoints.upsert(job["id"], {
            "step": step, "file_path": str(path), "sha256": sha(data), "file_size_bytes": len(data),
        })

    def test_sft_generation_and_checkpoint_resume(self):
        cache = self.train_cache()
        response = self.client.post(VAL, json={"model_id": self.model["id"], "val_prompt_set_id": self.sid})
        self.assertEqual(response.status_code, 202, response.text)
        spec = self.spec_type.model_validate(self.complete_cache())
        self.backend.validate_precache(spec, self.profile, encoder_digest=P3)
        self.assertEqual(spec.encoder_config["encoding_version"], ENCODING_VERSION)
        self.assertTrue(spec.encoder_config["processor_sha256"])
        defaults = self.submit(cache, val_cache_id=spec.feature_cache_id, validation={"enabled": True})["spec"]
        self.assertNotIn("objective", self.agent.get_batch_sizes.call_args.args[0])
        self.assertEqual(defaults["lora"]["rank"], 32)
        self.assertEqual(defaults["training"]["timestep_weighting"], "model_default")
        self.assertEqual(defaults["validation"]["steps"], 50)
        self.assertEqual(defaults["validation"]["cfg_scale"], 3)
        job = self.submit(cache, lora={"rank": 4})
        self.repo.train_jobs.update(job["id"], status="failed")
        ckpt = self.checkpoint(job)
        response = self.client.get(PROBE, params={"task": "evaluation", "model_profile_id": PROFILE_ID})
        self.assertEqual(response.json()["encoder_image_digest"], P3)
        request = {"val_prompt_set_id": self.sid, "val_cache_id": spec.feature_cache_id, "weights": [1.0]}
        broken = self.checkpoint(job, step=4, layers=41)
        self.assertEqual(self.client.post(API, json={**request, "checkpoint_id": broken["id"]}).status_code, 409)
        response = self.client.post(API, json={**request, "checkpoint_id": ckpt["id"], "negative_prompt": "水印"})
        self.assertEqual(response.status_code, 202, response.text)
        evaluation = self.eval_spec_type.model_validate(self.agent.submit_eval_job.call_args.args[0])
        self.backend.validate_eval(evaluation, self.profile)
        self.assertEqual(evaluation.negative_prompt, "水印")
        self.assertEqual(evaluation.checkpoint.target_modules, job["spec"]["lora"]["target_modules"])
        publication = self.client.post(PUBLISH, json={"name": "moss", "checkpoint_id": ckpt["id"]})
        self.assertEqual(publication.status_code, 409)
        self.assertIn("MOSS", publication.text)
        child = self.submit(cache, lora={"rank": 4}, init_checkpoint_id=ckpt["id"])
        self.assertEqual(child["parent_job_id"], job["id"])
        self.repo.train_jobs.update(child["id"], status="failed")
        response = self.client.post(f"{JOBS}/{child['id']}/resume", json={
            "resume_mode": "weights_only", "weights_fallback_checkpoint_id": ckpt["id"],
        })
        self.assertEqual(response.status_code, 202, response.text)

    def test_reject_incompatible_cache_and_training_options(self):
        cache = self.train_cache()
        request = {"display_name": "bad", "train_cache_id": cache, "target_nodes": self.nodes, "validation": {"enabled": False}}
        for override in (
            {"model_precision": "fp8"}, {"training_adapter": "h3"}, {"training": {"micro_batch_size": 2}},
            {"training": {"timestep_weighting": "pdd_balanced"}}, {"lora": {"target_modules": ["attn.to_q"]}},
        ):
            result = self.client.post(JOBS, json={**request, **override})
            self.assertEqual(result.status_code, 422, result.text)
        self.agent.get_batch_sizes.return_value["encoder_image_digest"] = "sha256:" + "0" * 64
        self.assertEqual(self.client.post(JOBS, json=request).status_code, 409)
        self.agent.submit_train_job.assert_not_called()

    def test_offline_preference_with_and_without_mask_and_exact_resume(self):
        parent = self.submit(self.train_cache(), lora={"rank": 4, "target_modules": ["proj.q"]})
        self.repo.train_jobs.update(parent["id"], status="succeeded")
        reference = self.checkpoint(parent)
        sources = self.client.get("/api/training/preference/checkpoints", params={"model_id": self.model["id"]})
        self.assertEqual([item["id"] for item in sources.json()["items"]], [reference["id"]])
        for masked in (False, True):
            pair = {"prompt": "蓝天", "chosen": "a.png", "rejected": "b.png"}
            files = {"a.png": png(1), "b.png": png(2)}
            if masked:
                pair["mask"] = "mask.png"
                files["mask.png"] = png(128, "L")
            raw = zip_of({**files, "pairs.jsonl": json.dumps(pair)})
            result = self.client.post(RL + "/import", data={"display_name": "偏好"},
                                      files={"file": ("pairs.zip", raw, "application/zip")})
            self.assertEqual(result.status_code, 201, result.text)
            source = result.json()
            result = self.client.post(f"{RL}/{source['id']}/export", json={
                "display_name": "MOSS", "model_id": self.model["id"], "revision": source["revision"],
            })
            self.assertEqual(result.status_code, 201, result.text)
            dataset = result.json()["dataset"]
            cache = self.train_cache(dataset["id"], 2)
            query = {"train_cache_id": cache, "target_nodes": self.nodes}
            probe = self.client.get(SIZES, params=query)
            self.assertEqual(probe.json()["encoder_image_digest"], P3)
            self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["objective"], "flow_dpo")
            self.assertEqual(self.client.post(JOBS, json={**query, "display_name": "bad"}).status_code, 409)
            job = self.submit(
                cache, init_checkpoint_id=reference["id"], preference_version_id=dataset["preference_versions"][0]["id"],
                training={"objective": "flow_dpo", "dpo_anchor_ratio": 0.3, "dpo_timestep_sampling": "stratified"},
            )
            self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["objective"], "flow_dpo")
            spec = job["spec"]
            self.assertEqual(spec["train_cache_item_count"], 2)
            self.assertEqual(spec["preference"]["pair_count"], 1)
            self.assertEqual(spec["training"].get("dpo_mask_ratio"), 0.8 if masked else None)
            self.assertEqual(spec["training"]["timestep_weighting"], "uniform")
            folder = self.root / "jobs" / job["id"] / "resume_states" / "step_000002"
            config(folder.parent / "latest.json", {"state_dir": folder.name, "step": 2, "complete_ranks": [0]})
            config(folder / "trainer_meta.json", {"batch_plan": {
                "world_size": 1, "samples": 1, "micro_batch_size": 1, "gradient_accumulation_steps": 1,
            }})
            self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=2, latest_resume_state_dir=str(folder))
            resumed = self.client.post(f"{JOBS}/{job['id']}/resume", json={})
            self.assertEqual(resumed.status_code, 202, resumed.text)
            self.assertEqual(self.agent.resume_job.call_args.args[1]["expected_resume_step"], 2)
