"""Exercise the real DPO export and job/Agent contracts without starting a GPU or external service."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from server.app.services.train_agent_client import TrainAgentClient
from server.app.utils.errors import ServiceError
from server.tests.test_evaluations import CACHE, sha
from server.tests.test_preferences import PreferenceFixture

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train-agent" / "src"))
from train_agent.master.preference import _version_pairs
from train_agent.models import ResumeJobRequest, TrainJobSpec

JOBS = "/api/training/jobs"
RL = "/api/training/preference/datasets"


class PreferenceTrainingFixture(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value.update(supports_checkpoint_evaluation=True)
        self.agent.submit_train_job.side_effect = TrainJobSpec.model_validate
        self.adapter = self.root / "pdd.safetensors"
        self.adapter.write_bytes(b"adapter")
        self.lora = {"rank": 32, "alpha": 16, "extra_exclude": ["adaln_proj"], "target_modules": ["attn.qkv_proj"]}
        spec = {"lora": self.lora, "model_weights": {"training_adapter": str(self.adapter)},
                "training": {"training_adapter_strength": 0.85}}
        with self.db:
            self.db.execute("UPDATE train_jobs SET spec_json=? WHERE id='train_old'", (json.dumps(spec),))
        self.reference = self.checkpoint("train_old", 45)

    def checkpoint(self, job_id, step):
        path = self.root / "jobs" / job_id / "checkpoints" / f"step_{step:06d}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = f"{job_id}/{step}".encode()
        path.write_bytes(data)
        return self.repo.lora_checkpoints.upsert(job_id, {
            "step": step, "file_path": str(path), "file_size_bytes": len(data), "sha256": sha(data),
        })

    def prepare(self, *, asset=False, weight=1.0, merge_with=None):
        if asset:
            self.body["lora_asset_id"] = "lora_published"
            published = self.settings.lora_assets_root / "lora_published" / "test.safetensors"
            published.parent.mkdir(parents=True)
            published.write_bytes(self.weight.read_bytes())
            self.repo.lora_assets.create({
                **self.repo.lora_assets.get("lora_test"), "id": "lora_published",
                "file_path": str(published), "source_checkpoint_id": self.reference["id"],
            })
        else:
            self.body.pop("lora_asset_id")
            self.body["checkpoint_id"] = self.reference["id"]
        self.batch(weights=[weight])
        for i in range(4):
            self.publish(i)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.ids = [entry["id"] for entry in self.candidates()["items"]]
        self.review({"decision": "pair", "chosen_id": self.ids[1], "rejected_id": self.ids[0]})
        self.review({"decision": "pair", "chosen_id": self.ids[2], "rejected_id": self.ids[3]}, prompt_item_id=self.q)
        if merge_with:
            first = self.group["id"]
            self.batch(checkpoint_id=merge_with, weights=[0.6])
            for i in range(4):
                self.publish(i, color=(42, 15, i))
            self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
            a, b = self.candidates(self.p)["items"]
            self.review({"decision": "pair", "chosen_id": b["id"], "rejected_id": a["id"]})
            self.exported = self.freeze([first, self.group["id"]])
        else:
            self.exported = self.freeze()
        self.prepare_cache()

    def prepare_cache(self):
        self.ds = self.exported["dataset"]
        response = self.client.post(CACHE + "/train", json={
            "dataset_id": self.ds["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"},
        })
        response.raise_for_status()
        cache = self.train_cache = response.json()["feature_cache"]
        self.event(response.json()["precache_job"]["id"], 1, "job_finished", status="succeeded", cache_result={
            "feature_cache_id": cache["id"], "item_count": self.ds["sample_count"], "total_bytes": 2000,
            "synced_nodes": ["spark-0", "spark-1"],
        }).raise_for_status()
        self.request = {
            "display_name": "DPO", "train_cache_id": cache["id"], "validation": {"enabled": False},
            "preference_version_id": self.exported["version_id"], "training": {"objective": "flow_dpo"},
        }

    def freeze(self, groups=None):
        group = {"group_ids": groups} if groups else {"group_id": self.group["id"]}
        preview = self.client.post(RL + "/preview", json=group).json()
        response = self.client.post(RL + "/export", json={
            **group, "selection_sha256": preview["selection_sha256"], "display_name": "两对",
        })
        response.raise_for_status()
        return response.json()

    def post_job(self, status=202, **overrides):
        response = self.client.post(JOBS, json={**self.request, **overrides})
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def other_lora(self):
        source = self.repo.train_jobs.get("train_old")
        self.repo.train_jobs.create({
            **source, "id": "train_other", "display_name": "Independent LoRA",
            "spec": {"lora": {**self.lora, "rank": 16}, "model_revision_sha256": "rev"},
            "output_dir": str(self.root / "jobs/train_other"),
        })
        return self.checkpoint("train_other", 25)


class PreferenceTrainingTest(PreferenceTrainingFixture):
    def test_merged_pool_requires_explicit_reference_and_reuses_cache_across_loras(self):
        other = self.other_lora()
        self.prepare(merge_with=other["id"])
        self.assertEqual(self.ds["sample_count"], 6)
        self.assertIsNone(self.ds["preference_versions"][0]["source_checkpoint_id"])
        self.post_job(status=409)
        self.post_job(status=409, init_checkpoint_id=other["id"], parent_job_id="train_old")
        self.post_job(status=409, init_checkpoint_id=other["id"], training_adapter=str(self.adapter))
        self.agent.submit_train_job.assert_not_called()
        original = self.post_job(init_checkpoint_id=self.reference["id"])
        second = self.post_job(init_checkpoint_id=other["id"])
        self.assertEqual(original["train_cache_id"], second["train_cache_id"])
        self.assertEqual(second["parent_job_id"], "train_other")
        spec = self.agent.submit_train_job.call_args.args[0]
        self.assertEqual(spec["lora"]["rank"], 16)
        self.assertIsNone(spec["model_weights"]["training_adapter"])
        self.assertEqual(spec["preference"]["reference_checkpoint_id"], other["id"])
        self.assertEqual(spec["init_checkpoint_sha256"], other["sha256"])
        self.assertEqual(spec["preference"]["pair_count"], 3)
        payload, origins = _version_pairs(Path(self.ds["mount_dir"]), TrainJobSpec.model_validate(spec))
        pairs = [json.loads(line) for line in payload.splitlines()]
        self.assertEqual({p["source_group_id"] for p in pairs}, set(self.ds["preference_versions"][0]["group_ids"]))
        self.assertEqual({p["group_id"] for p in pairs}, {spec["preference"]["group_id"]})
        self.assertEqual(len(origins), 6)
        self.assertEqual(self.repo.lora_checkpoints.mark_pruned([other["id"]]), 0)
        self.repo.train_jobs.update(second["id"], status="failed", latest_resume_step=2,
                                    latest_resume_state_dir="step_000002")
        self.client.post(f"{JOBS}/{second['id']}/resume", json={"resume_mode": "exact_state"}).raise_for_status()
        self.assertEqual(self.repo.train_jobs.get(second["id"])["spec"]["preference"], spec["preference"])

    def test_reference_can_differ_from_source_and_new_round_can_use_native_policy(self):
        other = self.other_lora()
        self.prepare()
        endpoint = "/api/training/preference/checkpoints"
        response = self.client.get(endpoint, params={"model_id": "m"})
        self.assertNotIn("file_path", response.text)
        self.assertEqual({c["id"] for c in response.json()["items"]}, {other["id"], self.reference["id"]})
        self.assertFalse(self.client.get(endpoint, params={"model_id": "other"}).json()["items"])
        first = self.post_job(init_checkpoint_id=other["id"])
        self.assertEqual(first["spec"]["preference"]["reference_checkpoint_id"], other["id"])
        self.repo.train_jobs.update(first["id"], status="succeeded")
        policy = self.checkpoint(first["id"], 2)
        second = self.post_job(init_checkpoint_id=policy["id"])
        self.assertEqual(second["parent_job_id"], first["id"])
        self.assertEqual(second["spec"]["preference"]["reference_sha256"], policy["sha256"])
        self.assertEqual(self.repo.train_jobs.get(first["id"])["spec"]["preference"]["reference_sha256"],
                         other["sha256"])

    def test_base_weight_pairs_need_a_target_and_do_not_depend_on_unused_generation_weights(self):
        self.prepare(weight=0)
        self.assertIsNone(self.ds["preference_versions"][0]["source_checkpoint_id"])
        self.post_job(status=409)
        other = self.other_lora()
        Path(self.reference["file_path"]).unlink()
        job = self.post_job(init_checkpoint_id=other["id"])
        self.assertEqual(job["spec"]["preference"]["reference_sha256"], other["sha256"])

    def test_incompatible_revision_and_pruned_targets_are_not_selectable(self):
        other = self.other_lora()
        self.prepare()
        with self.db:
            self.db.execute("""UPDATE train_jobs SET spec_json=json_set(spec_json,'$.model_revision_sha256','other')
                               WHERE id='train_other'""")
        self.post_job(status=409, init_checkpoint_id=other["id"])
        self.assertEqual(self.repo.lora_checkpoints.mark_pruned([self.reference["id"]]), 1)
        self.post_job(status=409, init_checkpoint_id=self.reference["id"])
        self.assertEqual(self.client.get("/api/training/preference/checkpoints?model_id=m").json()["items"], [])
        self.agent.submit_train_job.assert_not_called()

    def test_both_modes_reference_inheritance_and_frozen_version(self):
        self.prepare()
        self.review({"decision": "pair", "chosen_id": self.ids[0], "rejected_id": self.ids[1]},
                    request_id="reverse", expected_revision=1)
        newer = self.freeze()
        self.assertEqual(newer["dataset"]["id"], self.ds["id"])
        self.assertNotEqual(newer["version_id"], self.exported["version_id"])
        first = self.post_job()
        spec = self.agent.submit_train_job.call_args.args[0]
        self.assertEqual(spec["training"], {
            "objective": "flow_dpo", "dpo_mode": "low_memory", "dpo_beta": 1000.0, "learning_rate": 1e-6, "epochs": 1,
            "micro_batch_size": 1, "gradient_accumulation_steps": 1, "caption_dropout": 0.0,
            "timestep_weighting": "uniform", "training_adapter_strength": 0.85,
        })
        self.assertEqual(spec["target_nodes"], ["spark-0", "spark-1"])
        self.assertEqual(spec["lora"], self.lora)
        self.assertEqual(spec["model_weights"]["training_adapter"], str(self.adapter))
        self.assertEqual(spec["init_checkpoint_id"], self.reference["id"])
        binding = spec["preference"]
        self.assertEqual(binding["version_id"], self.exported["version_id"])
        self.assertEqual(binding["pairs_sha256"], self.ds["preference_versions"][0]["pairs_sha256"])
        self.assertEqual(binding["cache_key"], self.train_cache["cache_key"])
        self.assertEqual(binding["reference_sha256"], self.reference["sha256"])
        self.assertEqual(binding["reference_source_path"], self.reference["file_path"])
        self.assertEqual(self.repo.train_jobs.get(first["id"])["spec"]["preference"], binding)
        for result in (first, self.client.get(JOBS).json(), self.client.get(JOBS + "/" + first["id"]).json()):
            for field in ("spec_json", "reference_source_path", "init_checkpoint_source_path", "callback_token"):
                self.assertNotIn(field, str(result))
        self.post_job(target_nodes=["spark-0"], preference_version_id=newer["version_id"],
                      training={"objective": "flow_dpo", "dpo_mode": "standard", "dpo_beta": 321,
                                "dpo_anchor_ratio": 0.1, "dpo_timestep_sampling": "stratified"})
        second = self.agent.submit_train_job.call_args.args[0]
        self.assertEqual(second["training"]["dpo_mode"], "standard")
        self.assertEqual(second["training"]["dpo_beta"], 321)
        self.assertEqual(second["training"]["dpo_anchor_ratio"], 0.1)
        self.assertEqual(second["training"]["dpo_timestep_sampling"], "stratified")
        self.assertNotEqual(second["preference"]["pairs_sha256"], binding["pairs_sha256"])
        self.assertEqual(second["train_cache_id"], spec["train_cache_id"])
        self.assertEqual(self.client.delete(JOBS + "/train_old").status_code, 409)
        self.assertEqual(self.repo.lora_checkpoints.mark_pruned([self.reference["id"]]), 0)
        self.agent.delete_job.assert_not_called()

    def test_wrong_inputs_and_corrupt_reference_never_reach_agent(self):
        self.prepare()
        self.post_job(status=422, training={})
        for bad in (
            {"preference_version_id": "unknown"}, {"init_checkpoint_id": "unrelated"},
            {"train_cache_id": "fc_old"}, {"lora": {"rank": 8}},
            {"training": {"objective": "flow_dpo", "gradient_accumulation_steps": 2}},
        ):
            with self.subTest(bad=bad):
                self.post_job(status=409, **bad)
        self.post_job(status=422, model_precision="fp8")
        self.post_job(status=422, preference_version_id=None)
        for bad in ({"dpo_timestep_sampling": "bad"}, {"dpo_anchor_ratio": True},
                    {"dpo_anchor_ratio": -0.1}, {"dpo_anchor_ratio": 1.1}, {"dpo_beta": 0},
                    {"dpo_beta": True}, {"dpo_beta": "nan"}, {"dpo_mode": "bad"}, {"dpo_mask_ratio": 0.8},
                    {"micro_batch_size": 2}, {"caption_dropout": 0.1}, {"timestep_weighting": "bell"}):
            self.post_job(status=422, training={"objective": "flow_dpo", **bad})
        self.post_job(status=422, preference_version_id=None, training={"objective": "sft", "dpo_mode": "standard"})
        self.post_job(status=409, preference_version_id=None, training={"objective": "sft"})
        Path(self.reference["file_path"]).write_bytes(b"x" * self.reference["file_size_bytes"])
        self.post_job(status=409)
        self.agent.submit_train_job.assert_not_called()
        legacy = self.post_job(preference_version_id=None, train_cache_id="fc_old", training={})
        self.assertNotIn("preference", legacy["spec"])
        self.assertNotIn("objective", legacy["spec"]["training"])

    def test_published_source_uses_native_weights(self):
        self.prepare(asset=True, weight=0.75)
        self.post_job()
        spec = self.agent.submit_train_job.call_args.args[0]
        self.assertNotEqual(self.group["params"]["run"]["lora_sha256"], spec["preference"]["reference_sha256"])
        self.assertEqual(spec["preference"]["reference_sha256"], self.reference["sha256"])

    def test_base_model_revision_and_cache_count_must_match(self):
        self.prepare()
        cache_id = self.train_cache["id"]
        self.repo.feature_caches.update_status(cache_id, status="ready", item_count=3)
        self.post_job(status=409)
        self.repo.feature_caches.update_status(cache_id, status="ready", item_count=4)
        with self.db:
            self.db.execute("UPDATE local_models SET revision_sha256='changed' WHERE id='m'")
        self.post_job(status=409)
        self.agent.submit_train_job.assert_not_called()

    def test_agent_validation_error_does_not_echo_private_spec(self):
        with patch("server.app.services.train_agent_client.httpx.Client") as client:
            response = client.return_value.__enter__.return_value.request.return_value
            response.status_code = 422
            response.json.return_value = {
                "detail": [{"loc": ["body", "preference"], "msg": "unsupported",
                            "input": {"reference_source_path": self.reference["file_path"]}}],
            }
            with self.assertRaisesRegex(ServiceError, "body.preference unsupported") as error:
                TrainAgentClient(self.settings).submit_train_job({})
            self.assertNotIn("reference_source_path", str(error.exception))

    def test_resume_revalidates_version_and_keeps_reference_on_policy_restart(self):
        self.prepare()
        job = self.post_job()
        jid = job["id"]
        url = f"{JOBS}/{jid}/resume"
        initial = self.repo.train_jobs.get(jid)["spec"]["preference"]
        policy = self.checkpoint(jid, 2)
        self.repo.train_jobs.update(jid, status="failed", latest_resume_step=2, latest_resume_state_dir="step_000002")
        self.client.post(url, json={"resume_mode": "exact_state"}).raise_for_status()
        action = ResumeJobRequest.model_validate(self.agent.resume_job.call_args.args[1])
        self.assertEqual(action.expected_resume_step, 2)
        self.assertEqual(self.repo.train_jobs.get(jid)["spec"]["preference"], initial)
        self.repo.train_jobs.update(jid, status="failed")
        request = {"resume_mode": "weights_only", "weights_fallback_checkpoint_id": policy["id"]}
        other = {**request, "weights_fallback_checkpoint_id": self.reference["id"]}
        self.assertEqual(self.client.post(url, json=other).status_code, 409)
        self.agent.resume_job.side_effect = ServiceError(409, "busy")
        self.assertEqual(self.client.post(url, json=request).status_code, 409)
        self.assertEqual(self.repo.train_jobs.get(jid)["latest_resume_step"], 2)
        self.agent.resume_job.side_effect = None
        self.client.post(url, json=request).raise_for_status()
        action = ResumeJobRequest.model_validate(self.agent.resume_job.call_args.args[1])
        self.assertEqual(action.weights_fallback_checkpoint_path, policy["file_path"])
        self.assertEqual(action.weights_fallback_checkpoint_sha256, policy["sha256"])
        self.assertEqual(action.weights_fallback_checkpoint_id, policy["id"])
        restarted = self.repo.train_jobs.get(jid)
        self.assertEqual(restarted["spec"]["preference"], initial)
        self.assertEqual(restarted["spec"]["init_checkpoint_sha256"], policy["sha256"])
        self.assertIsNone(restarted["latest_resume_step"])
        self.repo.train_jobs.update(jid, status="failed")
        self.agent.resume_job.reset_mock()
        archive = Path(self.ds["mount_dir"]) / "versions" / (initial["version_id"] + ".tar")
        archive.write_bytes(b"bad")
        self.assertEqual(self.client.post(url, json=request).status_code, 409)
        self.agent.resume_job.assert_not_called()
