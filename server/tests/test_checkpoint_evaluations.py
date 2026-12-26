"""Evaluate native training checkpoints with real SQLite and safetensors, without a GPU."""

import json
import struct
from pathlib import Path
from unittest.mock import patch

from server.app.services.evaluations import reconcile
from server.app.utils.errors import ServiceError
from server.tests.test_checkpoint_publication import PUBLISH
from server.tests.test_evaluations import API, EvaluationFixture, sha
from server.tests.test_generated_images import HISTORY
from server.tests.test_preferences import GROUPS


class CheckpointEvaluationTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_plugins.return_value = {"models": []}
        self.agent.get_cluster_status.return_value = {
            "supports_batch_evaluation": True, "supports_checkpoint_evaluation": True,
        }
        self.assets_before = set(self.settings.lora_assets_root.rglob("*"))
        with self.db:
            self.db.execute(
                """UPDATE train_jobs SET spec_json=json_set(spec_json,'$.lora.rank',2,'$.lora.alpha',0.75)
                   WHERE id='train_old'"""
            )
            self.db.execute("UPDATE exported_datasets SET trigger_word='ink_style' WHERE id='d'")
        self.job_dir = self.root / "jobs/train_old"
        self.ckpt = self.checkpoint(50)
        self.source = Path(self.ckpt["file_path"])
        self.body = {"checkpoint_id": self.ckpt["id"], "val_prompt_set_id": self.sid, "weights": [0.75]}

    def checkpoint(self, step):
        path = self.job_dir / "checkpoints" / f"step_{step:06d}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"__metadata__": {"lora_rank": "2", "lora_alpha": "0.75"}}
        for i, suffix in enumerate(("A", "B")):
            header[f"blocks.0.attn.qkv_proj.lora_{suffix}.default.weight"] = {
                "dtype": "F32", "shape": [2, 4] if not i else [4, 2], "data_offsets": [i * 32, (i + 1) * 32],
            }
        data = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(data)) + data + struct.pack("<16f", *[0.1] * 16))
        return self.repo.lora_checkpoints.upsert(
            "train_old",
            {
                "step": step,
                "file_path": str(path),
                "file_size_bytes": path.stat().st_size,
                "sha256": sha(path.read_bytes()),
                "is_final": step == 50,
            },
        )

    def assert_unpublished(self):
        self.assertEqual(set(self.settings.lora_assets_root.rglob("*")), self.assets_before)
        self.assertEqual(self.repo.lora_checkpoints.get(self.ckpt["id"])["published_once"], 0)
        self.assertFalse((self.job_dir / ".published-checkpoints/50.lock").exists())
        self.assertEqual([a["id"] for a in self.repo.lora_assets.list()], ["lora_test"])
        self.assertEqual(sha(self.source.read_bytes()), self.ckpt["sha256"])

    def assert_checkpoint_dispatch(self, run, spec):
        self.assertIsNone(run["lora_asset_id"])
        snapshot = run["asset_snapshot"]
        self.assertEqual(snapshot["source_type"], "checkpoint")
        self.assertEqual(snapshot["id"], self.ckpt["id"])
        self.assertEqual(snapshot["source_checkpoint_id"], self.ckpt["id"])
        self.assertEqual(snapshot["source_job_id"], self.ckpt["job_id"])
        self.assertEqual(snapshot["source_sha256"], self.ckpt["sha256"])
        self.assertEqual(spec["job_id"], run["id"])
        self.assertNotIn("lora_asset_id", spec)
        self.assertNotIn("lora_filename", spec)
        self.assertNotIn("lora_filename", run["runtime"])
        self.assertNotIn(self.source.name, json.dumps(spec))
        self.assertNotIn("file_path", spec["checkpoint"])
        expected = {"job_id": self.ckpt["job_id"], "step": 50, "rank": 2, "alpha": 0.75}
        self.assertEqual(spec["checkpoint"], expected)
        self.assertEqual(snapshot["step"], expected["step"])
        self.assertEqual(spec["lora_sha256"], self.ckpt["sha256"])
        self.assertEqual(spec["lora_sha256"], run["lora_sha256"])

    def assert_history(self, origin, specs):
        response = self.client.get(HISTORY, params={"origin": origin, "checkpoint_id": self.ckpt["id"]})
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["items"]
        expected = {i["generated_image_id"] for spec in specs for i in spec["images"]}
        self.assertTrue(expected)
        self.assertEqual({row["id"] for row in rows}, expected)
        for row in rows:
            self.assertEqual(row["checkpoint_id"], self.ckpt["id"])
            self.assertEqual(row["params"]["runtime"]["checkpoint_id"], self.ckpt["id"])
            self.assertEqual(row["params"]["source"]["source_checkpoint_id"], self.ckpt["id"])
            self.assertIsNone(row["params"]["source"]["lora_asset_id"])

    def test_checkpoints_exclude_pruned_missing_and_truncated_files(self):
        pruned, missing, truncated = (self.checkpoint(step) for step in (10, 20, 30))
        self.repo.lora_checkpoints.mark_pruned([pruned["id"]])
        Path(missing["file_path"]).unlink()
        Path(truncated["file_path"]).write_bytes(b"bad")
        response = self.client.get(f"{API}/checkpoints")
        self.assertEqual(response.status_code, 200, response.text)
        (row,) = response.json()["items"]
        for key in ("id", "job_id", "step", "sha256", "is_final", "created_at"):
            self.assertEqual(row[key], self.ckpt[key])
        self.assertEqual(
            (row["job_name"], row["base_model_id"], row["trigger_word"]), ("Test", "m", "ink_style")
        )
        self.assertNotIn("file_path", row)
        for ckpt in (pruned, missing, truncated):
            with self.subTest(step=ckpt["step"]):
                response = self.client.post(API, json={**self.body, "checkpoint_id": ckpt["id"]})
                self.assertIn(response.status_code, (400, 404, 409), response.text)
        self.agent.submit_eval_job.assert_not_called()
        self.assert_unpublished()

    def test_reject_ambiguous_sources_changed_weights_and_invalid_cache_without_leaks(self):
        for body in (
            {**self.body, "lora_asset_id": "lora_test"},
            {k: v for k, v in self.body.items() if k != "checkpoint_id"},
        ):
            self.assertEqual(self.client.post(API, json=body).status_code, 422)
        original = self.source.read_bytes()
        self.source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        self.assertEqual(self.client.post(API, json=self.body).status_code, 409)
        self.source.write_bytes(original)
        bad_cache = {**self.body, "val_cache_id": "vc2_missing"}
        self.assertEqual(self.client.post(API, json=bad_cache).status_code, 409)
        self.assertEqual(self.client.get(API).json()["total"], 0)
        self.agent.submit_eval_job.assert_not_called()
        self.assert_unpublished()

    def test_unpinned_run_preserves_checkpoint_snapshot_while_building_cache(self):
        rows = self.repo.val_prompt_sets.get(self.sid)["items"]
        rows[0]["use_trigger"] = True
        self.repo.val_prompt_sets.update(self.sid, None, None, rows)
        (run,) = self.post_runs()
        self.assertEqual(run["stage"], "waiting_cache")
        self.agent.submit_eval_job.assert_not_called()
        self.complete_cache()
        reconcile(self.repo, self.agent, self.settings)
        self.agent.submit_eval_job.assert_called_once()
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assert_checkpoint_dispatch(run, spec)
        self.assertEqual(run["runtime"]["trigger_word"], "ink_style")
        self.assertEqual(spec["prompts"][0]["text"], "ink_style，教室近景")
        self.assertEqual(spec["prompts"][1]["text"], "乐队")
        saved = self.client.get(f"{API}/{run['id']}").json()
        self.assertEqual(saved["run"]["asset_snapshot"], run["asset_snapshot"])
        self.assertEqual(len(saved["samples"]), 2)
        self.assertEqual(
            {s["generated_image_id"] for s in saved["samples"]},
            {image["generated_image_id"] for image in spec["images"]},
        )
        self.assert_unpublished()

    def test_paused_checkpoint_stays_protected_and_resume_revalidates_weights(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        run, = self.post_runs(val_cache_id=cid)
        rid = run["id"]
        self.agent.cancel_job.return_value = {"status": "cancelled", "run_token": rid + ":r0"}
        self.assertEqual(self.client.post(f"{API}/{rid}/pause").json()["status"], "paused")
        self.assertIn(self.ckpt["id"], self.repo.lora_checkpoints.in_use("train_old"))
        original = self.source.read_bytes()
        self.source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        self.assertEqual(self.client.post(f"{API}/{rid}/resume").status_code, 409)
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "paused")
        self.agent.submit_eval_job.assert_called_once()
        self.source.write_bytes(original)
        self.agent.submit_eval_job.side_effect = lambda spec: {"status": "queued", "run_token": rid + ":r1"}
        resumed = self.client.post(f"{API}/{rid}/resume").json()
        self.assert_checkpoint_dispatch(resumed, self.agent.submit_eval_job.call_args.args[0])
        self.assert_unpublished()

    def test_weights_and_retries_use_original_checkpoint_and_can_still_publish(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        with patch("server.app.services.lora_assets.convert_lora_safetensors_for_comfyui") as convert:
            first, second = self.post_runs(val_cache_id=cid, weights=[0.5, 1])
            convert.assert_not_called()
        specs = {call.args[0]["job_id"]: call.args[0] for call in self.agent.submit_eval_job.call_args_list}
        self.assert_checkpoint_dispatch(first, specs[first["id"]])
        self.assert_checkpoint_dispatch(second, specs[second["id"]])
        self.assert_history("eval_sample", specs.values())
        self.assert_unpublished()

        for run in (first, second):
            self.event(run["id"], 1, "job_finished", status="failed").raise_for_status()
        self.client.delete(f"{API}/{first['id']}").raise_for_status()
        self.assert_unpublished()
        rid = second["id"]
        self.agent.submit_eval_job.side_effect = lambda spec: {"run_token": rid + ":r1", "status": "queued"}
        retry = self.client.post(f"{API}/{rid}/retry")
        self.assertEqual(retry.status_code, 202, retry.text)
        resent = self.agent.submit_eval_job.call_args.args[0]
        self.assert_checkpoint_dispatch(retry.json()["run"], resent)
        self.assertEqual(resent["images"], [{**i, "retry_count": 1} for i in specs[rid]["images"]])
        self.agent.cancel_job.return_value = {"status": "cancelled", "run_token": rid + ":r1"}
        self.client.post(f"{API}/{rid}/cancel").raise_for_status()
        self.assert_unpublished()
        publication = self.client.post(PUBLISH, json={"checkpoint_id": self.ckpt["id"], "name": "ink"})
        self.assertEqual(publication.status_code, 201, publication.text)
        asset = publication.json()
        self.assertEqual(asset["source_checkpoint_id"], self.ckpt["id"])
        self.assertEqual(self.repo.lora_checkpoints.get(self.ckpt["id"])["published_once"], 1)
        (still_available,) = self.client.get(f"{API}/checkpoints").json()["items"]
        self.assertEqual(still_available["id"], self.ckpt["id"])
        self.assertEqual(still_available["sha256"], self.ckpt["sha256"])
        self.client.delete(f"{API}/{rid}").raise_for_status()
        self.assertTrue(Path(self.repo.lora_assets.get(asset["id"])["file_path"]).is_file())
        self.assertEqual(sha(self.source.read_bytes()), self.ckpt["sha256"])
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_single_candidate_dpo_uses_the_requested_sft_checkpoint_and_fixed_seed(self):
        self.cache(self.sid)
        cached = self.complete_cache()
        run, = self.post_runs(
            type="batch", group_type="DPO", images_per_prompt=1, seed_mode="fixed", seed="42",
            val_cache_id=cached["feature_cache_id"], weights=[1],
        )
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assert_checkpoint_dispatch(run, spec)
        self.assertEqual([i["params"]["seed"] for i in spec["images"]], ["42", "42"])
        self.assertEqual([p["seed"] for p in spec["prompts"]], [p["seed"] for p in cached["prompts"]])
        self.assertEqual((run["type"], run["total"], run["runtime"]["seed_mode"]), ("batch", 2, "fixed"))
        group = self.client.get(f"{GROUPS}/{run['group_id']}").json()
        self.assertEqual(group["params"]["request"]["checkpoint_id"], self.ckpt["id"])
        self.assertEqual([p["seeds"] for p in group["params"]["prompts"]], [["42"], ["42"]])
        self.assert_history("preference_candidate", [spec])
        self.assert_unpublished()

    def test_batch_preserves_original_checkpoint_after_group_deletion(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        (run,) = self.post_runs(
            type="batch", group_type="DPO", images_per_prompt=2, seed_mode="random", val_cache_id=cid
        )
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assert_checkpoint_dispatch(run, spec)
        self.assertEqual(spec["type"], "batch")
        self.assertEqual(len(spec["images"]), 4)
        self.assert_history("preference_candidate", [spec])
        group_url = f"{GROUPS}/{run['group_id']}"
        group = self.client.get(group_url).json()
        self.assertEqual(group["params"]["request"]["checkpoint_id"], self.ckpt["id"])
        self.assertEqual(group["params"]["run"]["asset_snapshot"], run["asset_snapshot"])
        self.assertEqual(group["item_count"], 4)
        self.event(run["id"], 1, "job_finished", status="failed").raise_for_status()
        self.assertEqual(self.client.delete(f"{API}/{run['id']}").status_code, 409)
        self.assert_unpublished()
        self.client.delete(group_url).raise_for_status()
        self.assert_unpublished()
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_older_master_can_still_use_published_lora(self):
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        self.cache(self.sid)
        self.body["val_cache_id"] = self.complete_cache()["feature_cache_id"]
        for extra in ({}, {"type": "batch", "group_type": "DPO", "images_per_prompt": 2, "seed_mode": "random"}):
            response = self.client.post(API, json={**self.body, **extra})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertIn("0.5.0", response.text)
        self.assertEqual(self.client.get(API).json()["total"], 0)
        self.body = {**self.body, "lora_asset_id": "lora_test"}
        del self.body["checkpoint_id"]
        self.post_runs()
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(spec["lora_asset_id"], "lora_test")
        self.assertNotIn("checkpoint", spec)

    def test_original_file_protected_only_while_needed(self):
        self.checkpoint(10)
        (run,) = self.post_runs()
        self.assertEqual(run["stage"], "waiting_cache")
        prune = "/api/loras/jobs/train_old/checkpoints/prune"
        checkpoints = self.repo.lora_checkpoints
        replayed = checkpoints.upsert("train_old", self.ckpt)
        self.assertEqual(replayed["sha256"], self.ckpt["sha256"])
        with self.assertRaises(ServiceError):
            checkpoints.upsert("train_old", {**self.ckpt, "sha256": "0" * 64})
        with self.assertRaises(ServiceError):
            checkpoints.check_protection("train_old", resume_step=10)
        self.assertEqual(self.client.post(prune, json={}).json()["kept_ids"], [self.ckpt["id"]])
        self.assert_unpublished()
        self.client.post(f"{API}/{run['id']}/cancel").raise_for_status()
        self.assertEqual(self.client.post(prune, json={}).json()["pruned_count"], 1)
        self.assertFalse(self.source.exists())
        self.assertEqual(self.client.get(f"{API}/{run['id']}").json()["run"]["asset_snapshot"], run["asset_snapshot"])

    def test_retry_rejects_changed_or_pruned_checkpoint(self):
        self.cache(self.sid)
        (run,) = self.post_runs(val_cache_id=self.complete_cache()["feature_cache_id"])
        rid = run["id"]
        self.event(rid, 1, "job_finished", status="failed").raise_for_status()
        original = self.source.read_bytes()
        self.source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        self.assertEqual(self.client.post(f"{API}/{rid}/retry").status_code, 409)
        self.source.write_bytes(original)
        self.repo.lora_checkpoints.mark_pruned([self.ckpt["id"]])
        self.assertEqual(self.client.post(f"{API}/{rid}/retry").status_code, 409)
        self.agent.submit_eval_job.assert_called_once()
        self.assert_unpublished()
