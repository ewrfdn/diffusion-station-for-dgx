"""Exercise evaluation creation with a selected base and no weight source."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from server.app.migrations import base_eval_v1, run_migrations
from server.app.migrations.runner import MIGRATION_DIR
from server.app.services.evaluations import reconcile
from server.app.services.training import TrainingService
from server.tests.test_evaluations import API, EvaluationFixture
from server.tests.test_generated_migration import restore_asset_only_schema
from server.tests.test_qwen_image_21 import P3, VAL, QwenFixture


class BaseEvaluationTests(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {"agent_online": True, "supports_base_evaluation": True}
        self.base = {"base_model_id": "m", "val_prompt_set_id": self.sid}

    def test_no_assets_build_cache_then_retry_without_weights(self):
        with self.db:
            self.db.execute("DELETE FROM lora_assets")
        self.weight.unlink()
        result = self.client.post(API, json=self.base)
        self.assertEqual(result.status_code, 202, result.text)
        run, = result.json()["items"]
        self.assertEqual(run["stage"], "waiting_cache")
        self.assertEqual(run["asset_snapshot"]["source_type"], "base")
        self.assertEqual(run["asset_snapshot"]["id"], "m")
        self.assertIsNone(run["lora_asset_id"])
        self.assertIsNone(run["lora_sha256"])
        self.assertNotIn("lora_filename", run["runtime"])
        self.agent.submit_eval_job.assert_not_called()
        self.complete_cache()
        reconcile(self.repo, self.agent, self.settings)
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertTrue(spec["base_only"])
        self.assertEqual(spec["lora_weight"], 0)
        self.assertNotIn("checkpoint", spec)
        self.assertNotIn("lora_asset_id", spec)
        self.assertEqual(spec["model_id"], "m")
        rid = run["id"]
        self.event(rid, 1, "job_finished", status="failed").raise_for_status()
        self.agent.submit_eval_job.side_effect = lambda _: {"status": "queued", "run_token": f"{rid}:r1"}
        retry = self.client.post(f"{API}/{rid}/retry")
        self.assertEqual(retry.status_code, 202, retry.text)
        second = self.agent.submit_eval_job.call_args.args[0]
        self.assertTrue(second["base_only"])
        self.assertEqual(second["images"], [{**i, "retry_count": 1} for i in spec["images"]])

    def test_base_pause_resume_keeps_rated_images_and_skips_completed_prompts(self):
        result = self.client.post(API, json=self.base)
        result.raise_for_status()
        rid = result.json()["items"][0]["id"]
        url = f"{API}/{rid}"
        self.client.post(f"{url}/pause").raise_for_status()
        self.complete_cache()
        reconcile(self.repo, self.agent, self.settings)
        self.agent.submit_eval_job.assert_not_called()
        self.client.post(f"{url}/resume").raise_for_status()
        self.event(rid, 1, "eval_sample", prompt_index=0, status="succeeded",
                   image_relpath="prompt_00.png").raise_for_status()
        sample = self.client.get(url).json()["samples"][0]
        rating = {"quality_score": 81, "verdict": "pass"}
        self.client.patch(f"{API}/samples/{sample['id']}", json=rating).raise_for_status()
        self.event(rid, 2, "job_finished", status="partial").raise_for_status()
        self.agent.submit_eval_job.side_effect = lambda _: {"status": "queued", "run_token": f"{rid}:r1"}
        self.client.post(f"{url}/retry").raise_for_status()
        plan = self.agent.submit_eval_job.call_args.args[0]
        self.assertTrue(plan["base_only"])
        self.assertEqual(plan["retry_indices"], [1])
        saved = self.client.get(url).json()["samples"][0]
        self.assertEqual(saved["id"], sample["id"])
        self.assertEqual({k: saved[k] for k in rating}, rating)

    def test_after_cache_build_waits_for_agent_and_rechecks_model_revision(self):
        result = self.client.post(API, json=self.base)
        result.raise_for_status()
        rid = result.json()["items"][0]["id"]
        self.complete_cache()
        self.agent.get_cluster_status.return_value["agent_online"] = False
        reconcile(self.repo, self.agent, self.settings)
        self.assertEqual(self.client.get(f"{API}/{rid}").json()["run"]["stage"], "waiting_cache")
        self.agent.get_cluster_status.return_value["agent_online"] = True
        with self.db:
            self.db.execute("UPDATE local_models SET revision_sha256='changed' WHERE id='m'")
        reconcile(self.repo, self.agent, self.settings)
        run = self.client.get(f"{API}/{rid}").json()["run"]
        self.assertEqual(run["status"], "failed")
        self.assertIn("模型或权重已变更", run["error_detail"])
        self.agent.submit_eval_job.assert_not_called()

    def test_disallow_model_mismatch_and_accidental_fallback(self):
        for payload, code in (
            ({"val_prompt_set_id": self.sid}, 422),
            ({**self.base, "base_model_id": "missing"}, 409),
            ({**self.base, "weights": [1]}, 422),
            ({**self.base, "weights": [0, 1]}, 422),
            ({**self.base, "type": "batch", "group_type": "DPO", "images_per_prompt": 2,
              "seed_mode": "random", "val_cache_id": "vc2_test"}, 422),
            ({**self.body, "checkpoint_id": "conflict"}, 422),
            ({**self.body, "base_model_id": "other"}, 409),
            ({**self.body, "base_model_id": "m", "lora_asset_id": "gone"}, 409),
        ):
            with self.subTest(payload=payload):
                result = self.client.post(API, json=payload)
                self.assertEqual(result.status_code, code, result.text)
        self.agent.get_cluster_status.return_value = {"agent_online": True}
        self.assertEqual(self.client.post(API, json=self.base).status_code, 409)
        self.agent.submit_precache_job.assert_not_called()
        self.agent.submit_eval_job.assert_not_called()

    def test_model_revision_change_prevents_base_retry(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        response = self.client.post(API, json={**self.base, "val_cache_id": cid, "weights": [0]})
        self.assertEqual(response.status_code, 202, response.text)
        rid = response.json()["items"][0]["id"]
        self.event(rid, 1, "job_finished", status="failed").raise_for_status()
        with self.db:
            self.db.execute("UPDATE local_models SET revision_sha256='changed' WHERE id='m'")
        self.assertEqual(self.client.post(f"{API}/{rid}/retry").status_code, 409)
        self.agent.submit_eval_job.assert_called_once()

    def test_upgrade_0010_database_and_preserve_assets_and_sample_links(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        self.post_runs(val_cache_id=cid, weights=[0, 1])
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "fixture.sqlite3"
        db = self.enterContext(closing(sqlite3.connect(path)))
        self.db.backup(db)
        restore_asset_only_schema(db)
        for script in MIGRATION_DIR.glob("[0-9]*.py"):
            if script.name < "0011":
                shutil.copyfile(script, root / script.name)
        run_migrations(path, root)
        self.assertTrue(base_eval_v1.needs_rebuild(db))
        tables = ("lora_eval_runs", "lora_eval_samples", "generated_images", "generation_rounds", "generation_round_items")

        def rows():
            return {t: db.execute(f"SELECT rowid,* FROM {t} ORDER BY rowid").fetchall() for t in tables}

        before = rows()
        self.assertTrue(all(before.values()))
        db.execute("PRAGMA foreign_keys=OFF")
        with db:
            db.execute("CREATE TABLE orphan(run_id TEXT REFERENCES lora_eval_runs(id))")
            db.execute("INSERT INTO orphan VALUES ('lost')")
        db.execute("PRAGMA foreign_keys=ON")
        with self.assertRaisesRegex(ValueError, "Foreign key failure"):
            run_migrations(path)
        self.assertTrue(base_eval_v1.needs_rebuild(db))
        self.assertEqual(before, rows())
        db.execute("DROP TABLE orphan")
        for _ in range(2):
            run_migrations(path)
            TrainingService(path).initialize()
            self.assertFalse(base_eval_v1.needs_rebuild(db))
            self.assertEqual(before, rows())
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
        db.row_factory = sqlite3.Row
        row = dict(db.execute("SELECT * FROM lora_eval_runs LIMIT 1").fetchone())
        snapshot = {"source_type": "base", "base_model_id": "m", "id": "m", "model_profile_id": "minimax_h3_image",
                    "name": "Base", "version": ""}
        runtime = json.loads(row["runtime_json"])
        runtime.pop("lora_filename")
        row.update(id="bare_model", lora_weight=0, lora_sha256=None, lora_asset_id=None,
                   asset_snapshot_json=json.dumps(snapshot), runtime_json=json.dumps(runtime))
        sql = f"INSERT INTO lora_eval_runs ({','.join(row)}) VALUES ({','.join('?' for _ in row)})"
        for patch in ({"lora_weight": 1}, {"lora_asset_id": "lora_test"}, {"lora_sha256": "d" * 64},
                      {"asset_snapshot_json": json.dumps({**snapshot, "base_model_id": "m2"})},
                      {"runtime_json": json.dumps({**runtime, "lora_filename": "adapter.safetensors"})}):
            with self.subTest(fields=list(patch)), self.assertRaises(sqlite3.IntegrityError), db:
                db.execute(sql, tuple((row | patch).values()))
        with db:
            db.execute(sql, tuple(row.values()))


class QwenBaseEvaluationTests(QwenFixture):
    def test_base_only_dual_spec_validates_with_real_agent_and_rejects_wrong_model(self):
        self.agent.get_cluster_status.return_value["supports_base_evaluation"] = True
        model = self.register()
        self.client.post(VAL, json={"model_id": model["id"], "val_prompt_set_id": self.sid}).raise_for_status()
        cache = self.complete_cache()["feature_cache_id"]
        image = self.repo.trainer_images.create({
            "image_ref": "test:qwen", "image_digest": P3, "backend_id": "diffsynth_studio",
        })
        body = {"base_model_id": model["id"], "val_prompt_set_id": self.sid, "val_cache_id": cache,
                "trainer_image_id": image["id"], "node_mode": "dual", "cfg_scale": 2.5, "negative_prompt": "blur"}
        bad = self.client.post(API, json={**body, "lora_asset_id": "lora_test", "weights": [1]})
        self.assertEqual(bad.status_code, 409)
        self.agent.submit_eval_job.assert_not_called()
        result = self.client.post(API, json=body)
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.eval_spec_type.model_validate(self.agent.submit_eval_job.call_args.args[0])
        self.registry.get_backend(spec.backend_id).validate_eval(spec, self.registry.get_model(spec.model_profile_id))
        self.assertTrue(spec.base_only)
        self.assertEqual(spec.model_id, model["id"])
        self.assertEqual(spec.inference_steps, 40)
        self.assertEqual(spec.negative_prompt, "blur")
        self.assertEqual(len(spec.images), 2)
        self.assertEqual(spec.node_mode, "dual")
        self.assertIsNone(spec.lora_sha256)
