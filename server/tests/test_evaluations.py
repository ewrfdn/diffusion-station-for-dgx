"""Exercise HTTP, snapshot storage and resource lifetimes without a live training host."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.services.evaluations import reconcile
from server.app.services.train_agent_client import TrainAgentClient
from server.app.utils.errors import ServiceError
from server.tests.test_training_integration import _make_settings

API = "/api/loras/evaluations"
CACHE = "/api/training/caches"
CALLBACK = "/api/internal/training/events"
LARGE_SEED = 2**63 - 1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def item(text="教室近景", seed=42, label="近景"):
    return {"prompt_text": text, "seed": seed, "label": label}


class EvaluationFixture(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.settings = _make_settings(Path(tmp))
        app = create_app(self.settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers["Authorization"] = "Bearer " + self.settings.token
        self.repo = app.state.training
        self.agent = app.state.train_agent = Mock(spec=TrainAgentClient)
        self.agent.get_job.side_effect = ServiceError(503, "offline")
        self.agent.submit_precache_job.side_effect = self.accept
        self.agent.submit_eval_job.side_effect = self.accept
        self.agent.delete_job.return_value = {"deleted_nodes": ["spark-0"]}
        self.agent.delete_cache.return_value = {"deleted_nodes": ["spark-0"]}
        self.root = self.settings.train_work_root
        self.model = self.settings.train_model_root / "m"
        for comp in ("text_encoder", "processor"):
            directory = self.model / "files" / comp
            directory.mkdir(parents=True)
            (directory / "config.json").write_text("a")
        self.repo.local_models.create(
            {
                "id": "m",
                "display_name": "Test",
                "model_profile_id": "minimax_h3_image",
                "bind_mode": "bundle_dir",
                "source_paths": {},
                "mount_dir": str(self.model),
                "revision_sha256": "rev",
                "total_bytes": 2,
            }
        )
        image = self.repo.trainer_images.create(
            {
                "backend_id": "diffsynth_studio",
                "image_ref": "test:v1",
                "image_digest": "sha256:abc",
                "is_default": True,
            }
        )
        self.repo.exported_datasets.create(
            {
                "id": "d",
                "display_name": "Test",
                "sample_count": 1,
                "shard_count": 1,
                "total_bytes": 2,
                "mount_dir": str(self.root / "data"),
                "manifest_sha256": "drev",
            }
        )
        self.repo.feature_caches.create(
            {
                "id": "fc_old",
                "cache_type": "train_feature",
                "cache_key": "train",
                "dataset_id": "d",
                "model_id": "m",
                "backend_id": "diffsynth_studio",
                "resolution_profile": "720p_ar",
                "mount_dir": str(self.root / "cache" / "fc_old"),
                "status": "ready",
            }
        )
        self.repo.train_jobs.create(
            {
                "id": "train_old",
                "display_name": "Test",
                "model_id": "m",
                "model_profile_id": "minimax_h3_image",
                "backend_id": "diffsynth_studio",
                "trainer_image_id": image["id"],
                "image_digest": image["image_digest"],
                "dataset_id": "d",
                "train_cache_id": "fc_old",
                "target_nodes": ["spark-0"],
                "spec": {"legacy": True},
                "status": "succeeded",
                "output_dir": str(self.root / "jobs" / "train_old"),
            }
        )
        self.weight = self.settings.lora_assets_root / "lora_test" / "a.safetensors"
        self.weight.parent.mkdir(parents=True)
        self.weight.write_bytes(b"asset")
        self.repo.lora_assets.create(
            {
                "id": "lora_test",
                "name": "Test",
                "version": "v1",
                "base_model_id": "m",
                "model_profile_id": "minimax_h3_image",
                "source_job_id": "train_old",
                "rank": 32,
                "alpha": 16,
                "file_path": str(self.weight),
                "file_size_bytes": 5,
                "sha256": sha(b"asset"),
            }
        )
        self.sid = self.repo.val_prompt_sets.create("A", "", [item(seed=LARGE_SEED), item("乐队", 7)])["id"]
        self.body = {"lora_asset_id": "lora_test", "val_prompt_set_id": self.sid, "weights": [0, 0.75, 1]}
        self.db = self.enterContext(closing(sqlite3.connect(self.settings.db_path)))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")

    def accept(self, spec):
        return {"status": "queued", "run_token": spec["job_id"] + ":r0", "seq": 0}

    def event(self, job, seq, event, *, attempt=0, **payload):
        return self.client.post(
            CALLBACK,
            headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token},
            json={
                "job_id": job,
                "seq": seq,
                "event_id": f"{job}:{seq}",
                "run_token": f"{job}:r{attempt}",
                "timestamp": "now",
                "type": event,
                "payload": payload,
            },
        )

    def cache(self, sid):
        r = self.client.post(CACHE + "/val", json={"model_id": "m", "val_prompt_set_id": sid})
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()

    def complete_cache(self):
        spec = self.agent.submit_precache_job.call_args.args[0]
        root = self.root / "val-cache"
        entries = []
        for key in sorted({p["encoding_key"] for p in spec["prompts"]}):
            data = key.encode()
            file = root / "_entries" / key[:2] / key / (sha(data) + ".pt")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
            entries.append({"encoding_key": key, "file_sha256": sha(data), "file_bytes": len(data)})
            (file.parent / ".verified").write_text(json.dumps(entries[-1]), encoding="utf-8")
        cid = spec["feature_cache_id"]
        m = {
            k: spec[k]
            for k in (
                "feature_cache_id",
                "model_id",
                "val_prompt_set_id",
                "encoder_config",
                "prompts",
            )
        }
        key = self.repo.feature_caches.get(cid)["cache_key"]
        m.update(version=2, cache_key=key, embeddings=entries)
        data = json.dumps(m).encode()
        (root / cid).mkdir(parents=True, exist_ok=True)
        (root / cid / "manifest.json").write_bytes(data)
        (root / cid / ".verified").write_text(sha(data))
        result = {
            "feature_cache_id": cid,
            "cache_key": key,
            "embeddings": entries,
            "item_count": len(spec["prompts"]),
            "total_bytes": len(data),
            "synced_nodes": ["spark-0"],
        }
        r = self.event(spec["job_id"], 1, "job_finished", status="succeeded", cache_result=result)
        self.assertEqual(r.status_code, 200, r.text)
        return spec

    def post_runs(self, **kwargs):
        r = self.client.post(API, json={**self.body, **kwargs})
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["items"]


class EvaluationReviewTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.cache(self.sid)
        self.cid = self.complete_cache()["feature_cache_id"]
        run, = self.post_runs(val_cache_id=self.cid, weights=[0.75])
        self.url = f"{API}/{run['id']}"
        self.event(
            run["id"], 1, "eval_sample", prompt_index=0, status="succeeded", image_relpath="prompt_00.png"
        ).raise_for_status()
        self.first, self.pending = self.client.get(self.url).json()["samples"]
        self.endpoint = f"{API}/samples/{self.first['id']}"

    def test_review_fields_are_independent_and_keep_other_validation_keys(self):
        self.assertIsNone(self.first["quality_score"])
        initial = self.client.patch(self.endpoint, json={"verdict": "pass", "review_note": "保留"}).json()
        patch = {"quality_score": 0, "revision": initial["revision"]}
        scored = self.client.patch(self.endpoint, json=patch).json()
        self.assertEqual((scored["quality_score"], scored["verdict"], scored["review_note"]), (0, "pass", "保留"))
        self.assertEqual(self.client.patch(self.endpoint, json=patch).status_code, 409)
        query = "SELECT validate_json FROM lora_eval_samples WHERE id=?"
        target = (self.first["id"],)
        self.assertEqual(json.loads(self.db.execute(query, target).fetchone()[0]), {"version": 1, "quality_score": 0})
        self.client.patch(self.endpoint, json={"verdict": "unsure"}).raise_for_status()
        self.assertEqual(self.client.get(self.url).json()["samples"][0]["quality_score"], 0)
        with self.db:
            self.db.execute(
                "UPDATE lora_eval_samples SET validate_json=json_set(validate_json,'$.extra',42) WHERE id=?", target
            )
        saved = self.client.patch(self.endpoint, json={"quality_score": None}).json()
        self.assertEqual((saved["quality_score"], saved["verdict"], saved["review_note"]), (None, "unsure", "保留"))
        self.assertEqual(json.loads(self.db.execute(query, target).fetchone()[0]), {"version": 1, "extra": 42})

    def test_score_filter_keeps_run_totals_and_validates_bounds(self):
        self.client.patch(self.endpoint, json={"quality_score": 100}).raise_for_status()
        for params, expected in (
            ({"min_score": 0}, [100]), ({"max_score": 99}, []), ({"min_score": 100, "max_score": 100}, [100]),
        ):
            data = self.client.get(self.url, params=params).json()
            self.assertEqual([s["quality_score"] for s in data["samples"]], expected)
            self.assertEqual((data["run"]["decided"], data["run"]["passed"], data["run"]["total"]), (0, 0, 2))
        for params in ({"min_score": -1}, {"max_score": 101}, {"min_score": 1.5}, {"min_score": 1, "max_score": 0}):
            self.assertEqual(self.client.get(self.url, params=params).status_code, 422)

    def test_reject_invalid_reviews_pending_images_and_dpo(self):
        for invalid in (-1, 101, True, "90", 1.25, 1.0):
            self.assertEqual(self.client.patch(self.endpoint, json={"quality_score": invalid}).status_code, 422)
        for body in ({}, {"revision": self.first["revision"]}, {"validate_json": {"quality_score": 1}}):
            self.assertEqual(self.client.patch(self.endpoint, json=body).status_code, 422)
        pending = f"{API}/samples/{self.pending['id']}"
        self.assertEqual(self.client.patch(pending, json={"quality_score": 10}).status_code, 409)
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        batch, = self.post_runs(
            val_cache_id=self.cid, type="batch", group_type="DPO", seed_mode="random",
            images_per_prompt=2, weights=[0.75],
        )
        url = f"{API}/{batch['id']}"
        self.assertEqual(self.client.get(url, params={"min_score": 0}).status_code, 422)
        self.assertEqual(self.client.get(url).json()["samples"], [])
        self.assertEqual(self.client.get(self.url).json()["samples"], [self.first, self.pending])


class EvaluationTest(EvaluationFixture):
    def test_list_keeps_total_progress_but_times_only_the_current_attempt(self):
        self.cache(self.sid)
        cache_id = self.complete_cache()["feature_cache_id"]
        (run,) = self.post_runs(val_cache_id=cache_id, weights=[0.75])
        rid = run["id"]
        self.assertIsNone(run["started_at"])
        self.assertEqual(run["attempt_generated"], 0)
        output = {"prompt_index": 0, "status": "succeeded", "image_relpath": "prompt_00.png"}
        self.event(rid, 1, "eval_sample", **output).raise_for_status()
        self.event(rid, 2, "job_finished", status="partial").raise_for_status()
        first = self.client.get(API).json()["items"][0]
        self.assertEqual((first["generated"], first["attempt_generated"]), (1, 1))
        self.assertTrue(first["started_at"] and first["finished_at"])

        self.agent.submit_eval_job.side_effect = lambda spec: {"status": "queued", "run_token": rid + ":r1"}
        self.client.post(f"{API}/{rid}/retry").raise_for_status()
        self.event(rid, 1, "stage_changed", attempt=1, to_stage="E_GENERATING").raise_for_status()
        running = self.client.get(API).json()["items"][0]
        self.assertEqual((running["generated"], running["attempt_generated"]), (1, 0))
        self.assertNotEqual(running["started_at"], first["started_at"])
        self.assertIsNone(running["finished_at"])
        self.event(rid, 2, "eval_sample", attempt=1, prompt_index=1,
                   status="succeeded", image_relpath="prompt_01.png").raise_for_status()
        self.event(rid, 3, "job_finished", attempt=1, status="succeeded").raise_for_status()
        last = self.client.get(f"{API}/{rid}").json()["run"]
        self.assertEqual((last["generated"], last["attempt_generated"]), (2, 1))
        self.assertEqual(last["started_at"], running["started_at"])
        self.assertTrue(last["finished_at"])

    def test_pinned_v2_uses_saved_prompts_and_fixed_seed_without_rebuilding(self):
        self.cache(self.sid)
        cached = self.complete_cache()
        cid = cached["feature_cache_id"]
        listing = self.client.get(CACHE, params={"cache_type": "val_prompt"}).json()["items"]
        self.assertEqual(listing[0]["encoder_image_digest"], "sha256:abc")
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("之后修改", 8)])
        fixed = "9007199254740993"
        run = self.post_runs(
            val_cache_id=cid, seed_mode="fixed", seed=fixed, inference_steps=12, weights=[0.6],
        )[0]
        self.assertEqual(run["runtime"]["seed_mode"], "fixed")
        self.assertEqual(run["runtime"]["seed"], fixed)
        self.assertEqual(run["val_cache_id"], cid)
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(spec["prompts"], cached["prompts"])
        self.assertEqual(spec["inference_steps"], 12)
        samples = self.client.get(f"{API}/{run['id']}").json()["samples"]
        for p, image, sample in zip(cached["prompts"], spec["images"], samples, strict=True):
            self.assertEqual(sample["seed_text"], fixed)
            self.assertEqual(image["params"]["seed"], fixed)
            self.assertEqual(image["params"]["cache_seed"], str(p["seed"]))
            self.assertEqual(image["params"]["steps"], 12)
        self.post_runs(val_cache_id=cid, weights=[0.6])
        second = self.agent.submit_eval_job.call_args.args[0]
        for p, image in zip(cached["prompts"], second["images"], strict=True):
            self.assertEqual(image["params"]["seed"], str(p["seed"]))
            self.assertNotIn("cache_seed", image["params"])
        self.agent.submit_precache_job.assert_called_once()

    def test_random_seeds_shared_between_weights_and_stable_on_retry(self):
        with patch("server.app.services.lora_eval_runs.secrets.randbits", side_effect=[0, LARGE_SEED]) as draw:
            runs = self.post_runs(seed_mode="random", weights=[0.25, 1])
            self.assertEqual(draw.call_count, 2)
            self.assertEqual(runs[0]["runtime"]["seed_mode"], "random")
            cached = self.complete_cache()
            reconcile(self.repo, self.agent, self.settings)
            self.assertEqual(self.agent.submit_eval_job.call_count, 2)
            for call in self.agent.submit_eval_job.call_args_list:
                spec = call.args[0]
                self.assertEqual(spec["prompts"], cached["prompts"])
                self.assertEqual([i["params"]["seed"] for i in spec["images"]], ["0", str(LARGE_SEED)])
            rid = spec["job_id"]
            self.event(rid, 1, "job_finished", status="failed").raise_for_status()
            self.agent.submit_eval_job.side_effect = lambda job: {"status": "queued", "run_token": f"{rid}:r1"}
            self.client.post(f"{API}/{rid}/retry").raise_for_status()
            retry = self.agent.submit_eval_job.call_args.args[0]
            self.assertEqual(retry["prompts"], cached["prompts"])
            self.assertEqual(retry["images"], [{**i, "retry_count": 1} for i in spec["images"]])
            self.assertEqual(draw.call_count, 2)

    def test_invalid_seeds_steps_and_selected_cache_do_not_dispatch(self):
        cases = [
            {"seed_mode": "fixed"}, {"seed_mode": "random", "seed": "1"}, {"seed": "1"},
            *({"seed_mode": "fixed", "seed": seed} for seed in ("-1", "1.0", "1e3", str(2**63), 42, True)),
            *({"inference_steps": n} for n in (0, 101, 1.5, True)),
            {"cfg_scale": 2}, {"val_cache_id": ""},
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.client.post(API, json={**self.body, **case}).status_code, 422)
        self.agent.submit_precache_job.assert_not_called()
        cid = self.cache(self.sid)["feature_cache"]["id"]
        request = {**self.body, "val_cache_id": cid}
        self.assertEqual(self.client.post(API, json=request).status_code, 409)
        self.complete_cache()
        other = self.repo.trainer_images.create({
            "backend_id": "diffsynth_studio", "image_ref": "test:v2", "image_digest": "sha256:def",
        })
        wrong = {**request, "trainer_image_id": other["id"]}
        self.assertEqual(self.client.post(API, json=wrong).status_code, 409)
        (self.root / "val-cache" / cid / ".verified").write_text("bad")
        self.assertEqual(self.client.post(API, json=request).status_code, 409)
        self.agent.submit_precache_job.assert_called_once()
        self.agent.submit_eval_job.assert_not_called()
        self.assertEqual(self.client.get(API).json()["total"], 0)

    def test_prompt_sharing_snapshots_and_recovery(self):
        self.assertEqual(self.cache(self.sid)["missing_count"], 2)
        self.cache(self.sid)
        self.agent.submit_precache_job.assert_called_once()
        first = self.complete_cache()
        self.assertTrue(self.cache(self.sid)["reused"])
        other = self.repo.val_prompt_sets.create("B", "", [item(seed=88), item(seed=99)])["id"]
        hit = self.cache(other)
        self.assertEqual((hit["reused_count"], hit["missing_count"]), (2, 0))
        second = self.complete_cache()
        key = first["prompts"][0]["encoding_key"]
        self.assertEqual([p["encoding_key"] for p in second["prompts"]], [key, key])
        self.repo.val_prompt_sets.update(
            self.sid, None, None, [item("乐队", 100), item(seed=77, label="新标签")]
        )
        changed = self.cache(self.sid)
        self.assertEqual(changed["missing_count"], 0)
        third = self.complete_cache()
        self.assertNotEqual(third["feature_cache_id"], first["feature_cache_id"])
        self.assertEqual(third["prompts"][1]["encoding_key"], key)
        row = self.db.execute("SELECT * FROM val_prompt_embeddings WHERE encoding_key=?", (key,)).fetchone()
        self.assertEqual(json.loads(row["first_prompt_json"])["seed"], LARGE_SEED)
        self.assertEqual(row["prompt_text"], "教室近景")
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM val_prompt_embeddings").fetchone()[0],
            2,
        )
        self.assertEqual(
            self.repo.feature_caches.get(first["feature_cache_id"])["prompts_snapshot"][0]["seed"],
            LARGE_SEED,
        )
        self.repo.val_prompt_sets.update(other, None, None, [item("新词"), item()])
        self.assertEqual(self.cache(other)["missing_count"], 1)
        self.complete_cache()
        (self.model / "files" / "processor" / "config.json").write_text("changed")
        self.assertEqual(self.cache(other)["missing_count"], 2)
        self.complete_cache()
        self.repo.initialize()
        self.assertEqual(self.repo.train_jobs.get("train_old")["spec"], {"legacy": True})
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_reuse_only_and_corruption(self):
        request = {"model_id": "m", "val_prompt_set_id": self.sid, "reuse_only": True}
        self.assertEqual(self.client.post(CACHE + "/val", json=request).status_code, 409)
        self.agent.submit_precache_job.assert_not_called()
        self.cache(self.sid)
        original = self.complete_cache()
        caches = self.client.get(CACHE, params={"cache_type": "val_prompt"}).json()["items"]
        self.assertEqual(caches[0]["prompts_snapshot"][0]["seed_text"], str(LARGE_SEED))
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("乐队", 42), item(seed=1)])
        r = self.client.post(CACHE + "/val", json=request)
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(r.json()["missing_count"], 0)
        updated = self.complete_cache()
        self.assertTrue(updated["reuse_only"])
        key = original["prompts"][0]["encoding_key"]
        self.assertEqual(updated["prompts"][1]["encoding_key"], key)
        self.assertTrue(self.client.post(CACHE + "/val", json=request).json()["reused"])
        file = next((self.root / "val-cache" / "_entries" / key[:2] / key).glob("*.pt"))
        file.write_bytes(b"x" * file.stat().st_size)
        self.assertEqual(self.client.post(CACHE + "/val", json=request).status_code, 409)
        self.assertEqual(self.agent.submit_precache_job.call_count, 2)
        self.assertEqual(self.cache(self.sid)["missing_count"], 1)
        self.complete_cache()
        self.assertTrue(self.cache(self.sid)["reused"])
        self.post_runs(weights=[0.2, 0.8])
        self.assertEqual(self.agent.submit_precache_job.call_count, 3)
        self.assertEqual(self.agent.submit_eval_job.call_count, 2)

    def test_bad_cache_receipt_and_failed_build(self):
        run = self.post_runs(weights=[1])[0]
        spec = self.agent.submit_precache_job.call_args.args[0]
        invalid = {
            "feature_cache_id": spec["feature_cache_id"],
            "cache_key": "other",
            "item_count": 2,
            "embeddings": [
                {"encoding_key": p["encoding_key"], "file_sha256": "a" * 64, "file_bytes": 64}
                for p in spec["prompts"]
            ],
        }
        r = self.event(spec["job_id"], 1, "feature_cache_ready", **invalid)
        self.assertEqual(r.status_code, 409, r.text)
        self.assertEqual(self.repo.feature_caches.get(run["val_cache_id"])["status"], "building")
        self.event(spec["job_id"], 2, "job_finished", status="failed")
        reconcile(self.repo, self.agent, self.settings)
        self.agent.submit_eval_job.assert_not_called()
        self.assertEqual(self.client.get(API + "/" + run["id"]).json()["run"]["status"], "failed")
        self.assertEqual(self.cache(self.sid)["missing_count"], 2)
        self.complete_cache()
        self.assertTrue(self.cache(self.sid)["reused"])

    def test_lifetime_and_callbacks(self):
        runs = self.post_runs()
        self.assertEqual([r["lora_weight"] for r in runs], [0, 0.75, 1])
        self.agent.submit_eval_job.assert_not_called()
        cache = runs[0]["val_cache_id"]
        self.assertEqual(self.client.delete(CACHE + "/" + cache).status_code, 409)
        self.assertEqual(self.client.delete("/api/training/jobs/train_old").status_code, 409)
        self.agent.delete_job.assert_not_called()
        self.agent.delete_cache.assert_not_called()
        self.assertTrue(self.weight.exists())
        self.assertEqual(
            self.client.post(API + "/" + runs[2]["id"] + "/cancel").json()["status"],
            "cancelled",
        )
        self.agent.cancel_job.assert_not_called()
        self.complete_cache()
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("之后修改")])
        reconcile(self.repo, self.agent, self.settings)
        self.assertEqual(self.agent.submit_eval_job.call_count, 2)
        for call in self.agent.submit_eval_job.call_args_list:
            spec = call.args[0]
            self.assertEqual(spec["prompts"][0]["seed"], LARGE_SEED)
            self.assertEqual(spec["prompts"][0]["text"], "教室近景")
            rid = spec["job_id"]
            folder = self.root / "lora-evals" / rid
            folder.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(folder / "prompt_00.png")
            self.assertEqual(self.client.delete(API + "/" + rid).status_code, 409)
            output = {"prompt_index": 0, "status": "succeeded", "image_relpath": "prompt_00.png"}
            self.assertEqual(
                self.event(rid, 1, "eval_sample", **{**output, "image_relpath": "../secret"}).status_code,
                409,
            )
            self.assertEqual(self.event(rid, 1, "eval_sample", **output).status_code, 200)
            self.assertTrue(self.event(rid, 1, "eval_sample", **output).json()["duplicate"])
            final = self.event(
                rid,
                3,
                "job_finished",
                status="partial",
                samples=[
                    output,
                    {"prompt_index": 1, "status": "failed", "error_detail": "error"},
                ],
            )
            self.assertEqual(final.status_code, 200, final.text)
            self.assertTrue(self.event(rid, 2, "stage_changed", to_stage="E_GENERATING").json()["duplicate"])
        rid = runs[0]["id"]
        detail = self.client.get(API + "/" + rid).json()
        sample = detail["samples"][0]
        self.assertEqual(sample["seed_text"], str(LARGE_SEED))
        self.assertEqual(detail["run"]["status"], "partial")
        self.assertEqual(detail["run"]["generated"], 1)
        endpoint = API + "/samples/" + sample["id"]
        self.assertEqual(
            self.client.patch(endpoint, json={"verdict": "pass", "review_note": "OK"}).status_code,
            200,
        )
        before = self.client.get(endpoint + "/image")
        self.assertEqual(before.status_code, 200)
        self.repo.lora_assets.update("lora_test", {"name": "Other", "version": "v2"})
        self.assertEqual(self.client.delete("/api/training/jobs/train_old").status_code, 200)
        self.assertFalse(self.weight.exists())
        self.assertEqual(self.client.delete(CACHE + "/" + cache).status_code, 200)
        with self.db:
            self.db.execute("DELETE FROM val_prompt_embeddings")
        self.assertTrue(self.repo.val_prompt_sets.delete(self.sid))
        self.assertEqual(before.content, self.client.get(endpoint + "/image").content)
        kept = self.client.get(API + "/" + rid).json()
        self.assertEqual(kept["run"]["asset_snapshot"]["version"], "v1")
        self.assertIsNone(kept["run"]["val_cache_id"])
        self.assertIsNone(kept["run"]["lora_asset_id"])
        self.assertEqual(kept["samples"][0]["prompt_text"], "教室近景")
        self.assertEqual(kept["samples"][0]["review_note"], "OK")
        self.assertEqual(self.client.get(API + "?asset_id=lora_test").json()["total"], 3)
        self.assertEqual(self.client.delete(API + "/" + rid).status_code, 200)
        self.assertEqual(self.client.get(endpoint + "/image").status_code, 404)
        self.assertFalse((self.root / "lora-evals" / rid).exists())
        self.assertTrue((self.root / "lora-evals" / runs[1]["id"] / "prompt_00.png").is_file())
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_legacy_snapshot_and_validation(self):
        for weights in ([1.1], [-0.2], [0, 0], []):
            self.assertEqual(
                self.client.post(API, json={**self.body, "weights": weights}).status_code,
                422,
            )
        self.repo.feature_caches.create(
            {
                "id": "vc_old",
                "cache_type": "val_prompt",
                "cache_key": "v1",
                "val_prompt_set_id": self.sid,
                "prompts_snapshot": [{"index": 0, "text": "old", "label": "", "seed": 22}],
                "model_id": "m",
                "backend_id": "diffsynth_studio",
                "mount_dir": "old",
                "status": "ready",
                "item_count": 1,
            }
        )
        self.repo.initialize()
        run = self.post_runs(val_cache_id="vc_old", weights=[0.9])[0]
        self.agent.submit_precache_job.assert_not_called()
        self.assertEqual(
            self.agent.submit_eval_job.call_args.args[0]["prompts"],
            [{"index": 0, "text": "old", "label": "", "seed": 22}],
        )
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {
            "seq": 7,
            "status": "succeeded",
            "samples": [{"prompt_index": 0, "status": "succeeded", "image_relpath": "prompt_00.png"}],
        }
        reconcile(self.repo, self.agent, self.settings)
        self.assertEqual(self.client.get(API + "/" + run["id"]).json()["run"]["status"], "succeeded")
        self.assertEqual(self.repo.feature_caches.get("vc_old")["cache_key"], "v1")
        self.assertEqual(self.repo.lora_samples.list("train_old"), [])
        self.post_runs(val_cache_id="vc_old", weights=[1], seed_mode="fixed", seed="0", inference_steps=100)
        override = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(override["prompts"][0]["seed"], 22)
        self.assertEqual(override["images"][0]["params"]["cache_seed"], "22")
        self.assertEqual(override["images"][0]["params"]["seed"], "0")
