"""Validation aspect ratios survive editing, cache reuse and frozen generation plans."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

from server.app.migrations import eval_batch_v1, run_migrations
from server.app.services import generated_images
from server.app.services.generation_sizes import resolve_sizes, task_size
from server.app.services.training import TrainingService
from server.app.services.training_profiles import LEGACY
from server.app.services.val_prompt_sets import val_prompt_revision
from server.tests.test_evaluations import API, CACHE, EvaluationFixture, item
from server.tests.test_generation_rounds import REQUEST
from server.tests.test_val_prompt_items import SETS


def dimensions(spec):
    return [(row["params"]["width"], row["params"]["height"]) for row in spec["images"]]


class GenerationSizeTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True, "supports_prompt_sizes": True}

    def mixed(self):
        rows = [item("教室"), {**item("街景"), "aspect_ratio": "9:16"}, {**item("天空"), "aspect_ratio": "1:1"}]
        created = self.client.post(SETS, json={"name": "画幅", "items": rows})
        self.assertEqual(created.status_code, 201, created.text)
        self.sid = self.body["val_prompt_set_id"] = created.json()["id"]
        self.cache(self.sid)
        return self.complete_cache()["feature_cache_id"]

    def test_rounding_and_legacy_width_height(self):
        for tier, size, wide in [
            ("720p", (960, 704), (1280, 704)),
            ("1080p", (1440, 1088), (1920, 1088)),
            ("4k", (2880, 2144), (3840, 2144)),
        ]:
            self.assertEqual(task_size(tier, LEGACY), size)
            portrait = [{"aspect_ratio": "9:16", "index": 0}]
            self.assertEqual(resolve_sizes(portrait, *size, tier, 32, limit=4096), (*reversed(wide), {}))
        explicit = resolve_sizes([{"index": 0}], 768, 512, None, 32, limit=4096, explicit_size=True)
        self.assertEqual(explicit, (768, 512, {}))
        self.assertEqual(resolve_sizes([{"index": 0, "aspect_ratio": "auto"}], 1920, 1088, None, 32, limit=4096), (1440, 1088, {}))
        self.assertEqual(resolve_sizes([{"index": 0, "aspect_ratio": "4:3"}], 768, 512, None, 32, limit=4096),
                         (672, 512, {}))

    def test_unconfigured_new_prompts_default_to_four_three(self):
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        self.post_runs(val_cache_id=cid, weights=[0])
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(dimensions(spec), [(1440, 1088)] * 2)
        self.post_runs(val_cache_id=cid, weights=[0], width=1024, height=768)
        self.assertEqual(dimensions(self.agent.submit_eval_job.call_args.args[0]), [(1024, 768)] * 2)
        response = self.client.post("/api/training/jobs", json={
            "display_name": "默认比例", "train_cache_id": "fc_old", "val_cache_id": cid, "target_nodes": ["spark-0"],
        })
        self.assertEqual(response.status_code, 202, response.text)
        cfg = self.agent.submit_train_job.call_args.args[0]["validation"]
        self.assertEqual((cfg["width"], cfg["height"]), (1440, 1088))
        self.assertNotIn("prompt_sizes", cfg)

    def test_upgrade_marks_only_existing_t2i_rows_as_wide_and_leaves_snapshots_unchanged(self):
        self.repo.val_prompt_sets.update(self.sid, None, None, [
            {**row, "aspect_ratio": "16:9"} for row in self.repo.val_prompt_sets.get(self.sid)["items"]
        ])
        self.cache(self.sid)
        cid = self.complete_cache()["feature_cache_id"]
        snapshot = self.repo.feature_caches.get(cid)["prompts_snapshot"]
        for prompt in snapshot:
            prompt.pop("aspect_ratio")
        with self.db:
            self.db.execute("UPDATE feature_caches SET prompts_snapshot_json=? WHERE id=?", (json.dumps(snapshot), cid))
        cache = self.client.get(CACHE, params={"cache_type": "val_prompt"}).json()["items"][0]
        self.assertEqual([row["aspect_ratio"] for row in cache["prompts_snapshot"]], ["16:9", "16:9"])
        self.post_runs(val_cache_id=cid, resolution_tier="1080p", weights=[0.75])
        self.assertEqual(dimensions(self.agent.submit_eval_job.call_args.args[0]), [(1920, 1088)] * 2)
        # Rebuilding the same migrated set must retain the pinned manifest.
        self.assertEqual(self.cache(self.sid)["feature_cache"]["id"], cid)
        original = self.repo.val_prompt_sets.get(self.sid)
        for row in original["items"]:
            del row["aspect_ratio"]
        for numbered in (True, False):
            path = self.settings.db_path.with_name(f"ratio_{numbered}.sqlite3")
            with closing(sqlite3.connect(path)) as db:
                self.db.backup(db)
                db.executescript("""
                    DROP TRIGGER pc_input;
                    ALTER TABLE val_prompt_items DROP COLUMN aspect_ratio;
                    DELETE FROM schema_migration WHERE name='0025_validation_aspect_ratio';
                """)
                eval_batch_v1.install_guards(db)
                self.assertNotIn("$.prompt_sizes", db.execute("SELECT sql FROM sqlite_master WHERE name='pc_input'").fetchone()[0])
            repo = TrainingService(path)
            for attempt in range(2):
                if numbered:
                    run_migrations(path)
                else:
                    repo.initialize()
                with closing(sqlite3.connect(path)) as db:
                    guard = db.execute("SELECT sql FROM sqlite_master WHERE name='pc_input'").fetchone()[0]
                    self.assertIn("$.prompt_sizes", guard)
                updated = repo.val_prompt_sets.get(self.sid)
                self.assertTrue(all(i["aspect_ratio"] == "16:9" for i in updated["items"]))
                self.assertNotEqual(val_prompt_revision(updated), val_prompt_revision(original))
                for row in updated["items"]:
                    del row["aspect_ratio"]
                self.assertEqual(updated, original)
                self.assertEqual(repo.feature_caches.get(cid)["prompts_snapshot"], snapshot)
                if not attempt:
                    later = repo.val_prompt_sets.create("迁移后新建", "", [item()])["id"]
                self.assertEqual(repo.val_prompt_sets.get(later)["items"][0]["aspect_ratio"], "auto")

    def test_ratio_only_edit_reuses_encoding_and_old_cache_remains_literal(self):
        self.cache(self.sid)
        old = self.complete_cache()
        group = self.client.get(SETS).json()["items"][0]
        row = group["items"][1]
        url = f"{SETS}/{self.sid}"
        for invalid in ["2:0", "square", "1:1:1", None]:
            self.assertEqual(self.client.patch(url + "/items", json={"items": [
                {"id": row["id"], "aspect_ratio": invalid},
            ]}).status_code, 422)
        updated = self.client.patch(url + "/items", json={
            "revision": group["revision"], "items": [{"id": row["id"], "aspect_ratio": "3:4"}],
        })
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertNotEqual(group["revision"], updated.json()["revision"])
        self.assertEqual(updated.json()["items"][1]["aspect_ratio"], "3:4")
        reuse = self.client.post(CACHE + "/val", json={"val_prompt_set_id": self.sid, "model_id": "m", "reuse_only": True})
        self.assertEqual(reuse.status_code, 202, reuse.text)
        new = self.complete_cache()
        self.assertNotEqual(old["feature_cache_id"], new["feature_cache_id"])
        self.assertEqual(old["prompts"], new["prompts"])
        self.post_runs(val_cache_id=old["feature_cache_id"], resolution_tier="1080p", weights=[0.5])
        submitted = self.agent.submit_eval_job.call_args.args[0]
        self.assertNotIn("prompt_sizes", submitted)
        self.assertEqual(dimensions(submitted), [(1440, 1088)] * 2)
        legacy = self.client.put(url, json={"name": "更名", "items": [item("乐队", 7), item(seed=2**63 - 1)]})
        self.assertEqual(legacy.json()["items"][0]["aspect_ratio"], "3:4")

    def test_evaluation_and_batch_freeze_sizes_by_cached_prompt_not_current_set(self):
        cache = self.mixed()
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("全新的一条")])
        run, = self.post_runs(val_cache_id=cache, resolution_tier="4k", weights=[0.75])
        spec = self.agent.submit_eval_job.call_args.args[0]
        expected = [(2880, 2144), (2144, 3840), (2144, 2144)]
        self.assertEqual(dimensions(spec), expected)
        self.assertEqual(spec["prompt_sizes"], {"1": (2144, 3840), "2": (2144, 2144)})
        samples = self.client.get(f"{API}/{run['id']}").json()["samples"]
        self.assertEqual([(s["width"], s["height"]) for s in samples], expected)
        self.assertEqual(samples[1]["aspect_ratio"], "9:16")
        self.post_runs(type="batch", group_type="DPO", val_cache_id=cache, images_per_prompt=3,
                       resolution_tier="720p", seed_mode="random", weights=[1])
        batch = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(dimensions(batch), [(960, 704)] * 3 + [(704, 1280)] * 3 + [(704, 704)] * 3)
        self.assertEqual(batch["prompt_sizes"], {"1": (704, 1280), "2": (704, 704)})

    def test_candidate_guard_rejects_a_different_prompts_size(self):
        cache = self.mixed()
        create = generated_images.create_validation_image

        def wrong_size(db, model_id, cache_id, key, checkpoint, params, **kwargs):
            if params["source"]["prompt_index"] == 1:
                params.update(width=1440, height=1088)
            return create(db, model_id, cache_id, key, checkpoint, params, **kwargs)

        with (
            patch.object(generated_images, "create_validation_image", side_effect=wrong_size),
            self.assertRaisesRegex(sqlite3.IntegrityError, "candidate input"),
        ):
            self.post_runs(type="batch", group_type="DPO", val_cache_id=cache, images_per_prompt=2,
                           resolution_tier="1080p", seed_mode="random", weights=[1])
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_candidates").fetchone()[0], 0)

    def test_single_node_validation_history_uses_the_requested_dimensions(self):
        cache = self.mixed()
        response = self.client.post("/api/training/jobs", json={
            "display_name": "单节点", "train_cache_id": "fc_old", "val_cache_id": cache, "target_nodes": ["spark-0"],
            "validation": {"enabled": True, "resolution_tier": "720p"},
        })
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()["id"]
        images = [{
            "image_path": str(self.root / "jobs" / job / "samples/step_000000/prompt_01.png"),
            "prompt_index": 1, "prompt_text": "街景", "seed": 42, "width": 704, "height": 1280,
        }]
        self.event(job, 1, "validation_samples", step=0, images=images, created_at="now").raise_for_status()
        saved = self.db.execute("SELECT params_json FROM generated_images WHERE origin='train_sample'").fetchone()
        params = json.loads(saved[0])
        self.assertEqual((params["width"], params["height"]), (704, 1280))

    def test_training_validation_and_compatibility_checks(self):
        cache = self.mixed()
        url = "/api/training/jobs"
        body = {"display_name": "多比例", "train_cache_id": "fc_old", "val_cache_id": cache,
                "validation": {"enabled": True, "resolution_tier": "1080p", "parallel_generation": True}}
        for bad in [{"resolution_tier": "2k"}, {"prompt_sizes": {"0": [1024, 1024]}}]:
            r = self.client.post(url, json={**body, "validation": {**body["validation"], **bad}})
            self.assertEqual(r.status_code, 422, r.text)
        self.agent.get_cluster_status.return_value = {}
        self.assertEqual(self.client.post(url, json=body).status_code, 409)
        self.agent.submit_train_job.assert_not_called()
        self.agent.get_cluster_status.return_value = {"supports_prompt_sizes": True}
        r = self.client.post(url, json=body)
        self.assertEqual(r.status_code, 202, r.text)
        job = r.json()["id"]
        token = job + ":r0"
        cfg = self.agent.submit_train_job.call_args.args[0]["validation"]
        self.assertNotIn("resolution_tier", cfg)
        self.assertEqual(json.loads(json.dumps(cfg["prompt_sizes"])), {"1": [1088, 1920], "2": [1088, 1088]})
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("后来修改了")])
        plan = self.client.post(REQUEST, headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token},
                                json={"job_id": job, "run_token": token, "step": 0, "request_id": token + ":s0",
                                      "total_steps": 74, "reason": "initial"})
        self.assertEqual(plan.status_code, 200, plan.text)
        self.assertEqual(dimensions(plan.json()), [(1440, 1088), (1088, 1920), (1088, 1088)])
