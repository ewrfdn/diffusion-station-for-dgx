"""A one-image batch retains its DPO identity and can be paired with a scored repair."""

import json
import sqlite3
import time
from contextlib import closing
from unittest.mock import patch

from server.app.llm.prompts.preference_review import build_prompt
from server.app.migrations import run_migrations
from server.app.migrations.eval_batch_v1 import single_image
from server.app.schemas.llm import ConfiguredModel
from server.app.services.training import TrainingService
from server.tests.test_evaluations import API, LARGE_SEED, item
from server.tests.test_preference_repairs import image_bytes
from server.tests.test_preference_templates import reply
from server.tests.test_preferences import GROUPS, PreferenceFixture, scored_reply


def _restore_minimum_two(db):
    """Restore the old CHECK and trigger in a disposable copy of a populated workbench."""
    table = db.execute("SELECT sql FROM sqlite_master WHERE name='preference_groups'").fetchone()[0]
    guard = db.execute("SELECT sql FROM sqlite_master WHERE name='eval_type_check'").fetchone()[0]
    objects = db.execute("""
        SELECT sql FROM sqlite_master WHERE tbl_name='preference_groups'
        AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY rowid
    """).fetchall()
    db.execute("PRAGMA foreign_keys=OFF")
    db.execute("PRAGMA legacy_alter_table=ON")
    with db:
        db.execute("BEGIN")
        db.execute("ALTER TABLE preference_groups RENAME TO fixture_groups")
        db.execute(table.replace("item_count>=1", "item_count>=2"))
        db.execute("INSERT INTO preference_groups SELECT * FROM fixture_groups")
        db.execute("DROP TABLE fixture_groups")
        for (sql,) in objects:
            db.execute(sql)
        db.execute("DROP TRIGGER eval_type_check")
        db.execute(guard.replace(" NOT BETWEEN 1 AND 32", "<2"))
        db.execute("DELETE FROM schema_migration WHERE name='0018_single_image_dpo'")
    db.execute("PRAGMA legacy_alter_table=OFF")
    db.execute("PRAGMA foreign_keys=ON")


def _snapshot(db):
    return {name: db.execute(f"SELECT rowid,* FROM {name} ORDER BY rowid").fetchall() for name in (
        "preference_groups", "preference_candidates", "preference_repairs", "preference_annotations",
        "generated_images", "generation_round_items",
    )}


class SingleImageDpoTest(PreferenceFixture):
    def _repair(self):
        source = self.candidates(self.p)["items"][0]
        response = self.client.post(self.url + "/repairs", data={
            "source_candidate_id": source["id"], "prompt_item_id": self.p,
            "score": "95", "request_id": "repair", "expected_revision": "0",
        }, files={"file": ("repair.png", image_bytes(), "image/png")})
        self.assertEqual(response.status_code, 201, response.text)
        return source["id"]

    def test_single_prompt_single_original_can_be_manually_scored_and_repaired(self):
        sid = self.repo.val_prompt_sets.create("One", "", [item("single")])["id"]
        self.cache(sid)
        cid = self.complete_cache()["feature_cache_id"]
        run, = self.post_runs(val_prompt_set_id=sid, val_cache_id=cid, images_per_prompt=1)
        self.rid = run["id"]
        self.url = GROUPS + "/" + run["group_id"]
        self.spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual((self.spec["type"], self.spec["images_per_prompt"], len(self.spec["images"])), ("batch", 1, 1))
        group = self.client.get(self.url).json()
        self.assertEqual(group["item_count"], 1)
        prompt, = group["params"]["prompts"]
        self.p = prompt["prompt_item_id"]
        self.assertEqual(prompt["seeds"], [self.spec["images"][0]["params"]["seed"]])
        self.publish(0)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        original = self._repair()
        self.assertEqual(self.client.get(self.url).json()["pair_count"], 0)
        self.client.post(self.url + "/scores", json={
            "request_id": "original", "prompt_item_id": self.p, "expected_revision": 1,
            "scores": [{"candidate_id": original, "score": 50}],
        }).raise_for_status()
        self.assertEqual(self.client.get(self.url).json()["pair_count"], 1)
        self.assertEqual([c["score"] for c in self.candidates(self.p)["items"]], [50, 95])
        self.assertEqual(self.db.execute("SELECT count(*) FROM generation_round_items").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_eval_samples").fetchone()[0], 0)

    def test_fixed_seed_is_shared_across_prompts_and_weights_and_frozen_on_retry(self):
        fixed = str(2**63 - 1)
        runs = self.batch(images_per_prompt=1, seed_mode="fixed", seed=fixed, weights=[0.5, 1])
        self.assertEqual(len(runs), 2)
        for invocation in self.agent.submit_eval_job.call_args_list:
            spec = invocation.args[0]
            self.assertEqual([p["seed"] for p in spec["prompts"]], [LARGE_SEED, 7])
            self.assertEqual([i["params"]["seed"] for i in spec["images"]], [fixed, fixed])
            self.assertEqual([i["params"]["cache_seed"] for i in spec["images"]], [str(LARGE_SEED), "7"])
        self.assertEqual([p["seeds"] for p in self.group["params"]["prompts"]], [[fixed], [fixed]])
        self.assertEqual(self.group["params"]["request"]["seed"], fixed)
        self.assertEqual(self.group["params"]["run"]["runtime"]["seed"], fixed)
        self.assertTrue(all(r["seed"] == fixed and r["seed_mode"] == "fixed"
                            for r in self.client.get(GROUPS).json()["items"]))
        self.publish(0)
        self.publish(1, failed=True)
        self.event(self.rid, 1, "job_finished", status="failed").raise_for_status()
        self.agent.submit_eval_job.side_effect = lambda spec: {"status": "queued", "run_token": self.rid + ":r1"}
        response = self.client.post(f"{API}/{self.rid}/retry")
        self.assertEqual(response.status_code, 202, response.text)
        resent = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(resent["images"], [{**self.spec["images"][1], "retry_count": 1}])
        self.assertEqual(resent["retry_indices"], [1])

    def test_fixed_zero_allows_an_original_and_a_teacher_repair(self):
        self.batch(images_per_prompt=1, seed_mode="fixed", seed="000")
        self.assertEqual(self.run["runtime"]["seed"], "0")
        self.publish(0)
        self.publish(1)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        original = self._repair()
        rows = self.candidates(self.p)["items"]
        self.assertEqual([row["seed_text"] for row in rows], ["0", None])
        self.assertEqual(rows[1]["source_candidate_id"], original)

    def test_fixed_seed_errors_do_not_create_groups_or_jobs(self):
        body = {**self.body, "images_per_prompt": 1, "seed_mode": "fixed", "seed": "42"}
        for bad in ({"images_per_prompt": 2}, {"seed_mode": "cached"}, {"seed_mode": "random"},
                    {"group_type": None}, *({"seed": value} for value in (None, "", "-1", "1.5", 42, str(2**63)))):
            with self.subTest(bad=bad):
                response = self.client.post(API, json={**body, **bad})
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.client.get(GROUPS).json()["total"], 0)
        self.agent.submit_eval_job.assert_not_called()

    def test_one_image_judge_and_batch_use_original_only(self):
        self.batch(images_per_prompt=1)
        self.publish(0)
        self.publish(1)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        original = self._repair()
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", return_value=reply(scored_reply(42))) as send,
        ):
            response = self.client.post(self.url + "/model-review", json={
                "prompt_item_id": self.p, "expected_revision": 1, "model_id": 7,
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["validate_json"]["display_order"], [original])
            jobs = self.url + "/review-tasks"
            preview = self.client.post(jobs + "/preview", json={"model_id": 7}).json()
            self.assertEqual((preview["eligible"], preview["image_count"]), (1, 1))
            self.client.post(jobs, json={"model_id": 7, "preview_token": preview["preview_token"]}).raise_for_status()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                task, = self.client.get(jobs).json()["items"]
                if task["status"] not in ("pending", "running"):
                    break
                time.sleep(0.02)
            self.assertEqual(task["status"], "succeeded", task)
            self.assertEqual(send.call_count, 2)
            for call in send.call_args_list:
                system, user = call.kwargs["json"]["messages"]
                bounds = json.loads(system["content"].splitlines()[1])["$defs"]["ScoredVote"]["properties"]["scores"]
                self.assertEqual((bounds["minItems"], bounds["maxItems"]), (1, 1))
                self.assertEqual(len(user["content"]), 2)
        self.assertEqual([c["score"] for c in self.candidates(self.p)["items"]], [42, 95])
        self.assertEqual(self.candidates(self.q)["items"][0]["score"], 42)
        self.assertEqual(self.client.get(self.url).json()["pair_count"], 1)
        self.assertEqual(build_prompt(count=4, prompt="").template_sha256,
                         "2512c2ac50b3af85435e8fb3f210033f57aae622a9fbcaac8089478462a5faac")

    def test_numbered_and_direct_upgrade_preserve_groups_and_dependents(self):
        self.batch()
        self.publish(0)
        self.publish(1)
        self._repair()
        for mode in ("numbered", "direct"):
            path = self.root / f"{mode}.sqlite3"
            with self.subTest(mode=mode), closing(sqlite3.connect(path)) as db:
                self.db.backup(db)
                _restore_minimum_two(db)
                self.assertTrue(single_image.needs_rebuild(db))
                before = _snapshot(db)
                self.assertTrue(all(before.values()))
                if mode == "numbered":
                    # Simulate a late failure after the table swap, then retry.
                    db.execute("PRAGMA foreign_keys=OFF")
                    with db:
                        db.execute("CREATE TABLE orphan(group_id TEXT REFERENCES preference_groups(id))")
                        db.execute("INSERT INTO orphan VALUES ('missing')")
                    db.execute("PRAGMA foreign_keys=ON")
                    with self.assertRaisesRegex(ValueError, "Foreign key failure"):
                        run_migrations(path)
                    self.assertTrue(single_image.needs_rebuild(db))
                    self.assertEqual(_snapshot(db), before)
                    db.execute("DROP TABLE orphan")
                for _ in range(2):
                    if mode == "numbered":
                        run_migrations(path)
                    else:
                        TrainingService(path).initialize()
                    self.assertFalse(single_image.needs_rebuild(db))
                    self.assertEqual(_snapshot(db), before)
                    self.assertTrue(db.execute("SELECT * FROM preference_group_progress").fetchall())
                    guard = db.execute("SELECT sql FROM sqlite_master WHERE name='eval_type_check'").fetchone()[0]
                    self.assertIn("NOT BETWEEN 1 AND 32", guard)
                    self.assertIsNone(db.execute("PRAGMA foreign_key_check").fetchone())
                    self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
