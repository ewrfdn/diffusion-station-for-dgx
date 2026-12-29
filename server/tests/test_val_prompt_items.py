"""Validation prompt edits and DPO dispatch through HTTP, using a temporary DB and a mock agent."""

import json
import sqlite3
from contextlib import closing

from server.app.migrations import run_migrations
from server.app.services.prompt_cache import selected_manifest_config
from server.app.services.training import TrainingService
from server.app.services.training_profiles import LEGACY
from server.app.services.val_prompt_sets import val_prompt_revision
from server.tests.test_evaluations import LARGE_SEED, EvaluationFixture, item

SETS = "/api/training/val-prompt-sets"


class ValPromptItemsTest(EvaluationFixture):
    def listing(self):
        response = self.client.get(SETS)
        self.assertEqual(response.status_code, 200, response.text)
        return {group["id"]: group for group in response.json()["items"]}

    def create_set(self, count):
        rows = [item(f"雨后街道 {i}", seed=i, label=f"街景 {i}") for i in range(count)]
        response = self.client.post(SETS, json={"name": f"街景 {count}", "items": rows})
        self.assertEqual(response.status_code, 201, response.text)
        return self.listing()[response.json()["id"]]

    def patch_items(self, group, items, *, check_revision=True):
        payload = {"items": items}
        if check_revision:
            payload["revision"] = group["revision"]
        response = self.client.patch(f"{SETS}/{group['id']}/items", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertNotEqual(result["revision"], group["revision"])
        self.assertEqual(result, self.listing()[group["id"]])
        return result

    def test_mixed_edits_keep_ids_order_and_omitted_fields(self):
        group = self.listing()[self.sid]
        self.assertRegex(group["revision"], r"^[0-9a-f]{64}$")
        first, second = group["items"]
        updated = self.patch_items(group, [
            {"prompt_text": "新场景"},
            {"id": first["id"], "label": "新标签"},
            {"prompt_text": "另一场景", "label": "侧面", "seed": 0},
        ])
        rows = updated["items"]
        self.assertEqual(len({r["id"] for r in rows}), 4)
        self.assertEqual([r["id"] for r in rows[:2]], [first["id"], second["id"]])
        self.assertEqual(rows[1], second)
        self.assertEqual(
            [(r["label"], r["prompt_text"], r["seed_text"]) for r in rows],
            [("新标签", first["prompt_text"], str(LARGE_SEED)),
             (second["label"], second["prompt_text"], "7"),
             ("", "新场景", "42"), ("侧面", "另一场景", "0")],
        )
        edited = self.patch_items(updated, [
            {"id": rows[3]["id"], "seed": str(LARGE_SEED)},
            {"id": second["id"], "prompt_text": "排练室"},
        ], check_revision=False)["items"]
        self.assertEqual([r["id"] for r in edited], [r["id"] for r in rows])
        self.assertEqual((edited[1]["prompt_text"], edited[1]["seed_text"]), ("排练室", "7"))
        self.assertEqual((edited[3]["label"], edited[3]["seed_text"]), ("侧面", str(LARGE_SEED)))
        self.agent.submit_precache_job.assert_not_called()
        self.agent.submit_eval_job.assert_not_called()

    def test_trigger_flags_follow_items_through_patch_and_legacy_replace(self):
        rows = [{**item("雨后"), "use_trigger": True}, item("旧触发词，公园")]
        response = self.client.post(SETS, json={"name": "触发词", "items": rows})
        self.assertEqual(response.status_code, 201, response.text)
        group = response.json()
        first, second = group["items"]
        self.assertIs(first["use_trigger"], True)
        self.assertIs(second["use_trigger"], False)
        updated = self.patch_items(group, [
            {"id": first["id"], "label": "清晨"}, {"id": second["id"], "use_trigger": True},
            {"prompt_text": "新增"}, {"prompt_text": "湖面", "use_trigger": True},
        ])
        self.assertEqual([r["use_trigger"] for r in updated["items"]], [True, True, False, True])
        updated = self.patch_items(updated, [{"id": second["id"], "use_trigger": False}])
        self.assertEqual(updated["items"][1]["prompt_text"], rows[1]["prompt_text"])
        legacy = [item("湖面"), item("雨后"), rows[1], item("新增"), item("更多")]
        response = self.client.put(f"{SETS}/{group['id']}", json={"name": "重排", "items": legacy})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([r["use_trigger"] for r in response.json()["items"]], [True, True, False, False, False])
        legacy[0]["use_trigger"] = False
        legacy[1]["prompt_text"] = "傍晚"
        response = self.client.put(f"{SETS}/{group['id']}", json={"name": "修订", "items": legacy})
        self.assertEqual([r["use_trigger"] for r in response.json()["items"]], [False, True, False, False, False])
        self.agent.submit_precache_job.assert_not_called()

    def test_trigger_upgrade_preserves_literal_rows_revisions_and_legacy_cache(self):
        self.repo.val_prompt_sets.update(self.sid, None, None, [
            {**row, "aspect_ratio": "16:9"} for row in self.repo.val_prompt_sets.get(self.sid)["items"]
        ])
        self.cache(self.sid)
        manifest = self.complete_cache()
        cache_id = manifest["feature_cache_id"]
        self.post_runs(weights=[1], val_cache_id=cache_id)
        literal = [{k: row[k] for k in ("index", "label", "text", "seed")} for row in manifest["prompts"]]
        self.repo.feature_caches.create({
            "id": "vc_old", "cache_type": "val_prompt", "cache_key": "old", "val_prompt_set_id": self.sid,
            "prompts_snapshot": [{"text": "旧词，近景"}], "model_id": "m", "backend_id": "test", "mount_dir": "old",
        })
        before = self.repo.val_prompt_sets.get(self.sid)
        for row in before["items"]:
            row.pop("use_trigger")
        for mode in ("numbered", "direct"):
            path = self.settings.db_path.with_name(f"{mode}.sqlite3")
            with closing(sqlite3.connect(path)) as db:
                self.db.backup(db)
                db.execute("UPDATE feature_caches SET prompts_snapshot_json=? WHERE id=?",
                           (json.dumps(literal, ensure_ascii=False), cache_id))
                db.executescript("""
                    DROP TRIGGER lora_eval_samples_keep_source;
                    ALTER TABLE val_prompt_items DROP COLUMN use_trigger;
                    ALTER TABLE feature_caches DROP COLUMN trigger_word;
                    ALTER TABLE lora_eval_samples DROP COLUMN prompt_source_json;
                    DELETE FROM schema_migration WHERE name IN (
                        '0018_single_image_dpo', '0019_preference_version_groups', '0021_validation_triggers'
                    );
                """)
                snapshot = db.execute("SELECT prompts_snapshot_json FROM feature_caches WHERE id='vc_old'").fetchone()
                samples = db.execute("SELECT id, prompt_text, seed FROM lora_eval_samples ORDER BY id").fetchall()
                self.assertEqual(len(samples), 2)
            repo = TrainingService(path)
            for _ in range(2):
                if mode == "numbered":
                    run_migrations(path)
                else:
                    repo.initialize()
                with closing(sqlite3.connect(path)) as db:
                    # The numbered migration must protect provenance even before service startup.
                    self.assertEqual(db.execute(
                        "SELECT id, prompt_text, seed, prompt_source_json FROM lora_eval_samples ORDER BY id"
                    ).fetchall(), [(*row, None) for row in samples])
                    with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable evaluation source"):
                        db.execute("UPDATE lora_eval_samples SET prompt_source_json='{}'")
                current = repo.val_prompt_sets.get(self.sid)
                self.assertEqual(val_prompt_revision(current), val_prompt_revision(before))
                self.assertTrue(all(row["use_trigger"] is False for row in current["items"]))
                cache = repo.feature_caches.get(cache_id)
                self.assertEqual(cache["prompts_snapshot"], literal)
                self.assertIsNone(cache["trigger_word"])
                encoder = selected_manifest_config(
                    self.settings, cache, repo.local_models.get("m"),
                    repo.trainer_images.get_default("diffsynth_studio"), LEGACY,
                )
                self.assertEqual(encoder, manifest["encoder_config"])
                with closing(sqlite3.connect(path)) as db:
                    cached = db.execute(
                        "SELECT prompts_snapshot_json, trigger_word FROM feature_caches WHERE id='vc_old'"
                    ).fetchone()
                    self.assertEqual(cached, (*snapshot, None))
                    self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                    with self.assertRaises(sqlite3.IntegrityError):
                        db.execute("UPDATE val_prompt_items SET use_trigger=2")

    def test_invalid_batch_leaves_both_sets_unchanged(self):
        other = self.create_set(1)
        before = self.listing()
        first, second = before[self.sid]["items"]
        edit = {"id": first["id"], "label": "不要保存"}
        append = {"prompt_text": "不要追加"}
        invalid = [
            {}, {"label": "缺少正文"}, {"prompt_text": ""}, {"prompt_text": " \n\t "},
            {"id": second["id"]}, {"id": "", **append}, {"id": "  ", **append}, {"id": None, **append},
            {"id": first["id"], "seed": 3}, {"id": other["items"][0]["id"], "seed": 4},
            {"id": second["id"], "prompt_text": "   "},
            *({"id": second["id"], field: None} for field in ("prompt_text", "label", "seed")),
            *({"id": second["id"], "seed": bad} for bad in (-1, str(2**63), "1.5", True)),
            *({"id": second["id"], "use_trigger": bad} for bad in (None, 1, "true")),
        ]
        for items in ([], None, *([edit, append, bad] for bad in invalid)):
            with self.subTest(items=items):
                response = self.client.patch(f"{SETS}/{self.sid}/items", json={"items": items})
                self.assertIn(response.status_code, range(400, 500), response.text)
                self.assertEqual(self.listing(), before)

    def test_stale_revision_does_not_change_the_newer_set(self):
        group = self.listing()[self.sid]
        latest = self.patch_items(group, [{"prompt_text": "已保存"}])
        for revision in (group["revision"], "a" * 63, "z" * 64):
            with self.subTest(revision=revision):
                response = self.client.patch(f"{SETS}/{self.sid}/items", json={
                    "revision": revision,
                    "items": [{"id": group["items"][0]["id"], "seed": 0}, {"prompt_text": "过期追加"}],
                })
                if revision == group["revision"]:
                    self.assertEqual(response.status_code, 409, response.text)
                else:
                    self.assertIn(response.status_code, range(400, 500), response.text)
                self.assertEqual(self.listing()[self.sid], latest)

    def test_full_set_accepts_edits_but_rejects_overflow_atomically(self):
        response = self.client.post(SETS, json={"name": "超限集合", "items": [item()] * 4097})
        self.assertIn(response.status_code, range(400, 500), response.text)
        group = self.create_set(4095)
        group = self.patch_items(group, [{"prompt_text": "最后一条"}])
        self.assertEqual(len(group["items"]), 4096)
        last = group["items"][-1]["id"]
        latest = self.patch_items(group, [{"id": last, "seed": 0}])
        self.assertEqual(latest["items"][-1]["seed_text"], "0")
        response = self.client.patch(f"{SETS}/{group['id']}/items", json={
            "revision": latest["revision"],
            "items": [{"id": last, "seed": 1}, {"prompt_text": "超出上限"}],
        })
        self.assertIn(response.status_code, range(400, 500), response.text)
        self.assertEqual(self.listing()[group["id"]], latest)

    def test_one_set_dispatches_600_prompts_in_one_dpo_run(self):
        group = self.create_set(600)
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        self.cache(group["id"])
        cached = self.complete_cache()
        self.agent.submit_precache_job.assert_called_once()
        self.assertEqual(len(cached["prompts"]), 600)
        run, = self.post_runs(
            type="batch", group_type="DPO", images_per_prompt=4, seed_mode="random",
            val_prompt_set_id=group["id"], val_cache_id=cached["feature_cache_id"], weights=[0.75],
        )
        self.agent.submit_eval_job.assert_called_once()
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(spec["prompts"], cached["prompts"])
        self.assertEqual((run["total"], len(spec["images"])), (2400, 2400))
        self.assertEqual(len({i["generated_image_id"] for i in spec["images"]}), 2400)
        for slot, image in enumerate(spec["images"]):
            index, ordinal = divmod(slot, 4)
            source = image["params"]["source"]
            self.assertEqual(image["prompt_index"], slot)
            self.assertEqual((source["prompt_index"], source["ordinal"]), (index, ordinal))
            self.assertEqual(source["group_id"], run["group_id"])
            self.assertEqual(source["prompt_item_id"], group["items"][index]["id"])
            self.assertEqual(image["params"]["positive_prompt"], group["items"][index]["prompt_text"])
