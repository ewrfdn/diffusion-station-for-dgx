"""Render reusable validation cases in a temporary database and check the real v2 Agent contract."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from server.app.services.evaluations import reconcile
from server.tests.test_evaluations import (
    API,
    CACHE,
    LARGE_SEED,
    EvaluationFixture,
    item,
)
from server.tests.test_shared_images import png
from server.tests.test_validation_archive import API as SETS
from server.tests.test_validation_archive import case, package


def triggered(text="教室近景"):
    return {**item(text, seed=LARGE_SEED), "use_trigger": True}


class TriggerCacheTests(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {
            "supports_batch_evaluation": True, "supports_base_evaluation": True, "supports_image_validation": True,
        }
        self.repo.lora_assets.update("lora_test", {"trigger_word": "ink"})
        self.group = self.repo.val_prompt_sets.update(self.sid, None, None, [triggered(), item("固定样本")])
        self.manual = {"model_id": "m", "val_prompt_set_id": self.sid}

    def build(self, trigger, **kw):
        result = self.client.post(CACHE + "/val", json={**self.manual, "trigger_word": trigger, **kw})
        self.assertEqual(result.status_code, 202, result.text)
        return result.json()

    def complete_cache(self):
        spec = super().complete_cache()
        src = Path(__file__).resolve().parents[2] / "train-agent/src"
        with patch.object(sys, "path", [str(src), *sys.path]):
            from train_agent.models import PrecacheJobSpec
            from train_agent.plugins.backends.val_cache import verify_manifest
        parsed = PrecacheJobSpec.model_validate(spec)
        manifest = verify_manifest(self.root / "val-cache" / parsed.feature_cache_id)
        self.assertEqual(manifest["prompts"], [p.model_dump() for p in parsed.prompts])
        return spec

    def samples(self, run):
        return self.client.get(f"{API}/{run['id']}").json()["samples"]

    def test_snapshot_metadata_and_partial_reuse(self):
        first = self.build(" ink ")["feature_cache"]
        self.assertEqual((first["val_prompt_set_id"], first["trigger_word"]), (self.sid, "ink"))
        enabled, literal = first["prompts_snapshot"]
        self.assertEqual((enabled["text"], enabled["source_text"], enabled["use_trigger"]),
                         ("ink，教室近景", "教室近景", True))
        self.assertEqual((literal["text"], literal["use_trigger"]), ("固定样本", False))
        self.assertEqual(self.repo.val_prompt_sets.get(self.sid), self.group)
        spec = self.complete_cache()
        self.assertEqual(set(spec["prompts"][0]), {"index", "label", "text", "seed", "encoding_key"})
        self.assertTrue(self.build("ink")["reused"])
        self.assertEqual(self.client.post(CACHE + "/val", json={
            **self.manual, "trigger_word": "blue", "reuse_only": True,
        }).status_code, 409)
        changed = self.build("blue,")
        self.assertEqual((changed["reused_count"], changed["missing_count"]), (1, 1))
        second = self.complete_cache()
        self.assertNotEqual(spec["feature_cache_id"], second["feature_cache_id"])
        self.assertEqual(second["prompts"][0]["text"], "blue,教室近景")
        self.assertEqual(spec["prompts"][1], second["prompts"][1])

        # Same rendered texts after a source edit should reuse every tensor but keep distinct snapshots.
        self.repo.val_prompt_sets.update(self.sid, None, None, [
            {**triggered("ink，教室近景"), "use_trigger": False}, item("固定样本"),
        ])
        literal = self.build("ignored", reuse_only=True)
        self.assertEqual(literal["feature_cache"]["trigger_word"], "")
        self.assertEqual(literal["missing_count"], 0)
        third = self.complete_cache()
        self.assertEqual(spec["prompts"], third["prompts"])
        self.assertNotEqual(spec["feature_cache_id"], third["feature_cache_id"])
        # A new automatic 4:3 manifest must not collide with a pre-upgrade wide one.
        self.assertTrue(third["val_prompt_set_id"].startswith(self.sid + "_"))
        self.assertEqual(literal["feature_cache"]["val_prompt_set_id"], self.sid)
        self.assertEqual(self.build("anything")["feature_cache"]["id"], third["feature_cache_id"])

    def test_auto_custom_base_and_frozen_comparison(self):
        base, lora = self.post_runs(weights=[0, 1])
        self.assertEqual(base["val_cache_id"], lora["val_cache_id"])
        first = self.complete_cache()
        self.assertEqual(first["prompts"][0]["text"], "ink，教室近景")
        self.repo.lora_assets.update("lora_test", {"name": "新名字", "trigger_word": "blue"})
        reconcile(self.repo, self.agent, self.settings)
        for call in self.agent.submit_eval_job.call_args_list:
            self.assertEqual(call.args[0]["prompts"], first["prompts"])
        old, = self.post_runs(weights=[1], val_cache_id=lora["val_cache_id"], trigger_word="ignored")
        self.assertEqual(old["runtime"]["trigger_word"], "ink")
        self.assertEqual(old["asset_snapshot"]["trigger_word"], "blue")
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["prompts"], first["prompts"])

        blue, = self.post_runs(weights=[1], trigger_word=None)
        self.assertEqual(self.complete_cache()["prompts"][0]["text"], "blue，教室近景")
        custom, = self.post_runs(weights=[1], trigger_word="custom")
        self.assertEqual(self.complete_cache()["prompts"][0]["text"], "custom，教室近景")
        off, = self.post_runs(weights=[1], trigger_word="")
        self.assertEqual(self.complete_cache()["prompts"][0]["text"], "教室近景")
        self.body = {"base_model_id": "m", "val_prompt_set_id": self.sid}
        plain, = self.post_runs()
        self.assertEqual(plain["val_cache_id"], off["val_cache_id"])
        samples = [self.samples(r)[0] for r in (base, lora, old, blue, custom, off, plain)]
        self.assertEqual(len({s["encoding_key"] for s in samples}), 4)
        self.assertEqual(len({s["comparison_key"] for s in samples}), 1)
        for sample in samples:
            self.assertEqual((sample["source_text"], sample["use_trigger"], sample["seed_text"]),
                             ("教室近景", True, str(LARGE_SEED)))

    def test_copy_with_two_controls_reuses_existing_encodings_across_sets(self):
        scenes = [f"场景 {i}" for i in range(1, 15)]
        controls = [item(scenes[0]), item(scenes[5])]
        original = [item("ink，" + text) for text in scenes] + controls
        old = self.repo.val_prompt_sets.update(self.sid, None, None, original)
        self.cache(self.sid)
        before = self.complete_cache()

        # The copy has identical scenes and seeds, with opt-in set only on the former prefix rows.
        copied = [{**item(text), "use_trigger": True} for text in scenes] + controls
        response = self.client.post(SETS, json={"name": "通用验证", "items": copied})
        response.raise_for_status()
        self.manual["val_prompt_set_id"] = response.json()["id"]
        same = self.build("ink", reuse_only=True)
        self.assertEqual((same["reused_count"], same["missing_count"]), (16, 0))
        self.assertEqual(self.complete_cache()["prompts"], before["prompts"])
        changed = self.build("sky")
        self.assertEqual((changed["reused_count"], changed["missing_count"]), (2, 14))
        other = self.complete_cache()
        self.assertEqual(other["prompts"][-2:], before["prompts"][-2:])
        self.assertEqual(self.repo.val_prompt_sets.get(self.sid), old)
        self.assertTrue(self.cache(self.sid)["reused"])

    def test_dpo_matches_source_and_dispatches_frozen_text(self):
        self.build("ink")
        cache = self.complete_cache()
        request = {
            "type": "batch", "group_type": "DPO", "seed_mode": "random", "images_per_prompt": 2,
            "weights": [1], "val_cache_id": cache["feature_cache_id"],
        }
        self.post_runs(**request)
        spec = self.agent.submit_eval_job.call_args.args[0]
        params = spec["images"][0]["params"]
        self.assertEqual(spec["prompts"], cache["prompts"])
        self.assertEqual(params["positive_prompt"], "ink，教室近景")
        self.assertEqual(params["source"]["prompt_item_id"], self.group["items"][0]["id"])
        self.repo.val_prompt_sets.update(self.sid, None, None, [{**triggered(), "use_trigger": False}])
        self.post_runs(**request)
        stale = self.agent.submit_eval_job.call_args.args[0]["images"][0]["params"]
        self.assertEqual(stale["source"]["prompt_item_id"], "snap_0")
        self.assertEqual(stale["positive_prompt"], "ink，教室近景")

    def test_retry_and_history_retain_source_after_edits_and_cache_removal(self):
        self.build("ink")
        spec = self.complete_cache()
        run, = self.post_runs(weights=[1])
        rid = run["id"]
        first = self.samples(run)[0]
        self.event(rid, 1, "job_finished", status="failed").raise_for_status()
        self.repo.lora_assets.update("lora_test", {"trigger_word": "changed"})
        self.repo.val_prompt_sets.update(self.sid, None, None, [triggered("不再是原始内容")])
        self.agent.submit_eval_job.side_effect = lambda _: {"status": "queued", "run_token": f"{rid}:r1"}
        self.client.post(f"{API}/{rid}/retry").raise_for_status()
        retry = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(retry["prompts"], spec["prompts"])
        self.event(rid, 1, "job_finished", attempt=1, status="failed").raise_for_status()
        self.client.delete(CACHE + "/" + run["val_cache_id"]).raise_for_status()
        self.assertTrue(self.repo.val_prompt_sets.delete(self.sid))
        after = self.samples(run)[0]
        for key in ("source_text", "use_trigger", "prompt_text", "comparison_key", "encoding_key"):
            self.assertEqual(after[key], first[key])

    def test_prefix_boundaries_and_length_error_before_submission(self):
        rows = [triggered(s) for s in ("ink，教室", "ink, 教室", "ink ，教室", "inkwell", "ink")]
        self.repo.val_prompt_sets.update(self.sid, None, None, rows)
        self.build("ink，")
        self.assertEqual([p["text"] for p in self.complete_cache()["prompts"]],
                         ["ink，教室", "ink, 教室", "ink ，教室", "ink，inkwell", "ink"])
        self.repo.val_prompt_sets.update(self.sid, None, None, [triggered("字" * 4000)])
        self.assertEqual(self.client.post(API, json=self.body).status_code, 422)
        for value in (True, "a" * 4001, "ink", None):
            response = self.client.post(CACHE + "/val", json={**self.manual, "trigger_word": value})
            self.assertEqual(response.status_code, 422, response.text)
        self.agent.submit_precache_job.assert_called_once()
        self.agent.submit_eval_job.assert_not_called()

    def test_literal_legacy_v2_cache_can_still_be_selected_or_reused(self):
        self.repo.val_prompt_sets.update(self.sid, None, None, [
            {**triggered(), "use_trigger": False, "aspect_ratio": "16:9"},
        ])
        self.cache(self.sid)
        spec = self.complete_cache()
        cid = spec["feature_cache_id"]
        old = [{k: p[k] for k in ("index", "label", "text", "seed")} for p in spec["prompts"]]
        with self.db:
            self.db.execute("UPDATE feature_caches SET trigger_word=NULL, prompts_snapshot_json=? WHERE id=?",
                            (json.dumps(old), cid))
        self.assertTrue(self.build("ink")["reused"])
        run, = self.post_runs(weights=[1], val_cache_id=cid)
        self.assertIsNone(run["runtime"]["trigger_word"])
        self.assertNotIn("source_text", self.samples(run)[0])
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["prompts"], spec["prompts"])
        self.repo.val_prompt_sets.update(self.sid, None, None, [triggered()])
        new = self.build("", reuse_only=True)
        self.assertNotEqual(new["feature_cache"]["id"], cid)
        self.assertEqual(self.complete_cache()["prompts"], spec["prompts"])
        self.assertEqual(self.repo.feature_caches.get(cid)["prompts_snapshot"], old)

    def test_image_trigger_preserves_order_and_comparison_identity(self):
        a, b = "images/a.png", "images/b.png"
        data = package([
            ("1.json", case("reference", [a, b], use_trigger=True)),
            ("2.json", case("reference", [b, a], use_trigger=True)),
            (a, png("red")), (b, png("blue")),
        ])
        saved = self.client.post(SETS + "/import", files={"file": ("images.zip", data)})
        self.assertEqual(saved.status_code, 201, saved.text)
        self.body.update(val_prompt_set_id=saved.json()["id"], width=512, height=512, weights=[1])
        run, = self.post_runs()
        spec = self.complete_cache()
        self.assertEqual(spec["prompts"][0]["text"], "ink，图 1 的圆环")
        other, = self.post_runs(trigger_word="other")
        self.complete_cache()
        one, two = self.samples(run)
        self.assertNotEqual(one["comparison_key"], two["comparison_key"])
        self.assertEqual(one["comparison_key"], self.samples(other)[0]["comparison_key"])
        self.assertNotEqual(one["encoding_key"], self.samples(other)[0]["encoding_key"])
        self.post_runs(val_cache_id=run["val_cache_id"])
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["prompts"], spec["prompts"])
