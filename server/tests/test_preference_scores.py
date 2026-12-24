"""Regression coverage for human edits, score history and legacy votes."""

import json
import sqlite3
from unittest.mock import patch

from server.app.migrations import eval_batch_v1
from server.app.schemas.llm import ConfiguredModel
from server.tests.test_preference_templates import reply
from server.tests.test_preferences import PreferenceFixture, scored_reply


class ScorePatchTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch(images_per_prompt=4)
        for i in range(4):
            self.publish(i)
        self.ids = [item["id"] for item in self.candidates(self.p)["items"]]
        self.base = {
            "prompt_item_id": self.p, "request_id": "save", "expected_revision": 0,
            "scores": [{"candidate_id": self.ids[0], "score": 0}],
        }

    def save(self, status=200, **changes):
        result = self.client.post(self.url + "/scores", json={**self.base, **changes})
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def test_partial_score_replay_conflicts_and_blind_view(self):
        saved = self.save()
        self.assertEqual(saved, self.save())
        self.assertEqual(saved["revision"], 1)
        self.save(409, request_id="stale")
        self.save(409, evidence="new")
        view = self.candidates(self.p)
        self.assertEqual([i["score"] for i in view["items"]], [0, None, None, None])
        self.assertFalse(view["progress"][0]["rewards_annotated"])
        self.assertEqual(view["progress"][0]["score_count"], 1)
        blind = self.candidates(self.p, blind=True)
        self.assertEqual(blind["annotations"], [])
        self.assertNotIn("score_count", blind["progress"][0])
        self.assertFalse(any(k.startswith("score") for img in blind["items"] for k in img))
        self.save(expected_revision=1, request_id="next", evidence="清晰",
                  scores=[{"candidate_id": self.ids[2], "score": 93.7}])
        view = self.candidates(self.p)
        self.assertEqual([i["score"] for i in view["items"]], [0, None, 93.7, None])
        self.assertEqual(view["items"][2]["score_evidence"], "清晰")

    def test_bad_ids_values_and_duplicate_writes_rejected(self):
        foreign = self.candidates(self.q)["items"][0]["id"]
        self.save(422, scores=[{"candidate_id": foreign, "score": 80}])
        self.save(422, scores=[])
        self.save(422, scores=self.base["scores"] * 2)
        self.save(409, prompt_item_id=self.q)
        for score in (-0.1, 100.1, "0", True, None):
            with self.subTest(score=score):
                self.save(422, scores=[{"candidate_id": self.ids[1], "score": score}])
        self.assertEqual(self.candidates(self.p)["annotations"], [])

    def test_model_fills_partial_scores_without_overwriting_human_even_on_rerun(self):
        self.save()
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        preview = self.url + "/review-tasks/preview"
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", side_effect=[
                reply(scored_reply(50, 50, 50, 50)), reply(scored_reply(75, 75, 75, 75)),
                reply('{"decision":"skip","evidence":"无法辨认"}'),
            ]),
        ):
            self.assertEqual(self.client.post(preview, json={"model_id": 7}).json()["eligible"], 1)
            for revision, expected in [(1, 50), (2, 75), (3, 75)]:
                self.client.post(self.url + "/model-review", json={
                    "model_id": 7, "prompt_item_id": self.p, "expected_revision": revision,
                }).raise_for_status()
                items = self.candidates(self.p)["items"]
                self.assertEqual([i["score"] for i in items], [0] + [expected] * 3)
                self.assertEqual([i["score_source"] for i in items], ["human", "model", "model", "model"])
                self.assertEqual(self.client.post(preview, json={"model_id": 7}).json()["eligible"], 0)
                self.assertEqual(self.client.get(self.url).json()["pair_count"], 1)

    def test_old_detail_scores_resolve_by_id_and_do_not_need_another_call(self):
        breakdown = [
            {"candidate_id": cid, "detail": 48, "adherence": i, "total": 48 + i, "evidence": "原图清楚"}
            for i, cid in enumerate(reversed(self.ids))
        ]
        self.db.execute(
            """INSERT INTO preference_annotations
               (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,rubric_version,
                validate_json,created_at)
               VALUES ('legacy',?,?,'legacy_request',1,'pairwise','vote','model','old','v1',?,'now')""",
            (self.run["group_id"], self.p, json.dumps({
                "version": 1, "decision": "unsure", "judge_context": {"breakdown": breakdown},
            })),
        )
        self.db.commit()
        items = self.candidates(self.p)["items"]
        self.assertEqual([i["score"] for i in items], [51, 50, 49, 48])
        self.assertEqual(items[0]["score_components"], {"细节": 48, "提示词遵循": 3})
        self.assertEqual(self.client.get(self.url).json()["pair_count"], 1)

    def test_trigger_upgrade_does_not_relax_model_votes_or_unmarked_human_scores(self):
        self.db.execute("DROP TRIGGER pa_check")
        self.db.execute("CREATE TRIGGER pa_check BEFORE INSERT ON preference_annotations BEGIN SELECT 1; END")
        eval_batch_v1.install_annotation_guard(self.db)
        eval_batch_v1.install_annotation_guard(self.db)
        self.db.commit()
        for actor, role, marker in [("model", "vote", True), ("human", "vote", True), ("human", "decision", False)]:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "one finite reward"):
                self.db.execute(
                    """INSERT INTO preference_annotations
                       (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,rubric_version,
                        validate_json,created_at)
                       VALUES ('bad',?,?,'bad',1,'rewards',?,?,'test','v1',?,'now')""",
                    (self.run["group_id"], self.p, role, actor, json.dumps({
                        "version": 1, "decision": "scored", "score_patch": marker,
                        "scores": [{"candidate_id": self.ids[1], "reward": 1, "score": 100}],
                    })),
                )
        self.db.rollback()
        self.save()
