"""DPO filtering, signed originals and manual repairs over local MCP and workbench routes."""

from base64 import b64encode
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from server.app.schemas.llm import ConfiguredModel
from server.tests.test_evaluations import sha
from server.tests.test_preference_templates import reply
from server.tests.test_preferences import PreferenceFixture, scored_reply


def encoded_image(size=(256, 256), color=(43, 21, 88)):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")


class McpPreferenceTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        token = self.client.app.state.mcp_keys.create("DPO tests")["token"]
        self.headers = {
            "Host": "127.0.0.1", "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + token,
        }
        self.batch(images_per_prompt=3)
        self.gid = self.group["id"]
        for i in range(6):
            self.publish(i)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()

    def call(self, name, *, error=False, **arguments):
        response = self.client.post("/mcp", headers=self.headers, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        response.raise_for_status()
        result = response.json()["result"]
        self.assertEqual(result["isError"], error, result["content"][0])
        return result["content"][0]["text"] if error else result["structuredContent"]

    def images(self, **filters):
        return self.call("list_dpo_candidates", group_id=self.gid, **filters)

    def score(self, prompt, values, revision=0):
        rows = self.candidates(prompt)["items"]
        response = self.client.post(self.url + "/scores", json={
            "prompt_item_id": prompt, "expected_revision": revision, "request_id": f"human_{revision}",
            "evidence": "人工复核",
            "scores": [
                {"candidate_id": row["id"], "score": score}
                for row, score in zip(rows, values, strict=True) if score is not None
            ],
        })
        response.raise_for_status()
        return response.json()

    def test_prompt_image_and_group_thresholds_precede_pagination_and_keep_ties(self):
        self.assertEqual(self.call("list_dpo_groups")["total"], 0)
        self.assertEqual(self.images()["total"], 0)
        self.assertEqual(self.images(include_unscored=True, winner_only=True)["total"], 0)
        self.assertEqual(self.images(include_unscored=True)["total"], 6)
        self.score(self.p, [0, 90.5, 90.5])
        self.score(self.q, [90, 75, None])

        def selected(**filters):
            return [row["score"] for row in self.images(**filters)["items"]]

        self.assertEqual(selected(), [0, 90.5, 90.5, 90, 75])
        self.assertEqual(selected(prompt_max_score_gt=90), [0, 90.5, 90.5])
        self.assertEqual(selected(prompt_max_score_gt=90.5), [])
        self.assertEqual(selected(score_gt=90), [90.5, 90.5])
        self.assertEqual(selected(winner_only=True), [90.5, 90.5, 90])
        self.assertEqual(selected(group_winner_only=True), [90.5, 90.5])
        self.assertEqual(selected(prompt_item_id=self.q, group_winner_only=True), [])
        self.assertEqual(selected(prompt_item_id=self.q, group_max_score_gt=90), [90, 75])
        self.assertEqual(selected(prompt_item_id=self.q, include_unscored=True), [90, 75, None])
        self.assertEqual(selected(include_unscored=True, score_gt=75), [90.5, 90.5, 90])
        self.assertEqual(selected(group_max_score_gt=90.5), [])
        self.assertEqual(selected(winner_only=True, score_gt=90, prompt_max_score_gt=90), [90.5, 90.5])
        page = self.images(winner_only=True, offset=1, limit=1)
        self.assertEqual(page["total"], 3)
        self.assertEqual(page["items"][0]["ordinal"], 2)
        self.assertEqual(self.images(winner_only=True, offset=3)["items"], [])
        self.score(self.q, [90.5, None, None], revision=1)
        self.assertEqual(selected(group_winner_only=True), [90.5, 90.5, 90.5])

    def test_single_image_dpo_reports_fixed_seed_separately_from_random_groups(self):
        self.batch(images_per_prompt=1, seed_mode="fixed", seed="42")
        rows = self.call("list_dpo_groups", include_unscored=True)["items"]
        groups = {g["group_id"]: (g["seed_mode"], g["seed"]) for g in rows}
        self.assertEqual(groups[self.group["id"]], ("fixed", "42"))
        self.assertEqual(groups[self.gid], ("random", None))

    def test_groups_exclude_unscored_by_default_and_filter_before_paging(self):
        self.score(self.p, [0, None, None])
        self.batch(weights=[0.5])
        second = self.group["id"]
        groups = self.call("list_dpo_groups", include_unscored=True, limit=1)
        self.assertEqual(groups["total"], 2)
        self.assertEqual(groups["items"][0]["group_id"], second)
        self.assertIsNone(groups["items"][0]["group_max_score"])
        self.assertEqual(self.call("list_dpo_groups", include_unscored=True, offset=1)["items"][0]["group_id"], self.gid)
        row, = self.call("list_dpo_groups", val_prompt_set_id=self.sid)["items"]
        self.assertEqual((row["group_id"], row["scored_count"], row["group_max_score"]), (self.gid, 1, 0))
        self.assertEqual((row["source_type"], row["source_id"]), ("asset", "lora_test"))
        self.assertEqual(self.call("list_dpo_groups", group_max_score_gt=0, include_unscored=True)["total"], 0)
        self.assertEqual(self.call("list_dpo_groups", val_prompt_set_id="other")["total"], 0)
        for i in range(2):
            self.publish(i)
        self.score(self.p, [88.2, 45])
        selected, = self.call("list_dpo_groups", group_max_score_gt=88)["items"]
        self.assertEqual((selected["group_id"], selected["group_max_score"]), (second, 88.2))

    def test_human_score_takes_precedence_and_revision_is_current_for_the_prompt(self):
        manual = self.score(self.p, [0, None, None])
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", return_value=reply(scored_reply(93, 93, 93))),
        ):
            self.client.post(self.url + "/model-review", json={
                "prompt_item_id": self.p, "expected_revision": 1, "model_id": 7,
            }).raise_for_status()
        with patch.object(self.client.app.state.mcp_keys, "mark_used"):
            before = self.db.execute("PRAGMA data_version").fetchone()[0]
            first, second, third = self.images()["items"]
            self.call("list_dpo_groups")
            self.assertEqual(self.db.execute("PRAGMA data_version").fetchone()[0], before)
        self.assertEqual((first["score"], first["score_source"], first["score_evidence"]), (0, "human", "人工复核"))
        self.assertEqual((first["annotation_id"], first["score_revision"]), (manual["id"], 1))
        self.assertEqual((second["score"], second["score_source"], second["score_revision"]), (93, "model", 2))
        self.assertEqual(second["score_components"], {"细节": 60})
        for listed, original in zip((first, second, third), self.candidates(self.p)["items"], strict=True):
            self.assertEqual(listed["revision"], 2)
            self.assertEqual(listed["seed_text"], str(original["seed_text"]))
            self.assertEqual(listed["prompt_text"], self.group["params"]["prompts"][0]["text"])
            self.assertEqual(listed["candidate_id"], original["id"])
            self.assertEqual((listed["prompt_max_score"], listed["group_max_score"]), (93, 93))
            self.assertIsNone(listed["source_candidate_id"])
            self.assertFalse({"file_relpath", "error_detail", "validate_json"} & listed.keys())

    def repair_args(self):
        self.score(self.p, [80, 67, 20])
        source, = self.images(winner_only=True)["items"]
        return {
            "group_id": self.gid, "prompt_item_id": self.p, "source_candidate_id": source["candidate_id"],
            "expected_revision": source["revision"], "request_id": "repair_1",
            "score": 97.5, "evidence": "修正指尖", "image_base64": encoded_image(),
        }

    def test_repair_appends_once_and_signed_originals_expire_on_group_deletion(self):
        args = self.repair_args()
        source, = self.images(group_winner_only=True)["items"]
        saved = self.call("add_dpo_repair", **args)
        self.assertEqual(self.call("add_dpo_repair", **args)["candidate_id"], saved["candidate_id"])
        self.assertEqual(self.images()["total"], 4)
        repaired, = self.images(group_winner_only=True)["items"]
        self.assertEqual(repaired["candidate_id"], saved["candidate_id"])
        self.assertEqual(repaired["source_candidate_id"], source["candidate_id"])
        self.assertEqual((saved["revision"], repaired["revision"]), (2, 2))
        self.assertEqual((repaired["score"], repaired["score_source"]), (97.5, "human"))
        self.assertEqual(repaired["score_evidence"], args["evidence"])
        self.assertIsNone(repaired["seed_text"])
        self.assertEqual(repaired["prompt_text"], source["prompt_text"])
        self.assertEqual(self.candidates(self.p)["items"][-1]["id"], saved["candidate_id"])
        self.assertEqual(self.call("list_dpo_groups")["items"][0]["group_max_score"], 97.5)
        token = self.client.headers.pop("Authorization")
        for entry in (source, repaired):
            url = entry["image_url"]
            self.assertEqual(parse_qs(urlsplit(url).query)["type"], ["preference_candidates"])
            self.assertNotIn(str(self.root), url)
            response = self.client.get(url)
            self.assertEqual(sha(response.content), entry["file_sha256"])
            self.assertEqual(response.headers["cache-control"], "private, no-store")
            self.assertEqual(self.client.get(url.replace("preference_candidates", "lora_eval_samples")).status_code, 404)
        forged = source["image_url"].replace(source["candidate_id"], repaired["candidate_id"])
        self.assertEqual(self.client.get(forged).status_code, 404)
        self.client.headers["Authorization"] = token
        self.client.delete(self.url).raise_for_status()
        for entry in (source, repaired, saved):
            self.assertEqual(self.client.get(entry["image_url"]).status_code, 404)

    def test_missing_repair_is_removed_from_maxima_and_existing_link(self):
        saved = self.call("add_dpo_repair", **self.repair_args())
        url = saved["image_url"]
        self.client.get(url).raise_for_status()
        gid = self.candidates(self.p)["items"][-1]["generated_image_id"]
        (self.root / "generated" / gid / "image.png").unlink()
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.images(group_winner_only=True)["items"][0]["score"], 80)
        self.assertEqual(self.call("list_dpo_groups", group_max_score_gt=80)["total"], 0)

    def test_invalid_repair_inputs_and_conflicts_do_not_write(self):
        valid = self.repair_args()
        for change in (
            {"score": True}, {"score": -1}, {"score": 101}, {"expected_revision": 0},
            {"request_id": "../repair"}, {"source_candidate_id": self.candidates(self.q)["items"][0]["id"]},
            {"image_base64": "https://example.invalid/image.png"}, {"image_base64": "/tmp/image.png"},
            {"image_base64": "data:image/png;base64," + valid["image_base64"]},
            {"image_base64": encoded_image((32, 32))}, {"image_url": "https://example.invalid"},
            {"file_path": "/tmp/image.png"}, {"evidence": "字" * 2001},
        ):
            with self.subTest(field=list(change)):
                self.call("add_dpo_repair", error=True, **{**valid, **change})
        self.assertEqual(self.candidates(self.p)["revision"], 1)
        self.assertEqual(self.images()["total"], 3)
        with patch("server.app.mcp_tools.preferences.MAX_REPAIR_BYTES", 3):
            self.call("add_dpo_repair", **valid, error=True)
        self.call("add_dpo_repair", **valid)
        self.call("add_dpo_repair", error=True, **{**valid, "score": 20})
        self.assertEqual(self.candidates(self.p)["revision"], 2)
        self.assertEqual(self.images()["total"], 4)

    def test_invalid_scopes_and_thresholds(self):
        self.call("list_dpo_groups", group_max_score_gt=101, error=True)
        self.call("list_dpo_candidates", group_id="unknown", error=True)
        for invalid in (
            {"prompt_item_id": "other"}, {"winner_only": 1}, {"offset": -1}, {"limit": 101},
            {"score_gt": False}, {"prompt_max_score_gt": -1}, {"group_max_score_gt": 101},
        ):
            with self.subTest(invalid=invalid):
                self.images(error=True, **invalid)
