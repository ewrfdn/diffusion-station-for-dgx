"""Manual repair lifecycle over the same HTTP, image and annotation paths as the workbench."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from server.app.migrations import run_migrations
from server.app.schemas.llm import ConfiguredModel
from server.tests.test_preference_templates import reply
from server.tests.test_preferences import PreferenceFixture, scored_reply


def image_bytes(color="orange", *, dimensions=(256, 256), fmt="PNG"):
    buffer = BytesIO()
    meta = PngInfo()
    meta.add_text("private", "not-for-archive")
    Image.new("RGB", dimensions, color).save(buffer, format=fmt, pnginfo=meta)
    return buffer.getvalue()


class RepairTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch(images_per_prompt=4)
        for i in range(8):
            self.publish(i)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.originals = self.candidates(self.p)["items"]
        self.source_id = self.originals[1]["id"]
        self.fields = {
            "source_candidate_id": self.source_id, "prompt_item_id": self.p, "score": "93.75",
            "request_id": "first", "expected_revision": "0", "evidence": "手部已修复",
        }

    def send(self, data=None, **fields):
        return self.client.post(
            self.url + "/repairs", data={**self.fields, **fields},
            files={"file": ("../../ignored.png", data if data is not None else image_bytes(), "image/png")},
        )

    def test_upgrade_keeps_original_scores_and_creates_repair_guard(self):
        self.client.post(self.url + "/scores", json={
            "request_id": "before", "prompt_item_id": self.p, "expected_revision": 0,
            "scores": [{"candidate_id": self.source_id, "score": 78}],
        }).raise_for_status()
        original = self.candidates(self.p)
        self.db.executescript("""
            DROP VIEW IF EXISTS image_locations;
            DROP TRIGGER pa_check;
            DROP VIEW preference_review_candidates;
            DROP TABLE preference_repairs;
            CREATE TRIGGER pa_check BEFORE INSERT ON preference_annotations BEGIN SELECT 'score_patch'; END;
            DELETE FROM schema_migration WHERE name IN ('0015_preference_repairs','0017_shared_images');
        """)
        run_migrations(self.settings.db_path)
        run_migrations(self.settings.db_path)
        self.assertEqual(self.candidates(self.p), original)
        self.send(expected_revision="1").raise_for_status()
        updated = self.candidates(self.p)
        self.assertEqual(updated["items"][:4], original["items"])
        self.assertEqual(updated["revision"], 2)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_independent_image_edit_and_group_cleanup(self):
        original = self.client.get(f"/api/images/{self.source_id}?type=preference_candidate").content
        response = self.send()
        self.assertEqual(response.status_code, 201, response.text)
        saved = response.json()
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(self.send().json(), saved)
        self.assertEqual(self.send(score="3").status_code, 409)
        self.assertEqual(self.send(image_bytes("green")).status_code, 409)
        self.assertEqual(self.send(request_id="other").status_code, 409)
        review = self.candidates(self.p)
        self.assertEqual(review["items"][:4], self.originals)
        self.assertEqual(len(review["items"]), 5)
        self.assertEqual(review["progress"][0]["repair_count"], 1)
        self.assertEqual(review["progress"][0]["score_count"], 0)
        added = review["items"][4]
        self.assertEqual(added["source_candidate_id"], self.source_id)
        self.assertEqual(added["score"], 93.75)
        self.assertEqual(added["score_evidence"], "手部已修复")
        self.assertEqual(added["score_source"], "human")
        self.assertIsNone(added["seed_text"])
        blind = self.candidates(self.p, blind=True)
        self.assertEqual(len(blind["items"]), 4)
        self.assertNotIn("repair_count", blind["progress"][0])
        self.assertEqual(self.client.get(self.url).json()["item_count"], 8)
        self.assertEqual(self.db.execute("SELECT count(*) FROM generation_round_items").fetchone()[0], 8)
        url = f"/api/images/{added['id']}?type=preference_candidate"
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        with Image.open(BytesIO(response.content)) as image:
            self.assertNotIn("private", image.info)
            self.assertEqual(image.getpixel((0, 0)), (255, 165, 0))
        self.assertEqual(self.client.get(url + "&variant=thumbnail").headers["content-type"], "image/webp")
        self.assertEqual(self.client.get(f"/api/images/{self.source_id}?type=preference_candidate").content, original)
        self.client.post(self.url + "/scores", json={
            "request_id": "adjustment", "prompt_item_id": self.p, "expected_revision": 1,
            "scores": [{"candidate_id": added["id"], "score": 0}],
        }).raise_for_status()
        self.assertEqual(self.candidates(self.p)["items"][-1]["score"], 0)
        path = self.root / "generated" / saved["generated_image_id"] / "image.png"
        self.assertTrue(path.is_file())
        self.client.delete(self.url).raise_for_status()
        self.assertFalse(path.exists())
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_repairs").fetchone()[0], 0)

    def test_model_only_sees_originals_and_cannot_overwrite_repairs(self):
        self.send(image_bytes(fmt="JPEG")).raise_for_status()
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", return_value=reply(scored_reply(23, 40, 51, 72))) as call,
        ):
            plan = self.client.post(self.url + "/review-tasks/preview", json={"model_id": 7}).json()
            self.assertEqual((plan["eligible"], plan["image_count"]), (2, 8))
            result = self.client.post(self.url + "/model-review", json={
                "prompt_item_id": self.p, "expected_revision": 1, "model_id": 7,
            })
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(len(call.call_args.kwargs["json"]["messages"][-1]["content"]), 5)
            plan = self.client.post(self.url + "/review-tasks/preview", json={"model_id": 7}).json()
            self.assertEqual((plan["eligible"], plan["image_count"]), (1, 4))
        review = self.candidates(self.p)
        self.assertEqual(review["progress"][0]["score_count"], 4)
        self.assertEqual(review["items"][4]["score"], 93.75)
        self.assertEqual(self.client.get(self.url).json()["pair_count"], 1)

    def test_bad_image_wrong_source_and_score_rejected_before_any_write(self):
        foreign = self.candidates(self.q)["items"][0]["id"]
        for change in [{"score": "nan"}, {"score": "-1"}, {"score": "101"}, {"score": ""},
                       {"source_candidate_id": foreign}, {"source_candidate_id": "bad/filename"}]:
            with self.subTest(change=change):
                self.assertEqual(self.send(**change).status_code, 422)
        for invalid in (b"not png", image_bytes(dimensions=(384, 256))):
            self.assertEqual(self.send(invalid).status_code, 422)
        self.assertEqual(self.send(image_bytes((12, 17, 1))).status_code, 409)
        self.assertEqual(self.candidates(self.p)["revision"], 0)
        self.assertEqual(len(list((self.root / "generated").iterdir())), 8)

    def test_concurrent_replay_and_failed_score_leave_no_extra_files(self):
        with (
            patch("server.app.services.preference_annotations._insert", side_effect=RuntimeError("rollback")),
            self.assertRaisesRegex(RuntimeError, "rollback"),
        ):
            self.send()
        self.assertEqual(self.candidates(self.p)["revision"], 0)
        self.assertEqual(len(list((self.root / "generated").iterdir())), 8)
        with ThreadPoolExecutor(2) as pool:
            first, second = list(pool.map(lambda _: self.send(), range(2)))
        self.assertEqual(first.status_code, 201)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(len(list((self.root / "generated").iterdir())), 9)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM preference_repairs")
        self.db.rollback()

    def test_repair_file_disappearance_prevents_stale_previews(self):
        item = self.send(image_bytes(fmt="WEBP")).json()
        path = self.root / "generated" / item["generated_image_id"] / "image.png"
        image_url = f"/api/images/{item['id']}?type=preference_candidate"
        content = path.read_bytes()
        path.unlink()
        self.assertEqual(self.client.get(image_url).status_code, 404)
        self.assertEqual(self.candidates(self.p)["items"][-1]["file_state"], "missing")
        path.write_bytes(content)
        self.assertEqual(self.client.get(image_url).status_code, 200)
        self.assertEqual(self.candidates(self.p)["items"][-1]["file_state"], "available")
        path.write_bytes(image_bytes("purple"))
        self.assertEqual(self.client.get(image_url).status_code, 404)
        self.assertEqual(self.candidates(self.p)["items"][-1]["file_state"], "invalid")
