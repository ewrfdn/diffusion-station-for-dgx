"""Share real ordinary evaluation images and reviews between the workbench and MCP."""

import json
from base64 import b64decode
from datetime import datetime
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from server.tests.test_evaluations import API, LARGE_SEED, EvaluationFixture, sha
from server.tests.test_preferences import GROUPS


def change(row, **fields):
    return {"sample_id": row["sample_id"], "revision": row["revision"], **fields}


def review_state(row):
    return tuple(row[key] for key in ("sample_id", "revision", "quality_score", "verdict", "review_note"))


class McpEvaluationTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        token = self.client.app.state.mcp_keys.create("evaluation tests")["token"]
        self.headers = {
            "Host": "127.0.0.1",
            "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + token,
        }
        self.cache(self.sid)
        self.cid = self.complete_cache()["feature_cache_id"]
        run, = self.post_runs(val_cache_id=self.cid, weights=[0.75])
        self.rid = run["id"]

    def publish(self, count=2):
        folder = self.root / "lora-evals" / self.rid
        folder.mkdir(parents=True)
        samples = []
        for i in range(count):
            path = folder / f"prompt_{i:02d}.png"
            Image.new("RGB", (32, 16), (10, 20, i)).save(path)
            data = path.read_bytes()
            samples.append({
                "prompt_index": i, "status": "succeeded", "image_relpath": path.name,
                "file_sha256": sha(data), "file_size_bytes": len(data),
            })
        status = "succeeded" if count == 2 else "partial"
        self.event(self.rid, 1, "job_finished", status=status, samples=samples).raise_for_status()

    def call(self, name, *, error=False, **arguments):
        response = self.client.post("/mcp", headers=self.headers, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        response.raise_for_status()
        result = response.json()["result"]
        self.assertEqual(result["isError"], error, result["content"][0])
        return result

    def samples(self, **filters):
        return self.call("list_lora_eval_samples", run_id=self.rid, **filters)["structuredContent"]

    def edit(self, *items):
        return self.call("batch_edit_lora_eval_samples", items=items)["structuredContent"]["items"]

    def test_signed_original_and_score_in_list_and_detail(self):
        self.publish()
        first, second = self.samples()["items"]
        self.edit(change(first, quality_score=0))
        now = 1_800_000_000
        with patch("server.app.services.mcp_image_links.time", return_value=now) as clock:
            low, unscored = self.samples()["items"]
            self.assertEqual(low["quality_score"], 0)
            self.assertIsNone(unscored["quality_score"])
            url = low["image_url"]
            parts = urlsplit(url)
            params = parse_qs(parts.query)
            self.assertEqual(parts.path, f"/mcp/images/{first['sample_id']}")
            self.assertEqual(params["type"], ["lora_eval_samples"])
            self.assertEqual(params["exp"], [str(now + 86400)])
            self.assertEqual(datetime.fromisoformat(low["image_expires_at"]).timestamp(), now + 86400)
            self.assertNotIn(self.headers["Authorization"].split()[1], url)
            self.assertNotIn(str(self.root), url)
            clock.return_value += 120
            for include in (False, True):
                review = self.call("review_lora_eval_sample", sample_id=first["sample_id"], include_image=include)
                info = review["structuredContent"]
                self.assertEqual(json.loads(review["content"][0]["text"]), info)
                self.assertEqual(len(review["content"]), 1 + include)
                self.assertEqual(info["quality_score"], 0)
                self.assertEqual(info["revision"], low["revision"])
                self.assertEqual(datetime.fromisoformat(info["image_expires_at"]).timestamp(), now + 86520)
            self.edit(change(low, quality_score=95))
            self.assertEqual(self.samples(min_score=90)["items"][0]["quality_score"], 95)

            # No workbench or MCP credentials accompany the GET.
            self.client.headers.pop("Authorization")
            folder = self.root / "lora-evals" / self.rid
            original = (folder / "prompt_00.png").read_bytes()
            clock.return_value = now + 86399
            for link in (url, info["image_url"], url):
                image = self.client.get(link)
                self.assertEqual(image.status_code, 200)
                self.assertEqual(image.headers["content-type"], "image/png")
                self.assertEqual(image.headers["cache-control"], "private, no-store")
                self.assertEqual(image.content, original)
            self.assertEqual(self.client.get(unscored["image_url"]).content, (folder / "prompt_01.png").read_bytes())
            self.assertEqual(self.client.get(url.replace(first["sample_id"], second["sample_id"])).status_code, 404)
            clock.return_value += 1
            self.assertEqual(self.client.get(url, headers={"If-None-Match": "*"}).status_code, 404)
            self.assertEqual(self.client.get(info["image_url"]).content, original)

    def test_issuing_links_does_not_write_to_sqlite(self):
        self.publish()
        # Ignore the pre-existing per-request MCP key usage timestamp.
        with patch.object(self.client.app.state.mcp_keys, "mark_used"):
            version = self.db.execute("PRAGMA data_version").fetchone()[0]
            for now in (1_800_000_000, 1_800_000_060):
                with patch("server.app.services.mcp_image_links.time", return_value=now):
                    for row in self.samples()["items"]:
                        self.assertTrue(row["image_url"])
                        detail = self.call("review_lora_eval_sample", sample_id=row["sample_id"], include_image=False)
                        self.assertEqual(detail["structuredContent"]["image_url"], row["image_url"])
            self.assertEqual(self.db.execute("PRAGMA data_version").fetchone()[0], version)

    def test_unavailable_or_deleted_evaluation_cannot_be_read_from_cache(self):
        self.publish()
        first, second = self.samples()["items"]
        for row in (first, second):
            self.client.get(row["image_url"]).raise_for_status()
        folder = self.root / "lora-evals" / self.rid
        (folder / "prompt_00.png").write_bytes((folder / "prompt_01.png").read_bytes())
        self.assertEqual(self.client.get(first["image_url"]).status_code, 404)
        unavailable = self.samples()["items"][0]
        self.assertIsNone(unavailable["image_url"])
        self.assertIsNone(unavailable["image_expires_at"])
        self.client.delete(f"{API}/{self.rid}").raise_for_status()
        self.assertEqual(self.client.get(second["image_url"]).status_code, 404)

    def test_only_successful_samples_have_previews_and_reviews(self):
        self.assertEqual(self.samples()["total"], 0)
        self.publish(count=1)
        page = self.samples()
        self.assertEqual(page["total"], 1)
        row, = page["items"]
        self.assertEqual(row["seed_text"], str(LARGE_SEED))
        self.assertIsNone(row["quality_score"])
        self.assertFalse({"image_relpath", "file_relpath", "error_detail"} & row.keys())
        target = {"sample_id": row["sample_id"]}
        review = self.call("review_lora_eval_sample", **target)
        self.assertEqual(review["structuredContent"]["sample_id"], row["sample_id"])
        preview = review["content"][1]
        self.assertEqual(preview["type"], "image")
        with Image.open(BytesIO(b64decode(preview["data"]))) as image:
            image.verify()
        original = self.root / "lora-evals" / self.rid / "prompt_00.png"
        data = original.read_bytes()
        original.unlink()
        self.call("review_lora_eval_sample", **target, error=True)
        text = self.call("review_lora_eval_sample", **target, include_image=False)
        self.assertEqual(len(text["content"]), 1)
        self.assertEqual(text["structuredContent"]["revision"], row["revision"])
        self.assertIsNone(text["structuredContent"]["image_url"])
        original.write_bytes(data)
        restored = self.call("review_lora_eval_sample", **target)["structuredContent"]
        self.assertEqual(self.client.get(restored["image_url"]).content, data)
        failed = self.client.get(f"{API}/{self.rid}").json()["samples"][1]
        self.assertEqual(failed["status"], "failed")
        self.call("review_lora_eval_sample", sample_id=failed["id"], include_image=False, error=True)
        self.call(
            "batch_edit_lora_eval_samples", items=[change(row, sample_id=failed["id"], quality_score=90)], error=True,
        )

    def test_batch_edits_range_pagination_and_clearing_are_shared_with_web(self):
        self.publish()
        first, second = self.samples()["items"]
        self.assertEqual(self.samples(min_score=0, max_score=100)["total"], 0)
        low, high = self.edit(
            change(first, quality_score=0, verdict="fail", review_note="模糊"),
            change(second, quality_score=100),
        )
        self.assertNotEqual(first["revision"], low["revision"])
        self.assertNotEqual(second["revision"], high["revision"])
        self.assertEqual(self.samples(max_score=0)["items"][0]["sample_id"], first["sample_id"])
        self.assertEqual(self.samples(min_score=1, max_score=99)["total"], 0)
        only_high = self.samples(min_score=100, max_score=100, limit=1)
        self.assertEqual(only_high["total"], 1)
        self.assertEqual(only_high["items"][0]["sample_id"], second["sample_id"])
        page = self.samples(min_score=0, offset=1, limit=1)
        self.assertEqual(page["total"], 2)
        self.assertEqual([row["quality_score"] for row in page["items"]], [100])
        detail = self.client.get(f"{API}/{self.rid}").json()
        self.assertEqual(detail["run"]["decided"], 1)
        self.assertEqual([s["quality_score"] for s in detail["samples"]], [0, 100])
        cleared, = self.edit(change(low, quality_score=None))
        self.assertIsNone(cleared["quality_score"])
        self.assertEqual((cleared["verdict"], cleared["review_note"]), ("fail", "模糊"))
        self.assertEqual(self.samples(min_score=0)["total"], 1)
        self.edit(change(cleared, verdict=None), change(high, review_note="清晰"))
        first, second = self.samples()["items"]
        self.assertIsNone(first["verdict"])
        self.assertEqual((second["review_note"], second["quality_score"]), ("清晰", 100))

    def test_web_change_invalidates_revision_and_rolls_back_entire_batch(self):
        self.publish()
        first, second = self.samples()["items"]
        self.client.patch(f"{API}/samples/{second['sample_id']}", json={
            "verdict": "pass", "review_note": "网页修改",
        }).raise_for_status()
        edits = [change(first, quality_score=87), change(second, quality_score=85)]
        conflict = self.call("batch_edit_lora_eval_samples", items=edits, error=True)
        self.assertIn("第 2 项评价失败，整批未保存", conflict["content"][0]["text"])
        unchanged, latest = self.samples()["items"]
        self.assertEqual(review_state(unchanged), review_state(first))
        self.assertIsNone(latest["quality_score"])
        self.assertEqual(latest["review_note"], "网页修改")
        self.assertNotEqual(latest["revision"], second["revision"])
        self.edit(edits[0], change(latest, quality_score=85))
        saved = self.samples()["items"][1]
        self.assertEqual((saved["quality_score"], saved["verdict"], saved["review_note"]), (85, "pass", "网页修改"))

    def test_invalid_ranges_and_edits_leave_reviews_unchanged(self):
        self.publish()
        before = self.samples()
        first, second = before["items"]
        for filters in ({"min_score": -1}, {"max_score": 101}, {"min_score": 60, "max_score": 59}):
            with self.subTest(filters=filters):
                self.call("list_lora_eval_samples", run_id=self.rid, **filters, error=True)
        valid = change(first, quality_score=50)
        for items in (
            [], [valid] * 101, [valid, change(first, quality_score=20)], [change(first)],
            [{"sample_id": first["sample_id"], "quality_score": 25}], [change(first, quality_scor=90)],
            [valid, change(second, verdict="ok")], [valid, change(second, review_note="x" * 2001)],
            *([valid, change(second, quality_score=score)] for score in (-1, 101, 2.5, True, "50")),
        ):
            with self.subTest(count=len(items), last=items[-1:] or None):
                self.call("batch_edit_lora_eval_samples", items=items, error=True)
        self.assertEqual([review_state(row) for row in self.samples()["items"]], [review_state(first), review_state(second)])

    def test_dpo_runs_and_candidates_are_excluded_from_ordinary_tools(self):
        self.publish()
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        batch, = self.post_runs(
            val_cache_id=self.cid, type="batch", group_type="DPO", seed_mode="random",
            images_per_prompt=2, weights=[0.75],
        )
        listing = self.call("list_lora_evaluations", limit=1)["structuredContent"]
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["items"][0]["id"], self.rid)
        self.assertNotIn("runtime", listing["items"][0])
        self.call("list_lora_eval_samples", run_id=batch["id"], error=True)
        url = f"{GROUPS}/{batch['group_id']}/candidates"
        candidate = self.client.get(url).json()["items"][0]["id"]
        self.call("review_lora_eval_sample", sample_id=candidate, include_image=False, error=True)
        before = self.samples()
        first, second = before["items"]
        self.call("batch_edit_lora_eval_samples", error=True, items=[
            change(first, quality_score=71), change(second, sample_id=candidate, quality_score=72),
        ])
        self.assertEqual([review_state(row) for row in self.samples()["items"]], [review_state(first), review_state(second)])
        self.assertEqual(self.client.get(url).json()["annotations"], [])
