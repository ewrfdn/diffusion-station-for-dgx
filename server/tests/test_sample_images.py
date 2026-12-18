"""HTTP cache behavior using temporary PNGs, a real SQLite database and a fake Agent."""

import hashlib
import sqlite3
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from server.app.services import thumbnails
from server.app.services import lora_eval_samples
from server.tests import test_evaluations


def metadata(data):
    return {"file_sha256": hashlib.sha256(data).hexdigest(), "file_size_bytes": len(data)}


class SampleImagesTest(test_evaluations.EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.images = self.client.app.state.images
        self.job = "train_old"
        self.path = self.root / "jobs" / self.job / "samples" / "step_000000" / "prompt_00.png"
        self.path.parent.mkdir(parents=True)
        Image.new("RGB", (960, 540), "green").save(self.path)
        self.data = self.path.read_bytes()
        self.payload = {"image_path": str(self.path), "prompt_index": 0}
        self.sid_train = self.repo.lora_samples.upsert(self.job, 0, [self.payload])[0]["id"]

    def evaluation(self):
        run = self.post_runs(weights=[0])[0]["id"]
        self.complete_cache()
        path = self.root / "lora-evals" / run / "prompt_00.png"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.data)
        sample = {"prompt_index": 0, "status": "succeeded", "image_relpath": path.name}
        self.event(run, 1, "job_finished", status="partial", samples=[sample]).raise_for_status()
        details = self.client.get(f"/api/loras/evaluations/{run}").json()
        return details["samples"][0]["id"], path

    def test_history_backfill_shared_webp_and_private_revalidation(self):
        sid_eval, _ = self.evaluation()
        for kind, sample_id in (("train_sample", self.sid_train), ("eval_sample", sid_eval)):
            base = f"/api/images/{sample_id}?type={kind}"
            original = self.client.get(base + "&variant=original")
            original.raise_for_status()
            self.assertEqual(original.content, self.data)
            self.assertEqual(original.headers["content-type"], "image/png")
            self.assertEqual(original.headers["etag"], '"' + metadata(self.data)["file_sha256"] + '"')
            self.assertEqual(original.headers["cache-control"], "private, no-cache")
            row = (
                self.repo.lora_samples.get(sample_id)
                if kind == "train_sample"
                else lora_eval_samples.sample(self.repo, sample_id)
            )
            for key, value in metadata(self.data).items():
                self.assertEqual(row[key], value)

            thumb = self.client.get(
                base + "&variant=thumbnail", headers={"If-None-Match": original.headers["etag"]}
            )
            self.assertEqual(thumb.status_code, 200)
            self.assertEqual(thumb.headers["content-type"], "image/webp")
            with Image.open(BytesIO(thumb.content)) as image:
                self.assertEqual(image.size, (512, 288))
            self.assertEqual(thumb.headers["etag"], '"' + metadata(thumb.content)["file_sha256"] + '"')
            with (
                patch.object(self.repo, "_connect", side_effect=AssertionError("unexpected SQL")),
                patch.object(thumbnails, "_encode", side_effect=AssertionError("unexpected encoding")),
                patch.object(thumbnails, "_cached_webp", side_effect=AssertionError("unexpected WebP read")),
                patch("hashlib.file_digest", side_effect=AssertionError("unexpected hash")),
            ):
                for variant, first in (("original", original), ("thumbnail", thumb)):
                    headers = {"If-None-Match": '"other", W/' + first.headers["etag"]}
                    response = self.client.get(base + "&variant=" + variant, headers=headers)
                    self.assertEqual((response.status_code, response.content), (304, b""))
                    self.assertEqual(response.headers["etag"], first.headers["etag"])
                    self.assertEqual(response.headers["cache-control"], "private, no-cache")
                self.assertEqual(self.client.get(base, headers={"If-None-Match": "*"}).status_code, 304)
            wrong = "eval_sample" if kind == "train_sample" else "train_sample"
            self.assertEqual(self.client.get(f"/api/images/{sample_id}?type={wrong}").status_code, 404)
            headers = {"Authorization": "Bearer invalid", "If-None-Match": "*"}
            self.assertEqual(self.client.get(base, headers=headers).status_code, 401)
        self.assertEqual(len(list(self.images.root.rglob("*.webp"))), 1)

    def test_schema_upgrade_preserves_both_sample_types_and_evaluation_snapshots(self):
        sid_eval, _ = self.evaluation()
        # Simulate a database created before conditional sample previews.
        with self.db:
            for table in ("lora_samples", "lora_eval_samples"):
                self.db.execute(f"ALTER TABLE {table} DROP COLUMN file_sha256")
                self.db.execute(f"ALTER TABLE {table} DROP COLUMN file_size_bytes")
            self.db.execute("DROP INDEX lora_eval_samples_encoding_idx")
            self.db.execute("DROP TRIGGER lora_eval_samples_keep_input")

        self.repo.initialize()
        for kind, sid in (("train_sample", self.sid_train), ("eval_sample", sid_eval)):
            response = self.client.get(f"/api/images/{sid}?type={kind}&variant=original")
            self.assertEqual(response.content, self.data)
            self.assertEqual(response.headers["etag"], '"' + metadata(self.data)["file_sha256"] + '"')

        self.repo.initialize()
        for row in (self.repo.lora_samples.get(self.sid_train), lora_eval_samples.sample(self.repo, sid_eval)):
            for field, value in metadata(self.data).items():
                self.assertEqual(row[field], value)
        self.assertEqual(lora_eval_samples.sample(self.repo, sid_eval)["prompt_text"], "教室近景")
        self.assertIn(
            "lora_eval_samples_encoding_idx", {r[1] for r in self.db.execute("PRAGMA index_list(lora_eval_samples)")}
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable evaluation input"), self.db:
            self.db.execute("UPDATE lora_eval_samples SET prompt_text='changed' WHERE id=?", (sid_eval,))
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_reused_step_replaces_old_hash_without_affecting_evaluation(self):
        sid_eval, _ = self.evaluation()
        ev_url = f"/api/images/{sid_eval}?type=eval_sample&variant=original"
        url = f"/api/images/{self.sid_train}?type=train_sample&variant=original"
        first = self.client.get(url)
        tag = first.headers["etag"]
        self.assertEqual(self.client.get(ev_url).content, first.content)
        new = self.path.with_name("next.png")
        Image.new("RGB", (960, 540), "blue").save(new)
        new.replace(self.path)
        data = self.path.read_bytes()
        self.repo.lora_samples.upsert(self.job, 0, [{**self.payload, **metadata(data)}])
        response = self.client.get(url, headers={"If-None-Match": tag})
        self.assertEqual((response.status_code, response.content), (200, data))
        self.assertNotEqual(response.headers["etag"], tag)
        self.assertEqual(self.client.get(ev_url, headers={"If-None-Match": tag}).status_code, 304)
        self.path.unlink()
        self.assertEqual(self.client.get(url, headers={"If-None-Match": "*"}).status_code, 404)

    def test_legacy_aliases_have_same_etag_and_cannot_escape_source(self):
        sid_eval, path = self.evaluation()
        for url in (
            f"/api/loras/samples/{self.sid_train}/image",
            f"/api/loras/evaluations/samples/{sid_eval}/image",
        ):
            response = self.client.get(url)
            self.assertEqual(response.content, self.data)
            hit = self.client.get(url, headers={"If-None-Match": response.headers["etag"]})
            self.assertEqual(hit.status_code, 304)
        self.repo.lora_samples.upsert(self.job, 0, [{**self.payload, "image_path": str(path)}])
        train = f"/api/images/{self.sid_train}?type=train_sample"
        self.assertEqual(self.client.get(train, headers={"If-None-Match": "*"}).status_code, 404)
        path.unlink()
        self.assertEqual(
            self.client.get(f"/api/images/{sid_eval}?type=eval_sample&variant=thumbnail").status_code, 404
        )
