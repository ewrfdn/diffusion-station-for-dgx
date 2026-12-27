"""Import real image/annotation pairs through the authenticated collection endpoint."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.schemas.llm import ConfiguredModel
from server.app.schemas.prompts import PromptTemplateInput
from server.app.services.images import register_image
from server.app.services.worker import TaskWorker
from server.app.utils.hashing import perceptual_hash
from server.tests.test_caption_archive import _image, _zip
from server.tests.test_caption_controls import _ATTRIBUTES, _reply
from server.tests.test_caption_soft_delete import _make_settings


def annotation(caption="一座绿色的小屋坐落在山坡上。", **extra):
    return json.dumps({"caption": caption, **_ATTRIBUTES, **extra}, ensure_ascii=False)


class TestCaptionImport(unittest.TestCase):
    url = "/api/caption-collections"

    def setUp(self):
        settings = _make_settings(Path(self.enterContext(tempfile.TemporaryDirectory())).resolve())
        self.uploads = settings.output_roots[0] / "caption-uploads"
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        self.app = create_app(settings)
        with patch.object(TaskWorker, "start", autospec=True, return_value=None) as start:
            self.client = self.enterContext(TestClient(self.app))
            self.worker = start.call_args.args[0]
        self.client.headers.update({"Authorization": f"Bearer {settings.token}"})
        self.db = self.enterContext(closing(sqlite3.connect(settings.db_path)))
        self.png = _image()

    def upload(self, entries, filename="样本.ZIP", **options):
        return self.client.post(
            self.url + "/import", data={"name": " 新集合 ", **options},
            files={"archive": (filename, _zip(entries), "application/zip")},
        )

    def imported(self, entries, **options):
        response = self.upload(entries, **options)
        self.assertEqual(response.status_code, 201, response.text)
        result = response.json()
        collection = result["collection"]
        self.assertIn(collection, self.client.get(self.url).json()["items"])
        self.assertFalse(collection["busy"])
        self.assertEqual(collection["active_total"], result["imported"])
        self.assertEqual(self.app.state.tasks.list(), [])
        return result, f"{self.url}/{collection['id']}/caption-items"

    def assert_clean(self):
        self.assertFalse(self.uploads.exists() and list(self.uploads.iterdir()))
        for table in ("caption_collections", "caption_items", "images", "tasks"):
            self.assertEqual(self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0)

    def test_nested_pairs_are_flattened_without_overwrite_and_extras_remain_queryable(self):
        first = annotation(
            "图 A", tags=[" 城市 ", "城市"], source={"page": 12, "notes": [None, "🌊"]},
            scores={**_ATTRIBUTES["scores"], "custom": 1.5}, attribute={"author": "A"},
            id=123, path="untrusted", status="deleted", phash="spoof",
        )
        second = json.dumps({"caption": "图 B", "attribute": _ATTRIBUTES, "grade": "A", "extra": True})
        result, url = self.imported([
            ("B/画.PNG", self.png), ("B/画.json", second), ("A/多层/画.JSON", "\ufeff" + first),
            ("./A/多层/画.png", self.png), ("画-2.png", self.png), ("画-2.json", annotation("图 C")),
            ("missing.jpg", b"skipped"), ("__MACOSX/a.jpg", b"hidden"), ("notes.txt", "ignore"),
            ("._bad.json", b"metadata"), ("unrelated.json", "not a caption"),
        ], description=" 样例 ")
        self.assertEqual((result["imported"], result["unannotated"], result["skipped"], result["renamed"]),
                         (3, 0, 1, 1))
        collection = result["collection"]
        self.assertEqual((collection["name"], collection["description"]), ("新集合", "样例"))
        source = self.uploads / collection["id"]
        rows = self.client.get(url, params={"min_total_score": 88}).json()
        self.assertEqual((rows["total"], rows["counts"]["succeeded"]), (3, 3))
        self.assertEqual(self.client.get(url, params={"min_total_score": 89}).json()["total"], 0)
        a, b, c = rows["items"]
        self.assertEqual([v["caption"] for v in (a, b, c)], ["图 A", "图 B", "图 C"])
        self.assertEqual({v["rel_path"] for v in (a, b, c)}, {"画.png", "画-3.PNG", "画-2.png"})
        self.assertEqual({p.name for p in source.iterdir()}, {v["rel_path"] for v in (a, b, c)})
        self.assertEqual(a["tags"], ["城市"])
        self.assertEqual(a["attribute"]["source"], {"page": 12, "notes": [None, "🌊"]})
        self.assertEqual(a["attribute"]["scores"]["custom"], 1.5)
        self.assertEqual(a["attribute"]["author"], "A")
        self.assertEqual((a["attribute"]["id"], a["attribute"]["path"]), (123, "untrusted"))
        self.assertEqual(b["attribute"], {**_ATTRIBUTES, "extra": True})
        self.assertEqual(c["attribute"], _ATTRIBUTES)
        for item in (a, b, c):
            self.assertEqual(item["task_id"], collection["id"])
            self.assertEqual(item["processing_status"], "succeeded")
            self.assertEqual(item["attempts"], 0)
            self.assertEqual(item["file_sha256"], hashlib.sha256(self.png).hexdigest())
            self.assertEqual(item["phash"], perceptual_hash(source / item["rel_path"]))
            self.assertEqual(Path(item["path"]), source / item["rel_path"])
            self.assertEqual(self.client.get(item["image_url"]).content, self.png)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT COUNT(content_image_id) FROM caption_items").fetchone()[0], 3)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_unannotated_opt_in_only_and_no_silent_empty_collection(self):
        images = [("a/sub/test.jpg", _image("JPEG")), ("b/test.webp", _image("WEBP"))]
        response = self.upload(images)
        self.assertEqual(response.status_code, 422)
        self.assertIn("允许导入无标注图片", response.text)
        self.assert_clean()
        result, url = self.imported(images, allow_unannotated="true")
        self.assertEqual((result["imported"], result["unannotated"], result["skipped"]), (2, 2, 0))
        rows = self.client.get(url).json()
        self.assertEqual(rows["counts"]["pending"], 2)
        for item in rows["items"]:
            self.assertEqual((item["caption"], item["tags"], item["attribute"]), ("", [], {}))
            self.assertEqual(item["processing_status"], "pending")
        item = rows["items"][0]
        path = f"{url}/{item['id']}"
        edited = self.client.patch(path, json={"expected_caption": "", "caption": "手动补标"})
        self.assertEqual(edited.json()["caption"], "手动补标")
        self.assertEqual(edited.json()["processing_status"], "succeeded")
        self.assertEqual(self.client.get(url).json()["counts"]["pending"], 1)
        cleared = self.client.patch(path, json={"expected_caption": "手动补标", "caption": ""})
        self.assertEqual(cleared.json()["processing_status"], "pending")
        self.assertEqual(self.client.get(url).json()["counts"]["pending"], 2)
        self.client.delete(path).raise_for_status()
        self.assertEqual(self.client.get(url).json()["total"], 1)
        self.client.post(path + "/restore").raise_for_status()
        self.assertEqual(self.client.get(url).json()["total"], 2)

    def test_mixed_and_separate_directories_work_with_dataset_preview(self):
        data = BytesIO()
        Image.new("RGB", (320, 256), color="green").save(data, "PNG")
        result, url = self.imported([
            ("images/Scene.01.png", data.getvalue()), ("labels/scene.01.JSON", annotation(tags=["街景"])),
            ("images/other.png", self.png),
        ], allow_unannotated="true")
        self.assertEqual((result["imported"], result["unannotated"], result["skipped"]), (2, 1, 0))
        self.assertEqual(self.client.get(url, params={"processing_status": "pending"}).json()["total"], 1)
        preview = self.client.post("/api/training/datasets/preview", json={"collection_ids": [result["collection"]["id"]]})
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["valid_count"], 1)
        self.assertEqual(preview.json()["sample_preview"][0]["tags"], ["街景"])
        self.assertEqual(preview.json()["rejected_counts"]["empty_or_short_caption"], 1)
        exported = self.client.post("/api/training/datasets/export", json={
            "display_name": "导入后导出", "preview_snapshot_id": preview.json()["preview_snapshot_id"],
        })
        self.assertEqual(exported.status_code, 201, exported.text)
        self.assertEqual(exported.json()["sample_count"], 1)

    def test_later_caption_job_fills_only_missing_text_and_keeps_imported_attributes(self):
        sample = Path(__file__).resolve().parents[2] / "webui" / "public" / "caption-example.json"
        example = json.loads(sample.read_bytes())
        result, url = self.imported([
            ("sub/first.png", self.png), ("sub/first.json", json.dumps({**example, "custom": [7]})),
            ("sub/second.jpg", _image("JPEG")),
        ], allow_unannotated="true")
        cid = result["collection"]["id"]
        original = self.client.get(url).json()["items"]
        template = self.app.state.prompts.create(PromptTemplateInput(name="模板", content="描述图片"))
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "model", "test", id=1)
        with (
            patch.object(self.app.state.llm, "resolve", return_value=model),
            httpx.Client(transport=httpx.MockTransport(lambda _: _reply("补充的正文"))) as http,
        ):
            task = self.client.post("/api/tasks", json={
                "task_type": "image_caption", "collection_id": cid, "input_dir": str(self.uploads / cid),
                "params": {"template_id": template.id, "remark": "只补空白"},
            })
            self.assertEqual(task.status_code, 201, task.text)
            self.assertTrue(self.worker.poll_caption(http_client=http))
        summary = self.client.get(f"/api/tasks/{task.json()['id']}").json()["summary"]
        self.assertEqual((summary["succeeded"], summary["reused"], summary["calls_total"]), (2, 1, 1))
        first, second = self.client.get(url).json()["items"]
        self.assertEqual([first["id"], second["id"]], [item["id"] for item in original])
        self.assertEqual(first["caption"], example["caption"])
        self.assertEqual(first["attribute"], original[0]["attribute"])
        self.assertEqual(second["caption"], "补充的正文")

    def test_schema_valid_null_caption_still_has_a_complete_annotation(self):
        label = annotation(None, fatal_defect=True, total_score=0, grade="D", decision="排除")
        result, url = self.imported([("bad.png", self.png), ("bad.json", label)])
        self.assertEqual(result["unannotated"], 0)
        row = self.client.get(url).json()["items"][0]
        self.assertIsNone(row["caption"])
        self.assertEqual(row["attribute"]["total_score"], 0)
        self.assertEqual(row["processing_status"], "succeeded")

    def test_invalid_existing_json_cannot_be_bypassed_by_allow_unannotated(self):
        payload = json.loads(annotation())
        invalid = [
            (json.dumps({k: v for k, v in payload.items() if k != key}), key) for key in payload
        ] + [
            (annotation(scores={k: v for k, v in payload["scores"].items() if k != key}), key)
            for key in payload["scores"]
        ] + [
            ("not json", "JSON"), ("[]", "JSON"), (b"\xff", "UTF-8"), (annotation(" "), "caption"),
            (annotation(tags="tag"), "tags"), (annotation(attribute=[]), "attribute"),
            (annotation(attribute={"grade": "S"}), "冲突"), (annotation(total_score=1), "total_score"),
            (annotation(scores={**payload["scores"], "style": True}), "style"),
            ('{"caption":"x",' + annotation()[1:], "重复"), (annotation(extra=float("nan")), "JSON"),
            (annotation(extra=1.5).replace("1.5", "1e999"), "JSON"),
            (annotation(extra=json.loads("[" * 400 + "1" + "]" * 400)), "JSON"),
            (annotation(extra="invalid").replace('"invalid"', r'"\ud800"'), "JSON"),
        ]
        for contents, issue in invalid:
            with self.subTest(issue=issue), patch("server.app.services.caption_import.extract_image") as extract:
                response = self.upload([
                    ("a.png", self.png), ("a.json", annotation()), ("sub/b.png", self.png), ("sub/b.json", contents),
                ], allow_unannotated="true")
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn("sub/b.json", response.text)
                self.assertIn(issue, response.text)
                extract.assert_not_called()
                self.assert_clean()

    def test_ambiguous_or_unsafe_zip_and_bad_images_are_rejected(self):
        for entries in (
            [("x.json", annotation())],
            [("x.png", self.png), ("x.jpg", _image("JPEG")), ("x.json", annotation())],
            [("x.png", self.png), ("a/x.json", annotation()), ("b/x.json", annotation())],
            [("x.png", self.png), ("x.json", annotation()), ("X.JSON", annotation())],
            [("x.png", self.png), ("../x.json", annotation())],
            [("x.png", self.png), ("b.png", b"broken")],
        ):
            with self.subTest(names=[name for name, _ in entries]):
                response = self.upload(entries, allow_unannotated="true")
                self.assertIn(response.status_code, (400, 422), response.text)
                self.assert_clean()

    def test_auth_form_limits_and_failure_after_first_insert(self):
        pairs = [("x.png", self.png), ("x.json", annotation()), ("y.png", self.png), ("y.json", annotation())]
        with patch("server.app.services.caption_import.MAX_JSON_BYTES", 4):
            self.assertEqual(self.upload(pairs).status_code, 413)
        with patch("server.app.services.caption_import.MAX_TOTAL_JSON_BYTES", 4):
            self.assertEqual(self.upload(pairs).status_code, 413)
        self.assertEqual(self.upload(pairs, name=" ").status_code, 422)
        self.assertEqual(self.upload(pairs, allow_unannotated="nope").status_code, 422)
        self.assertEqual(self.upload(pairs, filename="a.zip.exe").status_code, 400)
        self.assertEqual(self.upload(pairs, status="deleted").status_code, 422)
        self.assert_clean()

        def fail_second(db, info):
            if db.execute("SELECT 1 FROM caption_items").fetchone():
                raise sqlite3.IntegrityError("failed")
            return register_image(db, info)

        with patch("server.app.services.caption_collections.register_image", side_effect=fail_second):
            self.assertEqual(self.upload(pairs).status_code, 500)
        self.assert_clean()
        del self.client.headers["Authorization"]
        self.assertEqual(self.upload(pairs).status_code, 401)
        self.assert_clean()
