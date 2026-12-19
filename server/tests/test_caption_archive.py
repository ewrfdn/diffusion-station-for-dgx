import json
import stat
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.schemas.llm import ConfiguredModel
from server.app.schemas.prompts import PromptTemplateInput
from server.app.services.worker import TaskWorker
from server.tests.test_caption_controls import _reply
from server.tests.test_caption_soft_delete import _make_settings


def _image(fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (64, 32), color="green").save(buffer, fmt)
    return buffer.getvalue()


def _zip(entries):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return buffer.getvalue()


class TestCaptionArchive(unittest.TestCase):
    url = "/api/tasks/caption-archive"

    def setUp(self):
        self.settings = _make_settings(Path(self.enterContext(tempfile.TemporaryDirectory())).resolve())
        self.uploads = self.settings.output_roots[0] / "caption-uploads"
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        self.app = create_app(self.settings)
        with patch.object(TaskWorker, "start", autospec=True, return_value=None) as start:
            self.client = self.enterContext(TestClient(self.app))
            self.worker = start.call_args.args[0]
        self.client.headers.update({"Authorization": f"Bearer {self.settings.token}"})
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "model", "test", id=1)
        self.enterContext(patch.object(self.app.state.llm, "resolve", return_value=model))
        self.collection = self.app.state.captions.save_collection(name="上传测试")["id"]
        template = self.app.state.prompts.create(PromptTemplateInput(name="模板", content="描述图片"))
        self.params = {"template_id": template.id, "remark": "  压缩包  ", "tags": ["街景"], "concurrency": 2}
        self.png = _image()
        self.valid = _zip([("folder/image.png", self.png)])

    def upload(self, data, *, filename="图片.ZIP", **fields):
        return self.client.post(
            self.url,
            data={"collection_id": self.collection, "params": json.dumps(self.params), **fields},
            files={"archive": (filename, data, "application/zip")},
        )

    def assert_no_import(self):
        self.assertFalse(self.uploads.exists() and list(self.uploads.iterdir()))
        self.assertEqual(self.app.state.tasks.list(), [])

    def test_upload_to_caption_worker_and_collection(self):
        files = {"街景/01.PNG": self.png, "夜景/01.PNG": self.png, "02.jpeg": _image("JPEG"), "03.webp": _image("WEBP")}
        archive = _zip([
            ("街景/", b""), *files.items(), ("02.json", b"{}"), ("notes.txt", b"notes"),
            ("__MACOSX/ignored.jpg", b"metadata"), ("街景/._01.PNG", b"metadata"),
        ])
        reference = self.settings.db_path.parent / "source.png"
        reference.write_bytes(self.png)
        self.params["references"] = [{"source": str(reference), "description": "参考图"}]
        response = self.upload(archive)
        self.assertEqual(response.status_code, 201, response.text)
        task = response.json()
        url = f"/api/tasks/{task['id']}"
        source = self.uploads / task["id"]
        self.assertEqual(task["task_type"], "image_caption")
        self.assertEqual(task["collection_id"], self.collection)
        self.assertIsNone(task["source_task_id"])
        self.assertEqual(task["params"]["archive_name"], "图片.ZIP")
        self.assertEqual(task["params"]["remark"], "压缩包")
        self.assertEqual(self.client.get(url + "/references/1").content, self.png)
        self.assertEqual(task["input_dir"], str(source))
        self.assertEqual(task["output_dir"], str(source))
        self.assertEqual(
            {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()},
            files,
        )
        self.client.post(url + "/pause").raise_for_status()
        self.client.post(url + "/resume").raise_for_status()
        calls = []

        def caption(request):
            calls.append(request)
            return _reply("绿色图片")

        with httpx.Client(transport=httpx.MockTransport(caption)) as http:
            self.assertTrue(self.worker.poll_caption(http_client=http))
            self.assertEqual(self.client.get(url).json()["status"], "succeeded")
            self.client.post(url + "/relabel").raise_for_status()
            self.assertTrue(self.worker.poll_caption(http_client=http))
        self.assertEqual(len(calls), len(files))
        body = json.loads(calls[0].content)
        system = body["messages"][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("描述图片", system["content"])
        self.assertIn("多角色不同画风同框", system["content"])
        self.assertIn('"additionalProperties"', system["content"])
        self.assertNotIn("# 动漫画风标注与评分", system["content"])
        self.assertEqual(body["response_format"]["type"], "json_schema")
        output = body["response_format"]["json_schema"]
        self.assertIs(output["strict"], True)
        self.assertEqual(output["schema"]["type"], "object")
        self.assertCountEqual(
            output["schema"]["required"],
            ["caption", "fatal_defect", "scores", "total_score", "grade", "decision", "reason"],
        )
        self.assertEqual(self.client.get(url).json()["summary"]["reused"], len(files))
        self.client.delete(url).raise_for_status()
        self.assertFalse((self.settings.references_dir / task["id"]).exists())
        items = self.client.get(f"/api/caption-collections/{self.collection}/caption-items").json()["items"]
        self.assertCountEqual([item["rel_path"] for item in items], files)
        for item in items:
            self.assertEqual((item["caption"], item["tags"]), ("绿色图片", ["街景"]))
            self.assertEqual(self.client.get(item["image_url"]).content, files[item["rel_path"]])

    def test_auth_and_caption_request_validation_precede_import(self):
        del self.client.headers["Authorization"]
        self.assertEqual(self.upload(self.valid).status_code, 401)
        self.client.headers.update({"Authorization": f"Bearer {self.settings.token}"})
        for fields in (
            {"params": "not-json"}, {"params": json.dumps({**self.params, "remark": ""})},
            {"params": json.dumps({**self.params, "archive_name": "spoof.zip"})}, {"collection_id": "   "},
        ):
            with self.subTest(fields=fields):
                self.assertEqual(self.upload(self.valid, **fields).status_code, 422)
        self.assertEqual(self.upload(self.valid, source_task_id="unrelated").status_code, 400)
        self.assertEqual(self.upload(self.valid, filename="not.zip.exe").status_code, 400)
        self.assertFalse(self.uploads.exists())
        self.assert_no_import()

    def test_relative_and_legacy_chinese_paths_are_preserved_in_separate_imports(self):
        source_name = "样图.png"
        archives = [
            _zip([("./", b""), ("./子目录/./样图.png", self.png)]),
            _zip([("demo.png", self.png)]).replace(b"demo.png", source_name.encode("gbk")),
            _zip([("sample.png", self.png)]).replace(b"sample.png", source_name.encode("utf-8")),
        ]
        roots = []
        for archive in archives:
            response = self.upload(archive, filename=r"C:\fakepath\test.zip")
            self.assertEqual(response.status_code, 201, response.text)
            self.assertEqual(response.json()["params"]["archive_name"], "test.zip")
            roots.append(Path(response.json()["input_dir"]))
        self.assertEqual(len(set(roots)), len(archives))
        for folder in (roots[0] / "子目录", *roots[1:]):
            self.assertEqual((folder / source_name).read_bytes(), self.png)

    def test_invalid_archives_leave_no_images_or_jobs(self):
        link = ZipInfo("redirect.png")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        encrypted = bytearray(self.valid)
        encrypted[encrypted.index(b"PK\x01\x02") + 8] |= 1
        corrupt = bytearray(self.valid)
        corrupt[corrupt.index(b"PK\x01\x02") + 16] ^= 1
        for data in (
            b"", b"not a zip", _zip([]), _zip([("info.txt", b"text")]),
            bytes(encrypted), bytes(corrupt),
            _zip([("ok.png", self.png), ("bad.jpg", b"not an image")]),
            _zip([("OK.png", self.png), ("ok.PNG", self.png)]),
            _zip([("ok.png", self.png), ("ok.png/sub.png", self.png)]),
            _zip([(link, b"target")]),
        ):
            with self.subTest(size=len(data)):
                result = self.upload(data)
                self.assertIn(result.status_code, (400, 422), result.text)
                self.assert_no_import()

    def test_unsafe_paths_and_link_targets_are_rejected(self):
        for name in (
            "../escape.jpg", "sub/../../escape.jpg", r"..\outside.jpg", "/absolute.jpg", "C:/images/01.jpg",
            "C:relative.jpg", "NUL.png", "file:stream.jpg", ".image-auto-labeling-staging/01.jpg",
        ):
            with self.subTest(name=name):
                response = self.upload(_zip([("ok.png", self.png), (name, self.png)]))
                self.assertEqual(response.status_code, 400, response.text)
                self.assert_no_import()

    def test_limits_and_failed_creation_roll_back(self):
        for setting in ("MAX_ENTRIES", "MAX_IMAGE_BYTES", "MAX_EXTRACTED_BYTES", "MAX_INDEX_BYTES"):
            with self.subTest(limit=setting), patch(f"server.app.services.caption_archive.{setting}", 0):
                self.assertEqual(self.upload(self.valid).status_code, 413)
                self.assert_no_import()
        with patch("server.app.controllers.tasks.MAX_ARCHIVE_BYTES", 10):
            self.assertEqual(self.upload(self.valid).status_code, 413)
            self.assertEqual(self.upload(b"x" * 1024**2).status_code, 413)
            streamed = self.client.post(
                self.url, headers={"content-type": "multipart/form-data; boundary=test"},
                content=iter([b'--test\r\nContent-Disposition: form-data; name="archive"; filename="a.zip"\r\n\r\n',
                              b"x" * 1024**2, b"\r\n--test--\r\n"]),
            )
            self.assertEqual(streamed.status_code, 413)
        self.assertEqual(self.upload(self.valid, collection_id="missing").status_code, 404)
        self.assert_no_import()
        invalid = json.dumps({**self.params, "references": [{"source": "not-a-path"}]})
        self.assertEqual(self.upload(self.valid, params=invalid).status_code, 400)
        self.assert_no_import()

    def test_bad_form_or_unavailable_upload_location_does_not_create_a_job(self):
        self.assertEqual(self.client.post(self.url, json=self.params).status_code, 415)
        bad_form = self.client.post(self.url, files={"archive": ("data.zip", self.valid), "extra": ("b.zip", self.valid)})
        self.assertEqual(bad_form.status_code, 400)
        self.uploads.parent.mkdir(parents=True, exist_ok=True)
        self.uploads.write_text("unrelated file")
        self.assertEqual(self.upload(self.valid).status_code, 409)
        self.assertEqual(self.uploads.read_text(), "unrelated file")
        self.assertEqual(self.app.state.tasks.list(), [])
