import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from server.app.config import read_toml_config
from server.app.llm.scanning import scan_caption_images
from server.app.main import create_app
from server.app.schemas.llm import ConfiguredModel
from server.app.schemas.prompts import PromptTemplateInput
from server.app.schemas.tasks import ExtractedImageRecord, ExtractionParams
from server.app.services.worker import TaskWorker
from server.app.utils.errors import ServiceError
from server.app.utils.hashing import file_hash, perceptual_hash
from server.tests.test_caption_soft_delete import (
    _create_sample_caption_dir,
    _make_settings,
    _seed_caption_task,
)

_ATTRIBUTES = {
    "fatal_defect": False,
    "scores": {"clarity": 4, "cleanliness": 4, "style": 3, "structure": 4, "composition": 3, "information": 3},
    "total_score": 88,
    "grade": "A",
    "decision": "保留",
    "reason": "主体轮廓和手势清晰，背景干净。",
}


def _reply(text: str | None, **fields) -> httpx.Response:
    content = json.dumps({"caption": text, **_ATTRIBUTES, **fields}, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


class TestCaptionWorkerConfig(unittest.TestCase):
    def test_positive_caption_worker_limit_has_no_fixed_ceiling(self) -> None:
        config = Path(self.enterContext(tempfile.TemporaryDirectory())) / "config.toml"
        config.write_text("[workers]\nimage_caption_max_running = 32\n")
        self.assertEqual(read_toml_config(str(config)).image_caption_max_running, 32)
        for invalid in ("0", "-1", "true", "1.5"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "image_caption_max_running"):
                config.write_text(f"[workers]\nimage_caption_max_running = {invalid}\n")
                read_toml_config(str(config))


class TestCaptionControls(unittest.TestCase):
    def setUp(self) -> None:
        settings = _make_settings(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.folder = settings.input_roots[0] / "images"
        self.output = settings.output_roots[0].resolve()
        self.files = _create_sample_caption_dir(self.folder)
        # Keep the real worker, but drive it synchronously with a mock model transport.
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(settings)
        with patch.object(TaskWorker, "start", autospec=True, return_value=None) as start:
            self.client = self.enterContext(TestClient(app))
            self.worker = start.call_args.args[0]
        self.client.headers.update({"Authorization": f"Bearer {settings.token}"})
        self.tasks = app.state.tasks.data
        self.captions = app.state.captions
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "model", "test", id=1)
        self.resolve_model = self.enterContext(patch.object(app.state.llm, "resolve", return_value=model))
        template = app.state.prompts.create(PromptTemplateInput(name="模板", content="描述图片"))
        self.cid = self.captions.save_collection(name="测试集")["id"]
        self.create_body = {
            "collection_id": self.cid,
            "task_type": "image_caption",
            "input_dir": str(self.folder),
            "params": {"template_id": template.id, "concurrency": 32, "remark": "初次标注"},
        }
        created = self.client.post("/api/tasks", json=self.create_body)
        self.assertEqual(created.status_code, 201, created.text)
        self.task_id = created.json()["id"]
        self.url = f"/api/tasks/{self.task_id}"

    def preload(self, *missing):
        samples = [
            (rel, path, sidecar, None if i in missing else text)
            for i, (rel, path, sidecar, text) in enumerate(self.files)
        ]
        _seed_caption_task(self.tasks, self.captions, self.folder, samples, collection_id=self.cid)

    def db_text(self, index):
        return self.captions.list_items(self.task_id)[0][index].caption

    def action(self, name: str, **options) -> dict:
        response = self.client.post(f"{self.url}/{name}", json=options or None)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def poll(self, handler, *, task_id: str | None = None) -> dict:
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            self.assertTrue(self.worker.poll_caption(http_client=http))
        return self.client.get(f"/api/tasks/{task_id or self.task_id}").json()

    def recover_one_pending_item(self) -> int:
        self.preload(0)
        self.tasks.claim("image_caption")
        self.captions.seed_items(self.task_id, *scan_caption_images(self.folder, caption_items=self.captions))
        (item,) = self.captions.list_pending_items(self.task_id)
        self.assertTrue(self.captions.mark_item_running(item.id))
        self.tasks.pause_interrupted_captions()
        self.assertEqual(self.tasks.get(self.task_id).status, "paused")
        return item.id

    def test_manual_caption_creation_requires_trimmed_unicode_remark(self) -> None:
        params = {"template_id": self.create_body["params"]["template_id"]}
        for invalid in (
            {},
            {"remark": None},
            {"remark": ""},
            {"remark": " \t　"},
            {"remark": "🌊" * 21},
            {"remark": 123},
        ):
            with self.subTest(invalid=invalid):
                response = self.client.post(
                    "/api/tasks", json={**self.create_body, "params": {**params, **invalid}}
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn("remark", response.json()["detail"][0]["loc"])
        self.assertEqual([task.id for task in self.tasks.list()], [self.task_id])
        for remark in ("图", "海🌊" * 10):
            response = self.client.post(
                "/api/tasks",
                json={
                    **self.create_body,
                    "params": {**params, "remark": f"　{remark} \t"},
                },
            )
            self.assertEqual(response.status_code, 201, response.text)
            created = response.json()
            self.assertEqual(created["params"]["remark"], remark)
            self.assertEqual(Path(created["input_dir"]), self.folder.resolve())
            self.assertEqual(self.tasks.get(created["id"]).params.remark, remark)
            summaries = self.tasks.list_caption_task_summaries(offset=0, limit=10)
            item = next(row for row in summaries["items"] if row["task_id"] == created["id"])
            self.assertEqual(item["remark"], remark)

    def test_annotation_output_budget_and_legacy_requeue(self) -> None:
        self.assertEqual(self.tasks.get(self.task_id).params.max_output_tokens, 100_000)
        invalid = {**self.create_body["params"], "max_output_tokens": 100_001}
        self.assertEqual(self.client.post("/api/tasks", json={**self.create_body, "params": invalid}).status_code, 422)
        for action in ("resume", "retry", "relabel"):
            self.action("pause")
            with closing(sqlite3.connect(self.tasks.db_path)) as db, db:
                db.execute(
                    "UPDATE tasks SET params_json=json_set(params_json, '$.max_output_tokens', 10240) WHERE id=?",
                    (self.task_id,),
                )
            self.assertEqual(self.tasks.get(self.task_id).params.max_output_tokens, 10_240)
            self.assertEqual(self.action(action)["params"]["max_output_tokens"], 100_000)
        sent = []

        def send(request):
            sent.append(json.loads(request.content)["max_completion_tokens"])
            return _reply("已标注")

        self.assertEqual(self.poll(send)["status"], "succeeded")
        self.assertEqual(sent, [100_000] * len(self.files))

    def test_legacy_task_without_remark_can_resume_and_relabel(self) -> None:
        with closing(sqlite3.connect(self.tasks.db_path)) as db, db:
            db.execute(
                "UPDATE tasks SET params_json = json_remove(params_json, '$.remark') WHERE id = ?", (self.task_id,)
            )
        self.assertFalse(self.client.get(self.url).json()["params"].get("remark"))
        self.action("pause")
        for action in ("resume", "relabel"):
            queued = self.action(action)
            self.assertFalse(queued["params"].get("remark"))
            self.assertEqual(self.poll(lambda _: _reply("不应覆盖"))["status"], "succeeded")

    def test_legacy_snapshot_keeps_its_original_text_protocol(self) -> None:
        self.preload(0)
        with closing(sqlite3.connect(self.tasks.db_path)) as db, db:
            db.execute(
                """UPDATE tasks SET params_json=json_set(
                       json_remove(params_json, '$.snapshot.annotation_schema'), '$.snapshot.system_prompt', ?
                   ) WHERE id=?""",
                ("原始模板", self.task_id),
            )
        requests = []

        def send(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "旧任务的正文"}}]})

        self.assertEqual(self.poll(send)["status"], "succeeded")
        self.assertNotIn("response_format", requests[0])
        self.assertEqual(requests[0]["messages"][0]["content"], "原始模板")
        self.assertEqual(self.db_text(0), "旧任务的正文")

    def test_same_collection_reuses_rows_and_separates_task_progress(self) -> None:
        self.preload(0)
        first = self.poll(lambda _: _reply("新生成"))["summary"]
        self.assertEqual(
            (first["images_total"], first["succeeded"], first["reused"], first["calls_total"]), (4, 4, 3, 1)
        )
        self.assertNotIn("skipped", first)
        url = self.url + "/caption-items"
        for invalid in ("skipped", "reused"):
            self.assertEqual(self.client.get(url, params={"status": invalid}).status_code, 422)
        page = self.client.get(url, params={"status": "succeeded"}).json()
        self.assertEqual(
            page["counts"],
            {
                "active_total": 4,
                "deleted_total": 0,
                "succeeded": 4,
                "pending": 0,
                "running": 0,
                "failed": 0,
            },
        )
        self.assertEqual(page["total"], 4)
        items = page["items"]

        created = self.client.post("/api/tasks", json=self.create_body)
        self.assertEqual(created.status_code, 201, created.text)
        other_id = created.json()["id"]
        model = Mock(return_value=_reply("不应调用"))
        other = self.poll(model, task_id=other_id)["summary"]
        self.assertEqual(
            (other["images_total"], other["succeeded"], other["reused"], other["calls_total"]), (4, 4, 4, 0)
        )
        copies = self.client.get(f"/api/tasks/{other_id}/caption-items", params={"status": "succeeded"}).json()[
            "items"
        ]
        self.assertEqual([r["id"] for r in items], [r["id"] for r in copies])
        self.assertTrue(all(r["status"] == "active" and r["processing_status"] == "succeeded" for r in copies))
        with closing(sqlite3.connect(self.tasks.db_path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM caption_items").fetchone()[0], 4)
        self.action("relabel")
        repeated = self.poll(model)["summary"]
        self.assertEqual((repeated["succeeded"], repeated["reused"], repeated["calls_total"]), (4, 4, 1))
        current = self.client.get(url).json()["items"]
        self.assertEqual({row["path"]: row["id"] for row in current}, {row["path"]: row["id"] for row in items})
        model.assert_not_called()

    def test_caption_from_extraction_checks_status_path_and_deletion(self) -> None:
        video = self.tasks.create(self.folder, self.output, ExtractionParams(frame_interval=30))
        result = self.output / video.id
        _create_sample_caption_dir(result)
        body = {**self.create_body, "source_task_id": video.id, "input_dir": str(result)}
        self.assertEqual(self.client.post("/api/tasks", json=body).status_code, 409)
        self.tasks.claim("video_extract")
        self.assertEqual(self.client.post("/api/tasks", json=body).status_code, 409)
        self.tasks.finish(video.id, {"images_total": 4}, result)

        success = self.client.post("/api/tasks", json=body)
        self.assertEqual(success.status_code, 201, success.text)
        task = success.json()
        self.assertEqual((task["input_dir"], task["output_dir"]), (str(result), str(result)))
        self.assertEqual(task["params"]["remark"], "初次标注")
        for mismatch in ({"source_task_id": task["id"]}, {"input_dir": str(result / "sub")}):
            response = self.client.post("/api/tasks", json={**body, **mismatch})
            self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.client.delete(f"/api/tasks/{video.id}").status_code, 409)
        self.client.post(f"/api/tasks/{task['id']}/pause").raise_for_status()
        self.tasks.begin_delete(video.id)
        self.assertEqual(self.client.post("/api/tasks", json=body).status_code, 409)
        self.tasks.finish_delete(video.id)
        self.assertEqual(self.client.post("/api/tasks", json=body).status_code, 404)
        self.assertCountEqual([t.id for t in self.tasks.list()], [self.task_id, task["id"]])

    def test_caption_from_extraction_rejects_stale_result_directory(self) -> None:
        video = self.tasks.create(self.folder, self.output, ExtractionParams(frame_interval=30))
        self.tasks.claim("video_extract")
        # A stored directory can still exist but no longer belong to this extraction.
        stale = self.output / "old"
        _create_sample_caption_dir(stale)
        self.tasks.finish(video.id, {"images_total": 4}, stale)
        response = self.client.post(
            "/api/tasks",
            json={
                **self.create_body,
                "source_task_id": video.id,
                "input_dir": str(stale),
            },
        )
        self.assertEqual(response.status_code, 404, response.text)

    def test_pause_before_scan_and_validate_controls(self) -> None:
        for name in ("resume", "retry", "relabel"):
            self.assertEqual(self.client.post(f"{self.url}/{name}").status_code, 409)
            for invalid in (0, -1, 1.5, True, "2"):
                response = self.client.post(f"{self.url}/{name}", json={"concurrency": invalid})
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.client.post("/api/tasks/missing/pause").status_code, 404)
        self.assertEqual(self.action("pause")["status"], "paused")
        self.tasks.initialize()
        self.assertIsNone(self.tasks.claim("image_caption"))
        self.assertEqual(self.client.get("/api/llm-calls").json()["tasks"][0]["task_status"], "paused")
        self.assertEqual(self.action("resume")["params"]["concurrency"], 32)
        self.action("pause")
        queued = self.action("relabel", concurrency=512)
        self.assertEqual(queued["params"]["concurrency"], 512)
        self.assertIs(queued["params"]["overwrite"], False)
        self.preload()
        task = self.poll(lambda _: _reply("不应覆盖"))
        self.assertEqual((task["summary"]["succeeded"], task["summary"]["reused"]), (4, 4))
        self.assertEqual(task["summary"]["calls_total"], 0)
        self.assertEqual(self.client.post(self.url + "/pause").status_code, 409)
        self.tasks.begin_delete(self.task_id)
        self.assertEqual(self.client.post(self.url + "/relabel").status_code, 409)

    def test_startup_pauses_interrupted_captions_and_recovers_unfinished_items(self) -> None:
        running = self.tasks.claim("image_caption")
        self.preload(2, 3)
        self.captions.seed_items(running.id, *scan_caption_images(self.folder, caption_items=self.captions))
        items, _ = self.captions.list_items(running.id)
        self.captions.finish_item(items[0].id, "succeeded", caption=items[0].caption)
        self.assertTrue(self.captions.mark_item_running(items[2].id))
        self.tasks.update_summary(running.id, self.captions.summarize_task(running.id))
        pausing = self.tasks.create(
            self.folder,
            self.folder,
            running.params,
            task_type="image_caption",
            collection_id=self.captions.save_collection(name="其他")["id"],
        )
        self.tasks.claim("image_caption", exclude_ids=[running.id])
        self.assertEqual(self.client.post(f"/api/tasks/{pausing.id}/pause").json()["status"], "pausing")
        waiting = self.tasks.create(
            self.folder,
            self.folder,
            running.params,
            task_type="image_caption",
            collection_id=self.captions.save_collection(name="其他")["id"],
        )

        # Start the worker without scheduling any jobs against the recovered queue.
        with patch("server.app.services.worker.BackgroundScheduler", autospec=True):
            self.worker.start()
        paused = self.tasks.get(running.id)
        self.assertEqual(paused.status, "paused")
        self.assertEqual(paused.summary["running"], 0)
        self.assertEqual(paused.summary["pending"], 2)
        after, _ = self.captions.list_items(running.id)
        self.assertEqual(
            [item.processing_status for item in after], ["succeeded", "succeeded", "pending", "pending"]
        )
        self.assertEqual(self.tasks.get(pausing.id).status, "paused")
        self.assertEqual(self.tasks.get(waiting.id).status, "pending")
        self.assertEqual(self.tasks.claim("image_caption").id, waiting.id)
        self.assertEqual(self.action("resume", concurrency=128)["params"]["concurrency"], 128)

    def test_resume_reuses_caption_added_while_paused_after_restart(self) -> None:
        item_id = self.recover_one_pending_item()
        sidecar = self.files[0][2]
        saved = json.dumps({"caption": "已补充标注", "tags": ["scene"]}).encode()
        sidecar.write_bytes(saved)
        self.captions.edit_caption(self.task_id, item_id, "已补充标注", None)
        self.action("resume")
        done = self.poll(lambda _: _reply("不应覆盖"))
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["summary"]["calls_total"], 0)
        item = self.captions.get_item(self.task_id, item_id)
        self.assertEqual((item.processing_status, item.caption), ("succeeded", "已补充标注"))
        self.assertEqual((done["summary"]["succeeded"], done["summary"]["reused"]), (4, 4))
        self.assertEqual(sidecar.read_bytes(), saved)

    def test_stale_model_result_preserves_manual_caption_and_attributes(self) -> None:
        item_id = self.recover_one_pending_item()
        stale = self.captions.list_pending_items(self.task_id)
        edited = self.captions.edit_caption(self.task_id, item_id, "人工修订", None, attribute={"source": "manual"})
        self.action("resume")
        with patch.object(self.captions, "list_pending_items", return_value=stale):
            done = self.poll(lambda _: _reply("过期结果"))
        self.assertEqual((done["status"], done["summary"]["failed"]), ("failed", 1))
        item = self.captions.get_item(self.task_id, item_id)
        self.assertEqual(
            (item.caption, item.attribute, item.revision), (edited.caption, edited.attribute, edited.revision)
        )

    def test_restoring_pending_item_after_completion_allows_manual_resume(self) -> None:
        item_id = self.recover_one_pending_item()
        url = f"{self.url}/caption-items/{item_id}"
        self.client.delete(url).raise_for_status()
        self.action("resume")
        self.assertEqual(self.poll(lambda _: _reply("不应处理"))["status"], "succeeded")
        self.client.post(url + "/restore").raise_for_status()
        paused = self.tasks.get(self.task_id)
        self.assertEqual(paused.status, "paused")
        self.assertEqual(paused.summary["pending"], 1)
        self.assertIsNone(self.tasks.claim("image_caption"))
        self.action("resume")
        done = self.poll(lambda _: _reply("补标"))
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["summary"]["calls_total"], 1)
        self.assertEqual(self.captions.get_item(self.task_id, item_id).caption, "补标")

    def test_pause_drains_inflight_then_resume_only_pending(self) -> None:
        self.preload(0, 1, 2, 3)
        self.action("pause")
        self.assertEqual(self.action("resume", concurrency=2)["status"], "pending")
        warmed = Event()
        in_flight = Barrier(3, timeout=10)
        release = Event()

        def model_request(_):
            if not warmed.is_set():
                warmed.set()
                return _reply("预热")
            if not release.is_set():
                in_flight.wait()
                release.wait(10)
            return _reply("暂停前已发出")

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.poll, model_request)
            try:
                in_flight.wait()
                self.assertEqual(self.action("pause")["status"], "pausing")
                self.assertEqual(self.client.delete(self.url).status_code, 409)
                items, _ = self.captions.list_items(self.task_id)
                self.assertEqual(self.client.delete(f"{self.url}/caption-items/{items[0].id}").status_code, 409)
                for name in ("resume", "retry", "relabel"):
                    self.assertEqual(self.client.post(f"{self.url}/{name}").status_code, 409)
            finally:
                release.set()
            paused = future.result()

        self.assertEqual(paused["status"], "paused")
        self.assertIsNone(paused["finished_at"])
        self.assertEqual(paused["summary"]["succeeded"], 3)
        self.assertEqual(paused["summary"]["pending"], 1)
        self.assertEqual(paused["summary"]["running"], 0)
        self.assertIsNone(self.tasks.claim("image_caption"))
        self.assertEqual(self.action("resume", concurrency=1)["params"]["concurrency"], 1)
        done = self.poll(lambda _: _reply("续跑"))
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["summary"]["calls_total"], 4)
        items = self.client.get(self.url + "/caption-items").json()["items"]
        self.assertEqual([item["caption"] for item in items], ["预热", "暂停前已发出", "暂停前已发出", "续跑"])

    def test_pause_during_warmup_suppresses_automatic_retries(self) -> None:
        self.preload(0)

        def rate_limited(_):
            self.action("pause")
            return httpx.Response(429, headers={"Retry-After": "0"})

        paused = self.poll(rate_limited)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["summary"]["calls_total"], 1)
        self.assertEqual(paused["summary"]["pending"], 1)
        self.action("resume")
        done = self.poll(lambda _: _reply("再次请求"))
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["summary"]["calls_total"], 2)

    def test_graceful_shutdown_pauses_remaining_work(self) -> None:
        self.preload(0, 1)

        def shutdown(_):
            self.worker.shutdown()
            return _reply("停机前的结果")

        paused = self.poll(shutdown)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["summary"]["succeeded"], 3)
        self.assertEqual(paused["summary"]["pending"], 1)
        self.assertIsNone(self.tasks.claim("image_caption"))

    def seed_failed_and_unfinished_items(self):
        self.tasks.claim("image_caption")
        self.preload(0, 1, 2)
        self.captions.seed_items(self.task_id, *scan_caption_images(self.folder, caption_items=self.captions))
        items, _ = self.captions.list_items(self.task_id)
        self.captions.finish_item(items[0].id, "failed", error="请求失败")
        self.assertTrue(self.captions.mark_item_running(items[1].id))
        return items

    def test_resume_failed_task_prioritizes_unfinished_then_retries_remaining_failures(self) -> None:
        self.seed_failed_and_unfinished_items()
        self.tasks.finish(self.task_id, self.captions.summarize_task(self.task_id), status="failed")
        queued = self.action("resume", concurrency=48)
        self.assertEqual((queued["status"], queued["params"]["concurrency"]), ("pending", 48))
        summary = queued["summary"]
        self.assertEqual((summary["pending"], summary["running"], summary["failed"]), (2, 0, 1))
        first = self.poll(lambda _: _reply("完成未处理图片"))
        self.assertEqual((first["status"], first["summary"]["calls_total"]), ("failed", 2))
        self.assertIsNone(self.db_text(0))

        queued = self.action("resume", concurrency=1)
        self.assertEqual((queued["summary"]["pending"], queued["summary"]["failed"]), (1, 0))
        done = self.poll(lambda _: _reply("补做失败图片"))
        self.assertEqual((done["status"], done["params"]["concurrency"]), ("succeeded", 1))
        self.assertEqual(done["summary"]["calls_total"], 3)
        self.assertEqual(self.db_text(0), "补做失败图片")

    def test_retry_paused_task_includes_failures_and_unfinished_but_excludes_deleted(self) -> None:
        items = self.seed_failed_and_unfinished_items()
        self.captions.finish_item(items[2].id, "failed", error="已排除的图片")
        self.tasks.pause_interrupted_captions()
        self.client.delete(f"{self.url}/caption-items/{items[2].id}").raise_for_status()
        queued = self.action("retry", concurrency=96)
        self.assertEqual((queued["status"], queued["params"]["concurrency"]), ("pending", 96))
        summary = queued["summary"]
        self.assertEqual(
            (summary["pending"], summary["failed"], summary["succeeded"], summary["reused"]), (2, 0, 1, 1)
        )
        done = self.poll(lambda _: _reply("重试完成"))
        self.assertEqual((done["status"], done["summary"]["calls_total"]), ("succeeded", 2))
        self.assertEqual(self.captions.get_item(self.task_id, items[2].id).processing_status, "failed")
        self.assertIsNone(self.captions.get_item(self.task_id, items[2].id).caption)

    def test_retry_changes_concurrency_without_repeating_generated_or_reused_captions(self) -> None:
        self.preload(0, 1)
        replies = iter([_reply("原标注"), httpx.Response(400)])
        self.assertEqual(self.poll(lambda _: next(replies))["status"], "failed")
        queued = self.action("retry", concurrency=64)
        self.assertEqual(queued["status"], "pending")
        self.assertEqual(queued["params"]["concurrency"], 64)
        self.assertEqual(queued["summary"]["pending"], 1)
        self.assertEqual(queued["summary"]["failed"], 0)
        self.assertEqual(self.poll(lambda _: httpx.Response(400))["status"], "failed")
        self.assertEqual(self.action("retry")["params"]["concurrency"], 64)
        done = self.poll(lambda _: _reply("重试标注"))
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["summary"]["calls_total"], 4)
        self.assertEqual((done["summary"]["succeeded"], done["summary"]["reused"]), (4, 2))
        self.assertEqual(self.db_text(0), "原标注")

    def test_resume_and_retry_switch_models_without_rewriting_call_history(self) -> None:
        self.preload(0, 1)
        requested = []

        def resolve(model_id):
            return replace(self.resolve_model.return_value, id=model_id, model_key=f"model-{model_id}")

        def respond(request):
            requested.append(json.loads(request.content)["model"])
            if len(requested) == 1:
                self.action("pause")
                return _reply("原模型标注")
            return httpx.Response(400) if len(requested) == 2 else _reply("切换后标注")

        self.resolve_model.side_effect = resolve
        paused = self.poll(respond)
        self.assertEqual(paused["status"], "paused")
        resumed = self.action("resume", model_id=2, concurrency=48)
        self.assertEqual((resumed["params"]["model_id"], resumed["params"]["concurrency"]), (2, 48))
        self.assertEqual(self.poll(respond)["status"], "failed")
        retried = self.action("retry", model_id=3, concurrency=72)
        self.assertEqual((retried["params"]["model_id"], retried["params"]["concurrency"]), (3, 72))
        self.action("pause")
        self.assertEqual(self.action("resume")["params"], retried["params"])
        self.assertEqual(self.poll(respond)["status"], "succeeded")
        self.assertEqual(requested, ["model-1", "model-2", "model-3"])
        calls = self.client.get(self.url + "/llm-calls").json()["items"]
        self.assertEqual(
            [(call["model_id"], call["model_key"]) for call in calls],
            [(3, "model-3"), (2, "model-2"), (1, "model-1")],
        )
        self.assertEqual(self.db_text(0), "原模型标注")

    def test_invalid_or_unavailable_model_leaves_task_and_items_unchanged(self) -> None:
        self.preload(0)
        self.assertEqual(self.poll(lambda _: httpx.Response(400))["status"], "failed")
        task = self.tasks.get(self.task_id)
        items = self.captions.list_items(self.task_id)
        self.resolve_model.side_effect = ServiceError(409, "模型已停用")
        for name in ("resume", "retry", "relabel"):
            for invalid in (0, -1, 1.5, True, "2", 2**53):
                response = self.client.post(f"{self.url}/{name}", json={"model_id": invalid, "concurrency": 1})
                self.assertEqual(response.status_code, 422, response.text)
            response = self.client.post(f"{self.url}/{name}", json={"model_id": 9, "concurrency": 1})
            self.assertEqual(response.status_code, 409, response.text)
            self.resolve_model.assert_called_with(9)
            self.assertEqual(self.tasks.get(self.task_id), task)
            self.assertEqual(self.captions.list_items(self.task_id), items)

    def test_only_relabel_accepts_a_strict_boolean_overwrite(self) -> None:
        paused = self.action("pause")
        for invalid in (None, 0, 1, "false", "true", [], {}):
            with self.subTest(value=invalid):
                response = self.client.post(self.url + "/relabel", json={"overwrite": invalid})
                self.assertEqual(response.status_code, 422, response.text)
        for action in ("resume", "retry"):
            response = self.client.post(f"{self.url}/{action}", json={"overwrite": True})
            self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.client.get(self.url).json(), paused)

    def test_relabel_defaults_to_preserving_manual_and_generated_captions_after_overwrite(self) -> None:
        self.action("pause")
        self.assertIs(self.action("relabel", overwrite=True)["params"]["overwrite"], True)
        first = self.poll(lambda _: _reply("原标注"))
        self.assertEqual(first["summary"]["calls_total"], 4)
        items = self.client.get(self.url + "/caption-items").json()["items"]
        self.client.patch(
            f"{self.url}/caption-items/{items[0]['id']}",
            json={
                "expected_caption": "原标注",
                "caption": "人工修订",
            },
        ).raise_for_status()
        self.client.delete(f"{self.url}/caption-items/{items[-1]['id']}").raise_for_status()
        manual, existing, missing, deleted = [file[2] for file in self.files]
        saved = (manual.read_bytes(), existing.read_bytes())
        self.captions.edit_caption(self.task_id, items[2]["id"], "", "原标注")
        missing.unlink()
        deleted.unlink()

        queued = self.action("relabel")
        self.assertIs(queued["params"]["overwrite"], False)
        done = self.poll(lambda _: _reply("补标"))
        self.assertEqual(done["status"], "succeeded")
        summary = done["summary"]
        self.assertEqual((summary["reused"], summary["succeeded"], summary["deleted"]), (2, 3, 1))
        self.assertEqual(summary["calls_total"], 5)
        self.assertEqual((manual.read_bytes(), existing.read_bytes()), saved)
        self.assertEqual(self.db_text(2), "补标")
        self.assertFalse(missing.exists())
        self.assertFalse(deleted.exists())

    def test_relabel_without_overwrite_fills_blank_and_absent_caption_fields(self) -> None:
        self.preload()
        self.assertEqual(self.poll(lambda _: _reply("不应覆盖"))["summary"]["reused"], 4)
        rows = self.captions.list_items(self.task_id)[0]
        with closing(sqlite3.connect(self.tasks.db_path)) as db, db:
            db.executemany(
                "UPDATE caption_items SET caption=? WHERE id=?",
                [(value, row.id) for value, row in zip(("", "  ", None), rows)],
            )
        self.action("relabel")
        done = self.poll(lambda _: _reply("已补充"))
        self.assertEqual((done["summary"]["succeeded"], done["summary"]["reused"]), (4, 1))
        self.assertEqual(done["summary"]["calls_total"], 3)
        self.assertEqual([self.db_text(i) for i in range(3)], ["已补充"] * 3)

    def test_relabel_preserves_database_text_despite_unreadable_sidecars(self):
        self.preload()
        self.poll(lambda _: _reply("不应覆盖"))
        manual = "  保留首尾空白\n"
        item = self.captions.list_items(self.task_id)[0][0]
        self.captions.edit_caption(self.task_id, item.id, manual, item.caption)
        self.files[0][2].write_bytes(b"{")
        self.action("relabel", concurrency=2)
        done = self.poll(lambda _: _reply("不应覆盖"))
        self.assertEqual(done["summary"]["calls_total"], 0)
        self.assertEqual(self.db_text(0), manual)
        self.assertEqual(self.files[0][2].read_bytes(), b"{")

    def test_relabel_overwrites_generated_and_reused_captions_but_keeps_history_and_deletions(self) -> None:
        other = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.preload(0)
        first = self.poll(lambda _: _reply("原标注"))
        self.assertEqual((first["summary"]["succeeded"], first["summary"]["reused"]), (4, 3))
        items = self.client.get(self.url + "/caption-items").json()["items"]
        self.client.delete(f"{self.url}/caption-items/{items[-1]['id']}").raise_for_status()
        excluded = self.files[-1][2].read_bytes()
        (self.folder / "extra.png").write_bytes(self.files[0][1].read_bytes())

        def resolve(model_id):
            return replace(self.resolve_model.return_value, id=model_id, model_key=f"model-{model_id}")

        self.resolve_model.side_effect = resolve
        queued = self.action("relabel", model_id=2, concurrency=2, overwrite=True)
        self.assertEqual(queued["params"]["snapshot"], first["params"]["snapshot"])
        self.assertEqual(queued["params"]["model_id"], 2)
        self.assertEqual(queued["params"]["concurrency"], 2)
        self.assertIs(queued["params"]["overwrite"], True)
        self.assertEqual(queued["summary"]["pending"], 3)
        self.assertEqual(queued["summary"]["reused"], 0)
        self.assertEqual(queued["summary"]["calls_total"], 1)
        requested = []

        def respond(request):
            requested.append(json.loads(request.content)["model"])
            return _reply("新标注")

        done = self.poll(respond)
        self.assertEqual(requested, ["model-2"] * 3)
        self.assertEqual(done["summary"]["succeeded"], 3)
        self.assertEqual(done["summary"]["reused"], 0)
        self.assertEqual(done["summary"]["deleted"], 1)
        self.assertEqual(done["summary"]["calls_total"], 4)
        calls = self.client.get(self.url + "/llm-calls").json()["items"]
        self.assertCountEqual(
            [(call["model_id"], call["model_key"]) for call in calls], [(1, "model")] + [(2, "model-2")] * 3
        )
        self.assertCountEqual(
            [json.loads(call["caption"])["caption"] for call in calls], ["原标注"] + ["新标注"] * 3
        )
        self.assertEqual(self.db_text(0), "新标注")
        self.assertEqual(self.db_text(1), "新标注")
        self.assertEqual(self.files[-1][2].read_bytes(), excluded)
        self.assertFalse((self.folder / "extra.json").exists())
        self.assertEqual(self.captions.list_items(other, query="新标注")[1], 0)
        self.assertEqual(self.captions.list_calls(other)[1], 0)
        preserved = self.action("relabel")
        self.assertEqual(preserved["params"]["model_id"], 2)
        self.assertIs(preserved["params"]["overwrite"], False)

    def test_failed_relabel_retains_caption_and_call_history(self) -> None:
        sidecar = self.files[0][2]
        self.preload(0)
        self.assertEqual(self.poll(lambda _: _reply("原标注"))["status"], "succeeded")
        saved = sidecar.read_bytes()
        original = self.client.get(self.url + "/llm-calls").json()["items"][0]
        self.action("relabel", overwrite=True)
        self.action("pause")
        self.assertIs(self.action("resume")["params"]["overwrite"], True)
        self.assertEqual(self.poll(lambda _: httpx.Response(400))["status"], "failed")
        item = self.captions.get_item(self.task_id, original["item_id"])
        self.assertEqual((item.processing_status, item.caption), ("failed", "原标注"))
        self.assertEqual(sidecar.read_bytes(), saved)
        calls = self.client.get(f"{self.url}/llm-calls?item_id={item.id}").json()["items"]
        self.assertEqual([call["status"] for call in calls], ["failed", "succeeded"])
        self.assertEqual(calls[1], original)
        self.assertIs(self.action("retry")["params"]["overwrite"], True)
        self.assertEqual(self.poll(lambda _: _reply("重试后覆盖"))["status"], "succeeded")
        self.assertEqual(self.db_text(0), "重试后覆盖")

    def test_schema_failure_preserves_data_and_valid_null_result_replaces_it(self) -> None:
        self.preload(0)
        self.assertEqual(self.poll(lambda _: _reply("原标注"))["status"], "succeeded")
        (item,), total = self.captions.list_items(self.task_id, min_total_score=88)
        self.assertEqual((total, item.caption, item.attribute), (1, "原标注", _ATTRIBUTES))
        call = self.client.get(self.url + "/llm-calls").json()["items"][0]
        self.assertEqual(json.loads(call["caption"]), {"caption": "原标注", **_ATTRIBUTES})
        edited = self.captions.edit_caption(
            self.task_id, item.id, None, item.caption, attribute={**item.attribute, "source": "manual"}
        )

        self.action("relabel", overwrite=True)
        done = self.poll(lambda _: _reply("错误标注", image_id=123))
        self.assertEqual((done["status"], done["summary"]["failed"]), ("failed", len(self.files)))
        calls, _ = self.captions.list_calls(self.task_id, item_id=item.id)
        self.assertEqual([record.status for record in calls], ["failed", "succeeded"])
        self.assertIsNone(calls[0].caption)
        failed = self.captions.get_item(self.task_id, item.id)
        self.assertEqual(
            (failed.caption, failed.attribute, failed.revision), ("原标注", edited.attribute, edited.revision)
        )
        self.assertTrue(failed.last_error)

        unreadable = {
            "fatal_defect": None,
            "scores": dict.fromkeys(_ATTRIBUTES["scores"]),
            "total_score": None,
            "grade": None,
            "decision": "复核",
            "reason": "图片解码失败。",
        }
        self.action("retry")
        self.assertEqual(self.poll(lambda _: _reply(None, **unreadable))["status"], "succeeded")
        saved = self.captions.get_item(self.task_id, item.id)
        self.assertIsNone(saved.caption)
        self.assertEqual(saved.attribute, {"source": "manual", **unreadable})
        self.assertEqual((saved.revision, saved.tags), (edited.revision + 1, edited.tags))

    def test_relabel_can_switch_a_legacy_task_to_a_new_template_and_model(self) -> None:
        self.action("pause")
        self.task_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.url = f"/api/tasks/{self.task_id}"
        old = self.action("relabel", overwrite=True)["params"]
        self.assertIsNone(old["snapshot"].get("annotation_schema"))
        plain = {"choices": [{"message": {"content": "旧标注"}}]}
        self.assertEqual(self.poll(lambda _: httpx.Response(200, json=plain))["status"], "succeeded")

        template = self.client.app.state.prompts.create(
            PromptTemplateInput(name="光影", role="user", content="仅描述可见光影")
        )
        self.resolve_model.return_value = replace(self.resolve_model.return_value, id=2, model_key="model-2")
        params = self.action("relabel", template_id=template.id, model_id=2, concurrency=1, overwrite=True)["params"]
        self.assertEqual((params["template_id"], params["model_id"], params["concurrency"]), (template.id, 2, 1))
        snapshot = params["snapshot"]
        self.assertEqual((snapshot["template_name"], snapshot["prompt_role"]), ("光影", "user"))
        self.assertIn("仅描述可见光影", snapshot["system_prompt"])
        self.assertIn("多角色不同画风同框", snapshot["system_prompt"])
        self.assertIn("caption", snapshot["annotation_schema"]["required"])

        send = Mock(side_effect=lambda _: _reply("新标注"))
        self.assertEqual(self.poll(send)["status"], "succeeded")
        request = json.loads(send.call_args.args[0].content)
        self.assertEqual(request["model"], "model-2")
        self.assertEqual(request["messages"][0], {"role": "user", "content": snapshot["system_prompt"]})
        self.assertEqual(request["response_format"]["type"], "json_schema")
        calls, _ = self.captions.list_calls(self.task_id)
        self.assertCountEqual(
            [(c.template_id, c.model_id) for c in calls], [(old["template_id"], 1), (template.id, 2)] * len(self.files)
        )

    def test_reselecting_same_template_refreshes_only_the_prompt_snapshot(self) -> None:
        self.action("pause")
        reference = self.folder.parent / "reference.png"
        reference.write_bytes(self.files[0][1].read_bytes())
        params = {**self.create_body["params"], "references": [{"source": str(reference), "description": "角色"}]}
        created = self.client.post("/api/tasks", json={**self.create_body, "params": params})
        created.raise_for_status()
        self.url = f"/api/tasks/{created.json()['id']}"
        original = self.action("pause")["params"]
        reference.unlink()
        self.client.app.state.prompts.update(
            original["template_id"], PromptTemplateInput(name="新版", role="user", content="描述景别")
        )
        self.assertEqual(self.action("relabel")["params"], original)
        self.action("pause")
        refreshed = self.action("relabel", template_id=original["template_id"])["params"]
        snapshot = refreshed["snapshot"]
        self.assertEqual((snapshot["template_name"], snapshot["prompt_role"]), ("新版", "user"))
        self.assertIn("描述景别", snapshot["system_prompt"])
        self.assertEqual(snapshot["references"], original["snapshot"]["references"])
        self.assertEqual(refreshed, {**original, "snapshot": snapshot})

    def test_prompt_template_types_and_legacy_updates(self) -> None:
        path = "/api/prompt-templates"
        body = {"name": "构图", "content": "比较同词候选", "role": "user"}
        self.assertEqual(self.client.post(path, json={**body, "template_type": "other"}).status_code, 422)
        self.assertEqual(self.client.get(path + "?template_type=other").status_code, 422)
        created = self.client.post(path, json={**body, "template_type": "dpo"})
        self.assertEqual(created.status_code, 201, created.text)
        template = created.json()
        self.assertEqual(template["template_type"], "dpo")
        self.assertEqual(self.client.get(path + "?template_type=dpo").json(), [template])
        caption, = self.client.get(path + "?template_type=caption").json()
        self.assertEqual(caption["template_type"], "caption")
        self.assertEqual(caption["task_count"], 1)
        self.assertCountEqual(self.client.get(path).json(), [template, caption])
        url = f"{path}/{template['id']}"
        updated = self.client.put(url, json={**body, "content": "优先构图"})
        self.assertEqual(updated.json()["template_type"], "dpo")
        self.assertEqual(self.client.put(url, json={**body, "template_type": "caption"}).status_code, 409)
        self.assertEqual(self.client.get(url).json(), updated.json())
        # Even a failed model review has a task history that protects its template.
        with closing(sqlite3.connect(self.tasks.db_path)) as db, db:
            db.execute("""
                INSERT INTO tasks(id,task_type,status,input_dir,output_dir,params_json,created_at,created_by)
                VALUES ('review','model_review','failed','in','out',?,'now','admin')
            """, (json.dumps({"template_id": template["id"]}),))
        self.assertEqual(self.client.get(url).json()["task_count"], 1)
        self.assertEqual(self.client.delete(url).status_code, 409)

    def test_dpo_template_rejected_for_caption_creation_and_relabel(self) -> None:
        template = self.client.app.state.prompts.create(
            PromptTemplateInput(name="偏好", template_type="dpo", content="比较候选")
        )
        params = {**self.create_body["params"], "template_id": template.id}
        self.resolve_model.reset_mock()
        create = self.client.post("/api/tasks", json={**self.create_body, "params": params})
        self.assertEqual(create.status_code, 422, create.text)
        self.resolve_model.assert_not_called()
        self.assertEqual([t.id for t in self.tasks.list()], [self.task_id])
        self.action("pause")
        before = self.tasks.get(self.task_id)
        relabel = self.client.post(self.url + "/relabel", json={"template_id": template.id, "overwrite": True})
        self.assertEqual(relabel.status_code, 422, relabel.text)
        self.assertEqual(self.tasks.get(self.task_id), before)

    def test_invalid_relabel_template_preserves_task_and_progress(self) -> None:
        self.poll(lambda _: _reply("原标注"))
        task = self.tasks.get(self.task_id)
        items = self.captions.list_items(self.task_id)
        for invalid, status in ((0, 422), (True, 422), ("1", 422), (2**53, 422), (999, 404)):
            with self.subTest(template_id=invalid):
                response = self.client.post(
                    self.url + "/relabel", json={"template_id": invalid, "model_id": 2, "overwrite": True}
                )
                self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(self.tasks.get(self.task_id), task)
                self.assertEqual(self.captions.list_items(self.task_id), items)
        for action in ("resume", "retry"):
            self.assertEqual(self.client.post(f"{self.url}/{action}", json={"template_id": 1}).status_code, 422)

    def test_collection_contract_and_recycle_restore(self):
        create = "/api/caption-collections"
        self.assertEqual(self.client.post(create, json={"name": "  "}).status_code, 422)
        group = self.client.post(create, json={"name": "  共享标注  "}).json()
        self.assertEqual((group["name"], group["description"], group["status"]), ("共享标注", "", "active"))
        self.assertEqual(
            self.client.post(
                "/api/tasks", json={k: v for k, v in self.create_body.items() if k != "collection_id"}
            ).status_code,
            422,
        )
        self.assertEqual(self.client.patch(f"{create}/{self.cid}", json={"status": "deleted"}).status_code, 409)
        self.poll(lambda _: _reply("仅保存在数据库"))
        root = f"{create}/{self.cid}"
        rows = self.client.get(root + "/caption-items").json()["items"]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["caption"] == "仅保存在数据库" and r["image_id"] is None for r in rows))
        item_url = f"{root}/caption-items/{rows[0]['id']}"
        result = self.client.patch(
            item_url,
            json={
                "caption": "正文",
                "expected_caption": "仅保存在数据库",
                "expected_revision": rows[0]["revision"],
                "attribute": {"角度": "正面", "count": 2},
                "tags": [" 夜景 ", "人物", "夜景"],
            },
        ).json()
        self.assertEqual(result["tags"], ["夜景", "人物"])
        self.assertEqual(result["attribute"], {"角度": "正面", "count": 2})
        self.assertEqual(
            self.client.patch(
                item_url,
                json={"caption": "过期", "expected_caption": "正文", "expected_revision": rows[0]["revision"]},
            ).status_code,
            409,
        )
        self.client.delete(item_url).raise_for_status()
        self.client.patch(root, json={"status": "deleted"}).raise_for_status()
        self.assertEqual(self.client.post("/api/tasks", json=self.create_body).status_code, 409)
        self.assertEqual(self.client.get(root + "/caption-items").status_code, 409)
        self.assertEqual(self.client.get(self.url + "/caption-items").status_code, 409)
        self.client.patch(root, json={"status": "active"}).raise_for_status()
        self.assertEqual(self.client.get(root + "/caption-items", params={"status": "deleted"}).json()["total"], 1)
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.get(root + "/caption-items").json()["total"], 3)
        self.client.post(item_url + "/restore").raise_for_status()
        self.assertEqual(self.client.get(item_url).json()["caption"], "正文")
        self.assertIn(self.client.delete(root).status_code, (404, 405))

    def _extraction(self, count):
        video = self.tasks.create(
            self.folder, self.output, ExtractionParams(frame_interval=10, tags=["动画", "夜景"])
        )
        result = self.output / video.id
        rows = _create_sample_caption_dir(result)
        self.tasks.claim("video_extract")
        self.tasks.finish(
            video.id,
            {"images_total": count},
            result,
            images=[
                ExtractedImageRecord(
                    video="a.mp4",
                    video_dir="a",
                    frame_index=i,
                    rel_path=rel,
                    path=str(path),
                    phash=perceptual_hash(path),
                    file_sha256=file_hash(path),
                    width=512,
                    height=320,
                    file_size=path.stat().st_size,
                    tags=["动画", "夜景"],
                )
                for i, (rel, path, _, _) in enumerate(rows[:count])
            ],
        )
        return video.id, result

    def test_source_restricts_hash_lookup_manual_matches_globally_and_unlinked_is_allowed(self):
        self.action("pause")
        first, folder = self._extraction(1)
        self._extraction(2)
        (folder / "01.png").rename(folder / "moved.png")
        body = {**self.create_body, "params": {**self.create_body["params"], "tags": ["夜景", "人物", "人物"]}}
        response = self.client.post("/api/tasks", json={**body, "input_dir": str(folder), "source_task_id": first})
        response.raise_for_status()
        tid = response.json()["id"]
        self.assertEqual(self.tasks.get(tid).source_task_id, first)
        done = self.poll(lambda _: _reply("已标注"), task_id=tid)
        self.assertEqual((done["summary"]["unmatched"], done["summary"]["calls_total"]), (3, 1))
        items, total = self.captions.list_items(tid)
        self.assertEqual(total, 1)
        self.assertIsNotNone(items[0].image_id)
        self.assertEqual(items[0].rel_path, "moved.png")
        self.assertEqual(items[0].tags, ["动画", "夜景", "人物"])
        self.assertFalse((folder / "moved.json").exists())
        manual = self.client.post("/api/tasks", json=body).json()
        done = self.poll(lambda _: _reply("独立"), task_id=manual["id"])
        self.assertEqual(done["summary"]["succeeded"], 4)
        (ambiguous, linked, standalone, other), _ = self.captions.list_items(manual["id"])
        self.assertIsNone(ambiguous.image_id)
        self.assertIsNotNone(linked.image_id)
        self.assertEqual(linked.tags, ["动画", "夜景", "人物"])
        self.assertIsNone(standalone.image_id)
        self.assertEqual(other.tags, ["夜景", "人物"])
        self.assertEqual(other.file_sha256, file_hash(Path(other.path)))
        self.assertEqual(other.phash, perceptual_hash(Path(other.path)))

    def test_collection_serialization_recycle_and_path_conflicts(self):
        next_task = self.client.post("/api/tasks", json=self.create_body).json()["id"]
        self.assertEqual(self.tasks.claim("image_caption").id, self.task_id)
        self.assertIsNone(self.tasks.claim("image_caption"))
        self.captions.seed_items(self.task_id, *scan_caption_images(self.folder, caption_items=self.captions))
        self.tasks.finish(self.task_id, self.captions.summarize_task(self.task_id), status="failed")
        self.client.post(f"/api/tasks/{next_task}/pause").raise_for_status()
        items, _ = self.captions.list_items(self.task_id)
        self.captions.soft_delete_item(self.task_id, items[1].id)
        self.files[0][1].write_bytes(self.files[2][1].read_bytes())
        self.client.post(f"/api/tasks/{next_task}/resume").raise_for_status()
        done = self.poll(lambda _: _reply("新图"), task_id=next_task)
        self.assertEqual((done["summary"]["unmatched"], done["summary"]["succeeded"]), (2, 2))
        self.assertEqual(self.captions.count_items(self.cid).deleted_total, 1)
        self.assertEqual(self.captions.get_item(self.cid, items[0].id).file_sha256, items[0].file_sha256)
        self.assertEqual(self.captions.list_items(self.cid, deleted="all")[1], 4)

    def test_video_only_allows_original_retry(self) -> None:
        video = self.tasks.create(self.folder, self.folder, ExtractionParams(frame_interval=10))
        url = f"/api/tasks/{video.id}"
        self.assertEqual(self.client.post(url + "/pause").status_code, 409)
        self.tasks.claim("video_extract")
        self.tasks.finish(video.id, {}, status="failed")
        for name in ("resume", "relabel", "retry"):
            response = self.client.post(f"{url}/{name}", json={"concurrency": 2})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(self.client.post(f"{url}/{name}", json={"model_id": 1}).status_code, 409)
        self.assertEqual(self.client.post(url + "/retry").json()["status"], "pending")
