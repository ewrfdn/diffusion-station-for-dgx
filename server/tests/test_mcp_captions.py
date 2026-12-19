import json
import tempfile
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from PIL import Image

from server.app.mcp_tools.captions import register_caption_tools
from server.app.schemas.tasks import ExtractionParams
from server.app.services.caption_items import CaptionItemService
from server.app.services.directories import DirectoryService
from server.app.services.task_workflow import TaskService
from server.app.services.tasks import TaskDataService
from server.tests.test_caption_soft_delete import (
    _create_sample_caption_dir,
    _make_settings,
    _seed_caption_task,
)


class McpCaptionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = _make_settings(root)
        self.folder = root / "private-path" / "collection"
        self.files = _create_sample_caption_dir(self.folder)
        Image.new("RGBA", (2048, 512)).save(self.files[0][1], icc_profile=b"private-profile")
        self.repo = TaskDataService(settings.db_path)
        self.captions = CaptionItemService(settings.db_path)
        self.repo.initialize()
        self.captions.initialize()
        self.tasks = TaskService(self.repo, DirectoryService(settings), captions=self.captions)
        self.task_id = _seed_caption_task(self.repo, self.captions, self.folder, self.files)
        self.items, _ = self.captions.list_items(self.task_id)
        self.target = {"task_id": self.task_id, "item_id": self.items[0].id}
        self.sidecar = self.files[0][2]
        self.mcp = FastMCP("test", log_level="WARNING")
        register_caption_tools(self.mcp, self.tasks)

    async def test_pagination_filters_and_hidden_items(self):
        _seed_caption_task(self.repo, self.captions, self.folder, self.files)
        self.repo.create(self.folder, self.folder, ExtractionParams(frame_interval=5))
        _, page = await self.mcp.call_tool("list_caption_tasks", {"offset": 1, "limit": 1})
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["items"][0]["collection_name"], "collection")
        self.assertEqual([task["task_id"] for task in page["items"]], [self.task_id])
        self.tasks.soft_delete_caption_item(**self.target)
        _, result = await self.mcp.call_tool("list_caption_items", {
            "task_id": self.task_id, "query": "清晨", "status": "succeeded",
        })
        self.assertEqual(result["counts"]["active_total"], 3)
        self.assertEqual(result["counts"]["succeeded"], 3)
        self.assertNotIn("skipped", result["counts"])
        self.assertNotIn("reused", result["counts"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["item_id"], self.items[3].id)
        self.assertNotIn("private-path", str((page, result)))
        with self.assertRaisesRegex(ToolError, "标注项不存在"):
            await self.mcp.call_tool("review_caption", self.target)
        with self.assertRaises(ToolError):
            await self.mcp.call_tool("list_caption_items", {"task_id": self.task_id, "limit": 51})
        for invalid in ("skipped", "reused"):
            with self.assertRaises(ToolError):
                await self.mcp.call_tool("list_caption_items", {"task_id": self.task_id, "status": invalid})

    async def test_filter_by_full_caption_length_and_edit(self):
        review = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        self.assertEqual(review.structuredContent["caption_chars"], len(self.items[0].caption))
        _, saved = await self.mcp.call_tool("edit_caption", {
            **self.target, "revision": review.structuredContent["revision"], "caption": " \t" + "春" * 300 + "🌸　",
        })
        self.assertEqual(saved["caption_chars"], 301)
        params = {"task_id": self.task_id, "min_caption_chars": 301, "max_caption_chars": 301}
        _, result = await self.mcp.call_tool("list_caption_items", params)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["caption_chars"], 301)
        self.assertEqual(len(result["items"][0]["caption_excerpt"]), 256)
        for invalid in ({"min_caption_chars": -1}, {"max_caption_chars": 300}, {"max_caption_chars": 2.5}):
            with self.assertRaises(ToolError):
                await self.mcp.call_tool("list_caption_items", {**params, **invalid})

    async def test_filter_by_caption_score_in_task_and_collection(self):
        for item, score in zip(self.items, (0, 80, 100)):
            self.tasks.edit_caption_item(
                self.task_id, item.id, caption=item.caption, expected_caption=item.caption,
                attribute={"total_score": score},
            )
        for scope in (self.task_id, self.items[0].collection_id):
            for bounds, scores in (
                ({}, [0, 80, 100, None]),
                ({"max_total_score": 0}, [0]),
                ({"min_total_score": 80}, [80, 100]),
                ({"min_total_score": 80, "max_total_score": 80}, [80]),
                ({"min_total_score": 0, "max_total_score": 100, "query": "窗边"}, [80]),
            ):
                with self.subTest(scope=scope, bounds=bounds):
                    _, result = await self.mcp.call_tool("list_caption_items", {"task_id": scope, **bounds})
                    self.assertEqual(result["total"], len(scores))
                    self.assertEqual([row["total_score"] for row in result["items"]], scores)
        for invalid in (
            {"min_total_score": -1}, {"max_total_score": 101}, {"min_total_score": True},
            {"max_total_score": 2.5}, {"min_total_score": 80, "max_total_score": 79},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                await self.mcp.call_tool("list_caption_items", {"task_id": self.task_id, **invalid})

    async def test_score_fields_merge_with_other_attributes_and_preserve_caption(self):
        original = self.items[0]
        other = _seed_caption_task(self.repo, self.captions, self.folder, self.files[:1])
        metadata = {"decision": "限量保留", "scores": {"style": {"points": 4}}, "flags": ["局部"]}
        self.tasks.edit_caption_item(
            **self.target, caption=original.caption, expected_caption=original.caption,
            tags=["原标签"], attribute={**metadata, "reason": "旧理由"},
        )
        legacy = self.sidecar.read_bytes()
        target = {"task_id": original.collection_id, "item_id": original.id}
        review = await self.mcp.call_tool("review_caption", {**target, "include_image": False})
        score = {"total_score": 89, "grade": "A", "reason": "发束与高光可作局部画法样本，整脸和身体未入画，同类取代表帧。"}
        change = {**target, "revision": review.structuredContent["revision"], **score}
        _, saved = await self.mcp.call_tool("edit_caption", change)
        self.assertNotEqual(saved["revision"], change["revision"])
        self.assertEqual(saved["caption"], original.caption)
        self.assertEqual(saved["tags"], ["原标签"])
        with self.assertRaisesRegex(ToolError, "重新调用 review_caption"):
            await self.mcp.call_tool("edit_caption", change)
        _, page = await self.mcp.call_tool("list_caption_items", {"task_id": self.task_id})
        current = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        for result in (saved, page["items"][0], current.structuredContent):
            self.assertEqual({key: result[key] for key in score}, score)
        self.assertEqual(current.structuredContent["attribute"], {**metadata, **score})
        self.assertEqual(self.captions.list_items(other)[0][0].attribute, {})
        self.assertEqual(self.sidecar.read_bytes(), legacy)

        _, revised = await self.mcp.call_tool("edit_caption", {
            **self.target, "revision": saved["revision"], "reason": "  仅保留代表帧。  ",
        })
        self.assertEqual(revised["reason"], "仅保留代表帧。")
        text = '  {"caption":"原样保留"}\n'
        await self.mcp.call_tool("edit_caption", {
            **self.target, "revision": revised["revision"], "caption": text,
        })
        item = self.captions.get_item(**self.target)
        self.assertEqual(item.caption, text)
        self.assertEqual(item.attribute, {**metadata, **score, "reason": revised["reason"]})

    async def test_score_does_not_overwrite_a_concurrent_workbench_edit(self):
        review = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        edit = self.tasks.edit_caption_item
        original = self.items[0].caption

        def edit_from_workbench_then_save_score(*args, **kwargs):
            # Simulate a workbench save after the MCP read, before its write transaction.
            edit(**self.target, caption=original, expected_caption=original, attribute={"decision": "复核"})
            return edit(*args, **kwargs)

        with (
            patch.object(self.tasks, "edit_caption_item", side_effect=edit_from_workbench_then_save_score),
            self.assertRaisesRegex(ToolError, "标注已变更"),
        ):
            await self.mcp.call_tool("edit_caption", {
                **self.target, "revision": review.structuredContent["revision"], "total_score": 89, "grade": "A",
            })
        self.assertEqual(self.captions.get_item(**self.target).attribute, {"decision": "复核"})

    async def test_score_boundaries_and_invalid_edits_are_atomic(self):
        review = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        revision = review.structuredContent["revision"]
        for score, grade in ((0, "D"), (49, "D"), (50, "C"), (64, "C"), (65, "B"),
                             (79, "B"), (80, "A"), (89, "A"), (90, "S"), (100, "S")):
            _, saved = await self.mcp.call_tool("edit_caption", {
                **self.target, "revision": revision, "total_score": score, "grade": grade, "caption": "新正文",
            })
            self.assertEqual((saved["total_score"], saved["grade"]), (score, grade))
            revision = saved["revision"]
        before = self.captions.get_item(**self.target)
        self.assertEqual(before.caption, "新正文")
        for invalid in (
            {"total_score": -1}, {"total_score": 101}, {"total_score": True}, {"total_score": "95"},
            {"total_score": 99.5}, {"total_score": None}, {"grade": "X"}, {"grade": None},
            {"grade": "A"}, {"total_score": 89}, {"total_score": 65, "grade": "C"},
            {"reason": ""}, {"reason": " \t\n"}, {"reason": "字" * 2001}, {"reason": None},
            {"reason": {"decision": "拒绝"}}, {"caption": None, "reason": "有效理由"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                await self.mcp.call_tool("edit_caption", {
                    **self.target, "revision": revision, "caption": "不得改动", **invalid,
                })
        self.assertEqual(self.captions.get_item(**self.target), before)

    async def test_score_only_preserves_missing_and_empty_captions(self):
        for text in (None, "", "  \t"):
            rel, image, legacy, _ = self.files[0]
            task = _seed_caption_task(self.repo, self.captions, self.folder, [(rel, image, legacy, text)])
            item = self.captions.list_items(task)[0][0]
            target = {"task_id": task, "item_id": item.id}
            review = await self.mcp.call_tool("review_caption", {**target, "include_image": False})
            _, saved = await self.mcp.call_tool("edit_caption", {
                **target, "revision": review.structuredContent["revision"], "total_score": 0,
            })
            self.assertEqual(saved["caption"], text)
            self.assertEqual(saved["caption_chars"], 0)
            self.assertEqual(self.captions.get_item(**target).attribute, {"total_score": 0})

    async def test_clear_caption_updates_only_failed_tasks_in_the_same_collection(self):
        independent = _seed_caption_task(self.repo, self.captions, self.folder, self.files[:1])
        failed_tasks = []
        for size in (1, 2):
            task_id = _seed_caption_task(
                self.repo, self.captions, self.folder, self.files[:size], status="failed",
                collection_id=self.items[0].collection_id,
            )
            items, _ = self.captions.list_items(task_id)
            for item in items:
                self.captions.finish_item(item.id, "failed", task_id=task_id)
            self.repo.refresh_summary(task_id, self.captions.summarize_task(task_id))
            failed_tasks.append(task_id)

        review = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        params = {**self.target, "revision": review.structuredContent["revision"], "caption": ""}
        _, cleared = await self.mcp.call_tool("edit_caption", params)
        self.assertEqual(cleared["caption"], "")
        self.assertEqual(cleared["caption_chars"], 0)
        self.assertNotEqual(cleared["revision"], params["revision"])
        self.assertEqual(cleared["tags"], ["anime"])
        self.assertEqual(self.captions.list_items(independent)[0][0].caption, self.items[0].caption)
        for task_id in [self.task_id, *failed_tasks]:
            _, page = await self.mcp.call_tool("list_caption_items", {"task_id": task_id, "max_caption_chars": 0})
            self.assertEqual(page["total"], 1)
            self.assertEqual(self.captions.get_item(task_id, page["items"][0]["item_id"]).caption, "")
        self.assertNotIn("has_manual_caption", self.repo.get(failed_tasks[0]).summary)
        self.assertTrue(self.repo.get(failed_tasks[1]).summary["has_manual_caption"])

    async def test_review_uses_database_caption_and_bounded_image_without_metadata(self):
        original = '  {"text": "外部编辑"}\n'
        self.sidecar.write_text(json.dumps({"caption": original, "private": "private-tag"}), encoding="utf-8")
        legacy = self.sidecar.read_bytes()
        review = await self.mcp.call_tool("review_caption", self.target)
        self.assertEqual(review.structuredContent["caption"], self.items[0].caption)
        self.assertEqual(review.structuredContent["status"], "active")
        self.assertEqual(review.structuredContent["processing_status"], "succeeded")
        self.assertEqual(review.structuredContent["collection_id"], self.items[0].collection_id)
        self.assertEqual(review.structuredContent["file_sha256"], self.items[0].file_sha256)
        self.assertEqual(review.structuredContent["phash"], self.items[0].phash)
        self.assertEqual(review.structuredContent["attribute"], {})
        self.assertEqual(json.loads(review.content[0].text), review.structuredContent)
        self.assertNotIn("private-", review.content[0].text)
        self.assertEqual(review.content[1].mimeType, "image/jpeg")
        with Image.open(BytesIO(b64decode(review.content[1].data))) as preview:
            self.assertEqual(preview.size, (1024, 256))
            self.assertNotIn("icc_profile", preview.info)
        revision = review.structuredContent["revision"]
        _, saved = await self.mcp.call_tool("edit_caption", {**self.target, "revision": revision, "caption": "新版"})
        self.assertNotEqual(saved["revision"], revision)
        self.assertEqual(self.sidecar.read_bytes(), legacy)
        self.assertEqual(self.captions.get_item(**self.target).caption, "新版")

    async def test_revision_detects_external_changes_and_wrong_item(self):
        review = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        self.assertEqual(len(review.content), 1)
        params = {**self.target, "revision": review.structuredContent["revision"], "caption": "new"}
        with self.assertRaisesRegex(ToolError, "重新调用 review_caption"):
            await self.mcp.call_tool("edit_caption", {**params, "item_id": self.items[1].id})
        self.assertEqual(self.captions.get_item(self.task_id, self.items[1].id).caption, self.items[1].caption)
        self.tasks.edit_caption_item(
            **self.target, caption=self.items[0].caption, expected_caption=self.items[0].caption,
            tags=["新标签"], attribute={"quality": 5},
        )
        with self.assertRaisesRegex(ToolError, "重新调用 review_caption"):
            await self.mcp.call_tool("edit_caption", params)
        latest = await self.mcp.call_tool("review_caption", {**self.target, "include_image": False})
        self.assertEqual(latest.structuredContent["tags"], ["新标签"])
        self.assertEqual(latest.structuredContent["attribute"], {"quality": 5})
        self.assertEqual(latest.structuredContent["caption"], self.items[0].caption)

    async def test_missing_caption_and_unreadable_files(self):
        self.sidecar.unlink(missing_ok=True)
        rel, image, legacy, _ = self.files[0]
        task = _seed_caption_task(self.repo, self.captions, self.folder, [(rel, image, legacy, None)])
        item = self.captions.list_items(task)[0][0]
        target = {"task_id": task, "item_id": item.id}
        review = await self.mcp.call_tool("review_caption", target)
        self.assertIsNone(review.structuredContent["caption"])
        self.assertNotIn("cached_caption", review.structuredContent)
        await self.mcp.call_tool("edit_caption", {
            **target, "revision": review.structuredContent["revision"], "caption": "补标",
        })
        self.assertEqual(self.captions.get_item(**target).caption, "补标")
        self.assertFalse(self.sidecar.exists())
        self.files[0][1].write_bytes(b"private-bytes")
        with self.assertRaisesRegex(ToolError, "图片不存在或内容已变更") as error:
            await self.mcp.call_tool("review_caption", target)
        self.assertNotIn("private-", str(error.exception))
        self.sidecar.write_bytes(b"{")
        text = await self.mcp.call_tool("review_caption", {**target, "include_image": False})
        self.assertEqual(text.structuredContent["caption"], "补标")

    async def test_replaced_sidecar_cannot_leak_another_file(self):
        external = self.folder.parent / "elsewhere.json"
        external.write_text('{"caption":"private-text"}', encoding="utf-8")
        self.sidecar.unlink(missing_ok=True)
        self.sidecar.hardlink_to(external)
        review = await self.mcp.call_tool("review_caption", self.target)
        self.assertNotIn("private-", review.content[0].text)
        await self.mcp.call_tool("edit_caption", {
            **self.target, "revision": review.structuredContent["revision"], "caption": "已核对",
        })
        self.assertEqual(json.loads(external.read_bytes())["caption"], "private-text")
