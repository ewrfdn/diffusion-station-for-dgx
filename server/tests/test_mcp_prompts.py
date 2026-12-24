import asyncio
import tempfile
import unittest
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from server.app.mcp_tools.prompts import register_prompt_tools
from server.app.schemas.prompts import PromptTemplateInput
from server.app.schemas.tasks import CaptionParams, CaptionSnapshot
from server.app.services.caption_items import CaptionItemService
from server.app.services.prompt_templates import PromptTemplateService
from server.app.services.tasks import TaskDataService


class McpPromptTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tasks = TaskDataService(self.root / "tasks.sqlite3")
        self.tasks.initialize()
        self.repo = PromptTemplateService(self.tasks.db_path)
        self.repo.initialize()
        self.mcp = FastMCP("test", log_level="WARNING")
        register_prompt_tools(self.mcp, self.repo)
        _, created = await self.mcp.call_tool("create_prompt_template", {
            "name": "光线", "content": "  描述光线\n", "description": "原说明", "role": "user",
        })
        self.target = {"template_id": created["id"], "revision": created["revision"]}

    async def test_partial_edits_preserve_literal_content_and_existing_snapshot(self):
        template_id = self.target["template_id"]
        _, original = await self.mcp.call_tool("get_prompt_template", {"template_id": template_id})
        self.assertEqual(original["content"], "  描述光线\n")
        self.assertEqual(original["revision"], self.target["revision"])
        snapshot = CaptionSnapshot(template_name="光线", prompt_role="user", system_prompt=original["content"])
        captions = CaptionItemService(self.tasks.db_path)
        captions.initialize()
        task = self.tasks.create(
            self.root, self.root, CaptionParams(template_id=template_id, model_id=1, snapshot=snapshot),
            task_type="image_caption",
            collection_id=captions.save_collection(name="测试")["id"],
        )

        _, edited = await self.mcp.call_tool("edit_prompt_template", {
            **self.target, "name": "  光影  ", "role": "system", "description": "",
        })
        self.assertEqual(edited["task_count"], 1)
        self.assertNotEqual(edited["revision"], original["revision"])
        self.assertEqual(self.repo.get(template_id).content, original["content"])
        for text in ('  { "caption": "光与影" }\r\n', ' ["白天", "晚上"] ', "null"):
            _, edited = await self.mcp.call_tool("edit_prompt_template", {
                "template_id": template_id, "revision": edited["revision"], "content": text,
            })
            _, current = await self.mcp.call_tool("get_prompt_template", {"template_id": template_id})
            self.assertEqual(current["revision"], edited["revision"])
            self.assertEqual(current["content"], text)
            self.assertEqual((current["name"], current["description"], current["role"]), ("光影", "", "system"))
        self.assertEqual(self.tasks.get(task.id).params.snapshot, snapshot)

    async def test_stale_web_edit_and_concurrent_mcp_edits(self):
        template_id = self.target["template_id"]
        web = self.repo.update(template_id, PromptTemplateInput(name="网页", content="网页版本"))
        with self.assertRaisesRegex(ToolError, "已变更"):
            await self.mcp.call_tool("edit_prompt_template", {**self.target, "content": "过期修改"})
        self.assertEqual(self.repo.get(template_id), web)

        results = await asyncio.gather(*(
            self.mcp.call_tool("edit_prompt_template", {
                "template_id": template_id, "revision": web.revision, "content": text,
            }) for text in ("甲", "乙")
        ), return_exceptions=True)
        failures = [result for result in results if isinstance(result, ToolError)]
        self.assertEqual(len(failures), 1)
        self.assertIn("已变更", str(failures[0]))
        self.assertIn(self.repo.get(template_id).content, ("甲", "乙"))

    async def test_invalid_edits_do_not_change_template(self):
        original = self.repo.get(self.target["template_id"])
        other = self.repo.create(PromptTemplateInput(name="Other", content="保留"))
        self.assertNotEqual(original.revision, original.model_copy(update={"id": other.id}).revision)
        for change in (
            {}, {"name": "  "}, {"content": " \n "}, {"role": "assistant"}, {"description": "a" * 501},
            {"name": " other ", "content": "重名"}, {"revision": other.revision, "role": "system"},
        ):
            with self.subTest(change=change), self.assertRaises(ToolError):
                await self.mcp.call_tool("edit_prompt_template", {**self.target, **change})
        self.assertEqual(self.repo.get(original.id), original)
        self.assertEqual(self.repo.get(other.id), other)
        with self.assertRaisesRegex(ToolError, "不存在"):
            await self.mcp.call_tool("get_prompt_template", {"template_id": 999})

    async def test_dpo_templates_can_be_created_filtered_and_edited(self):
        _, created = await self.mcp.call_tool("create_prompt_template", {
            "name": "构图比较", "content": "优先比较构图", "template_type": "dpo",
        })
        self.assertEqual(created["template_type"], "dpo")
        for kind, template_id in (("caption", self.target["template_id"]), ("dpo", created["id"])):
            _, page = await self.mcp.call_tool("list_prompt_templates", {"template_type": kind})
            self.assertEqual(page["total"], 1)
            self.assertEqual([(t["id"], t["template_type"]) for t in page["items"]], [(template_id, kind)])
        _, edited = await self.mcp.call_tool("edit_prompt_template", {
            "template_id": created["id"], "revision": created["revision"], "role": "user",
        })
        self.assertEqual((edited["template_type"], edited["role"]), ("dpo", "user"))
        with self.assertRaises(ToolError):
            await self.mcp.call_tool("list_prompt_templates", {"template_type": "invalid"})
