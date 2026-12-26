import asyncio
import tempfile
import unittest
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from server.app.mcp_tools.training import register_training_tools
from server.app.services.training import TrainingService


class McpTrainingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        repo = self.repo = TrainingService(Path(tmp) / "tasks.sqlite3")
        repo.initialize()
        self.mcp = FastMCP("test", log_level="WARNING")
        register_training_tools(self.mcp, repo)

        repo.local_models.create({
            "id": "mdl", "display_name": "Model", "model_profile_id": "profile", "bind_mode": "bundle_dir",
            "source_paths": {}, "mount_dir": "models", "revision_sha256": "rev", "total_bytes": 1,
        })
        repo.trainer_images.create({"id": "img", "backend_id": "trainer", "image_ref": "trainer:v1", "image_digest": "d"})
        repo.exported_datasets.create({
            "id": "ds", "display_name": "Dataset", "sample_count": 10, "shard_count": 1,
            "total_bytes": 1000, "mount_dir": "datasets", "manifest_sha256": "rev",
        })
        repo.feature_caches.create({
            "id": "cache", "cache_type": "train_feature", "cache_key": "c", "dataset_id": "ds", "model_id": "mdl",
            "backend_id": "trainer", "resolution_profile": "720p_ar", "mount_dir": "caches",
        })
        for job_id in ("a", "b", "c"):
            repo.train_jobs.create({
                "id": job_id, "display_name": job_id, "model_id": "mdl", "model_profile_id": "profile",
                "backend_id": "trainer", "trainer_image_id": "img", "image_digest": "d", "dataset_id": "ds",
                "train_cache_id": "cache", "target_nodes": ["private-node"], "output_dir": "private-output",
                "spec": {"runtime": {"callback_token": "private-token"}},
            })
        repo.train_jobs.update("b", status="failed", error_code="OOM_KILLED", error_detail="private-logs")

    async def test_status_filter_pagination_and_private_fields(self):
        _, result = await self.mcp.call_tool("list_training_jobs", {"status": "queued", "offset": 1, "limit": 1})
        self.assertEqual(result["total"], 2)
        self.assertEqual([job["id"] for job in result["items"]], ["a"])
        self.assertIsNone(result["items"][0]["progress_pct"])
        _, jobs = await self.mcp.call_tool("list_training_jobs", {})
        _, detail = await self.mcp.call_tool("get_training_status", {"job_id": "b"})
        self.assertEqual(detail["job"]["error_code"], "OOM_KILLED")
        self.assertEqual(detail["metrics"], [])
        self.assertNotIn("private-", str((jobs, detail)))

    async def test_progress_and_recent_metrics(self):
        self.repo.train_jobs.update("a", status="running", current_stage="T_TRAINING")
        self.repo.train_metrics.upsert("a", [
            {"step": step, "epoch": 1, "loss": 0.7, "ema_loss": 0.8, "lr": 0.001} for step in range(1, 4)
        ], total_steps=12)
        _, result = await self.mcp.call_tool("get_training_status", {"job_id": "a", "metric_limit": 2})
        self.assertEqual(result["job"]["current_stage"], "T_TRAINING")
        self.assertEqual(result["job"]["progress_pct"], 25)
        self.assertEqual(result["job"]["latest_loss"], 0.8)
        self.assertEqual([metric["step"] for metric in result["metrics"]], [2, 3])

    async def test_dpo_metrics_roundtrip(self):
        point = {"step": 1, "epoch": 1, "loss": 0.7, "lr": 1e-6, "dpo": {
            "pairs": 1, "margin": 0.125, "clip_factor": 0.5, "private": "private-note",
            "by_bin": [{"pairs": 0}] * 5 + [{"pairs": 1, "margin": 0.125}],
            "by_type": {"repair": {"pairs": 1}, "original": {"pairs": 0}, "unknown": {"pairs": 0}},
        }}
        self.repo.train_metrics.upsert("a", [point])
        _, result = await self.mcp.call_tool("get_training_status", {"job_id": "a"})
        details = result["metrics"][0]["dpo"]
        self.assertEqual(details, self.repo.train_metrics.list("a")[0]["dpo"])
        self.assertEqual(details["by_bin"][5]["margin"], 0.125)
        self.assertNotIn("private", details)
        self.repo.train_metrics.upsert("a", [{**point, "dpo": None}])
        self.assertNotIn("dpo", self.repo.train_metrics.list("a")[0])

    async def test_missing_job_and_invalid_filters(self):
        with self.assertRaisesRegex(ToolError, "训练任务不存在"):
            await self.mcp.call_tool("get_training_status", {"job_id": "missing"})
        with self.assertRaises(ToolError):
            await self.mcp.call_tool("get_training_status", {"job_id": "a", "metric_limit": 101})
        for params in ({"offset": -1}, {"status": "unknown"}, {"limit": 0}):
            with self.assertRaises(ToolError):
                await self.mcp.call_tool("list_training_jobs", params)

    async def test_create_val_prompt_set_preserves_order_and_rejects_duplicates(self):
        _, created = await self.mcp.call_tool("create_val_prompt_set", {
            "name": "  光线测试  ",
            "description": "  对比光源  ",
            "items": [
                {"label": "  日落  ", "prompt_text": "  阳光下的树  ", "seed": 0},
                {"prompt_text": "  月光下的树  "},
            ],
        })
        self.assertEqual(created["name"], "光线测试")
        self.assertEqual(created["description"], "对比光源")
        self.assertEqual(created["item_count"], 2)
        self.assertTrue(created["revision"])
        saved = self.repo.val_prompt_sets.get(created["id"])
        self.assertEqual(saved["name"], created["name"])
        self.assertEqual(saved["description"], created["description"])
        self.assertEqual(saved["created_at"], created["created_at"])
        self.assertEqual(
            [(item["sort_order"], item["label"], item["prompt_text"], item["seed"]) for item in saved["items"]],
            [(0, "日落", "阳光下的树", 0), (1, "", "月光下的树", 42)],
        )

        with self.assertRaisesRegex(ToolError, "同名|已存在"):
            await self.mcp.call_tool("create_val_prompt_set", {
                "name": "光线测试", "items": [{"prompt_text": "替换内容"}],
            })
        self.assertEqual(self.repo.val_prompt_sets.list(), [saved])

    async def test_invalid_val_prompt_sets_leave_no_partial_writes(self):
        item = {"prompt_text": "海边日出"}
        for invalid in (
            {"name": "  "},
            {"items": []},
            {"items": [item] * 4097},
            {"items": [item, {"prompt_text": " \t "}]},
            {"items": [item, {**item, "sort_order": 5}]},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ToolError):
                    await self.mcp.call_tool("create_val_prompt_set", {"name": "海景", "items": [item], **invalid})
                self.assertEqual(self.repo.val_prompt_sets.list(), [])

        for seed in (-1, 2**63):
            with self.assertRaisesRegex(ToolError, "seed"):
                await self.mcp.call_tool("create_val_prompt_set", {
                    "name": "海景", "items": [item, {**item, "seed": seed}],
                })
            self.assertEqual(self.repo.val_prompt_sets.list(), [])

        rows = [{"prompt_text": f"海景 {i}"} for i in range(4096)]
        _, created = await self.mcp.call_tool("create_val_prompt_set", {"name": "海景", "items": rows})
        self.assertEqual(created["item_count"], 4096)
        self.assertEqual(created["description"], "")
        _, saved = await self.mcp.call_tool("get_val_prompt_set", {"set_id": created["id"]})
        self.assertEqual(len(set(saved["item_ids"])), 4096)
        self.assertEqual([r["prompt_text"] for r in saved["items"]], [r["prompt_text"] for r in rows])

    async def test_patch_one_and_append_to_large_set_by_item_id(self):
        rows = [{"prompt_text": f"海景 {i}", "seed": i} for i in range(200)]
        _, created = await self.mcp.call_tool("create_val_prompt_set", {"name": "海景", "items": rows})
        target = {"set_id": created["id"]}
        _, before = await self.mcp.call_tool("get_val_prompt_set", target)
        self.assertEqual(len(set(before["item_ids"])), 200)
        last = before["item_ids"][-1]
        changes = {**target, "revision": before["revision"], "items": [
            {"prompt_text": "第一条追加"}, {"id": last, "label": "落日"}, {"prompt_text": "第二条追加"},
        ]}
        _, result = await self.mcp.call_tool("upsert_val_prompt_items", changes)
        with self.assertRaisesRegex(ToolError, "get_val_prompt_set"):
            await self.mcp.call_tool("upsert_val_prompt_items", changes)
        _, after = await self.mcp.call_tool("get_val_prompt_set", target)
        self.assertEqual(after["revision"], result["revision"])
        self.assertEqual(after["item_ids"][:200], before["item_ids"])
        self.assertEqual(result["item_ids"], [after["item_ids"][200], last, after["item_ids"][201]])
        self.assertEqual(after["items"][:199], before["items"][:199])
        self.assertEqual(after["items"][199], {**rows[-1], "label": "落日", "use_trigger": False})
        self.assertEqual([r["prompt_text"] for r in after["items"][200:]], ["第一条追加", "第二条追加"])

    async def test_trigger_flag_round_trip_and_legacy_replace(self):
        _, saved = await self.mcp.call_tool("create_val_prompt_set", {
            "name": "晨光", "items": [{"prompt_text": "云海", "use_trigger": True}],
        })
        target = {"set_id": saved["id"]}
        _, original = await self.mcp.call_tool("get_val_prompt_set", target)
        self.assertIs(original["items"][0]["use_trigger"], True)
        _, saved = await self.mcp.call_tool("edit_val_prompt_set", {
            **target, "revision": original["revision"], "items": [{"prompt_text": "云海", "label": "高山"}],
        })
        _, edited = await self.mcp.call_tool("get_val_prompt_set", target)
        self.assertIs(edited["items"][0]["use_trigger"], True)
        await self.mcp.call_tool("upsert_val_prompt_items", {
            **target, "revision": saved["revision"], "items": [
                {"id": edited["item_ids"][0], "use_trigger": False},
                {"prompt_text": "河流", "use_trigger": True},
            ],
        })
        _, changed = await self.mcp.call_tool("get_val_prompt_set", target)
        self.assertEqual([r["use_trigger"] for r in changed["items"]], [False, True])

    async def test_edit_val_prompt_metadata_and_reject_invalid_changes(self):
        body = {"name": "海边", "description": "初版", "items": [{"prompt_text": "晨光", "seed": 9}]}
        _, original = await self.mcp.call_tool("create_val_prompt_set", body)
        _, other = await self.mcp.call_tool("create_val_prompt_set", {**body, "name": "山谷"})
        target = {"set_id": original["id"], "revision": original["revision"]}
        before = self.repo.val_prompt_sets.get(original["id"])
        for change in (
            {}, {"name": "山谷"}, {"name": " "}, {"items": []}, {"items": [{"prompt_text": " "}]},
            {"revision": other["revision"], "name": "晨光"}, {"set_id": "missing", "name": "晨光"},
        ):
            with self.subTest(change=change), self.assertRaises(ToolError):
                await self.mcp.call_tool("edit_val_prompt_set", {**target, **change})
        self.assertEqual(self.repo.val_prompt_sets.get(original["id"]), before)
        _, edited = await self.mcp.call_tool("edit_val_prompt_set", {**target, "name": "  沙滩 ", "description": ""})
        self.assertEqual(edited["name"], "沙滩")
        self.assertEqual(edited["description"], "")
        self.assertEqual(edited["id"], original["id"])
        self.assertEqual(self.repo.val_prompt_sets.get(original["id"])["items"], before["items"])
        _, page = await self.mcp.call_tool("list_val_prompt_sets", {"offset": 1, "limit": 1})
        self.assertEqual(page["total"], 2)
        self.assertEqual(len(page["items"]), 1)
        with self.assertRaisesRegex(ToolError, "不存在"):
            await self.mcp.call_tool("get_val_prompt_set", {"set_id": "missing"})

    async def test_concurrent_edits_preserve_validation_cache_snapshot(self):
        _, original = await self.mcp.call_tool("create_val_prompt_set", {
            "name": "时间", "items": [{"prompt_text": "正午"}],
        })
        cache = self.repo.feature_caches.create({
            "id": "val-cache", "cache_type": "val_prompt", "cache_key": "val", "val_prompt_set_id": original["id"],
            "prompts_snapshot": [{"text": "正午"}], "model_id": "mdl", "backend_id": "trainer", "mount_dir": "val",
        })
        results = await asyncio.gather(*(
            self.mcp.call_tool("edit_val_prompt_set", {
                "set_id": original["id"], "revision": original["revision"], "items": [{"prompt_text": text}],
            }) for text in ("早晨", "黄昏")
        ), return_exceptions=True)
        conflicts = [result for result in results if isinstance(result, ToolError)]
        self.assertEqual(len(conflicts), 1)
        self.assertIn("get_val_prompt_set", str(conflicts[0]))
        _, winner = next(result for result in results if isinstance(result, tuple))
        _, current = await self.mcp.call_tool("get_val_prompt_set", {"set_id": original["id"]})
        self.assertEqual(current["revision"], winner["revision"])
        self.assertIn(current["items"][0]["prompt_text"], ("早晨", "黄昏"))
        self.assertEqual(self.repo.feature_caches.get("val-cache"), cache)
