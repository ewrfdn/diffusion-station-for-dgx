"""Exercise the FastMCP schema and real cache controllers against a local database."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from server.app.config import Settings
from server.app.mcp_tools.cache_creation import register_cache_creation_tools
from server.app.services.dataset_export import DatasetExportService
from server.app.services.train_agent_client import FALLBACK_PLUGINS, TrainAgentClient
from server.app.services.training import TrainingService
from server.app.utils.errors import ServiceError

VAL = "create_val_prompt_cache"
TRAIN = "create_train_feature_cache"


class McpCacheCreationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = Settings(
            password="private-password", token="private-token", input_roots=(), output_roots=(),
            db_path=root / "db.sqlite3", scan_interval_seconds=10.0, train_work_root=root / "private-work",
            train_data_root=root / "private-data", train_callback_base_url="http://private-callback",
        )
        repo = self.repo = TrainingService(settings.db_path, train_work_root=settings.train_work_root)
        repo.initialize()
        model = root / "private-model"
        for part in ("processor", "text_encoder"):
            directory = model / "files" / part
            directory.mkdir(parents=True)
            (directory / "config.json").write_bytes(b"{}")
        repo.local_models.create({
            "id": "mdl", "display_name": "H3", "model_profile_id": "minimax_h3_image",
            "bind_mode": "bundle_dir", "source_paths": {}, "mount_dir": str(model),
            "revision_sha256": "abc", "total_bytes": 4,
        })
        repo.trainer_images.create({
            "id": "img", "backend_id": "diffsynth_studio", "image_ref": "private-registry/image",
            "image_digest": "sha256:test", "is_default": True,
        })
        self.dataset = {
            "id": "ds", "display_name": "Train", "sample_count": 10, "shard_count": 1, "total_bytes": 1000,
            "mount_dir": str(settings.train_data_root / "ds"), "manifest_sha256": "rev", "trigger_word": "style",
        }
        repo.exported_datasets.create(self.dataset)
        group = repo.val_prompt_sets.create("test", "", [
            {"prompt_text": "private-scene", "use_trigger": True}, {"prompt_text": "private-control"},
        ])
        self.val = {"val_prompt_set_id": group["id"], "model_id": "mdl"}
        self.train = {"dataset_id": "ds", "model_id": "mdl", "resolution_profile": {"name": "720p_ar"}}
        self.agent = Mock(spec=TrainAgentClient)
        self.agent.get_plugins.return_value = FALLBACK_PLUGINS
        self.agent.submit_precache_job.side_effect = self.accept
        self.mcp = FastMCP("test", log_level="WARNING")
        self.caller = threading.get_ident()
        register_cache_creation_tools(self.mcp, repo, self.agent, settings, DatasetExportService(settings, repo))

    def accept(self, spec):
        self.assertNotEqual(threading.get_ident(), self.caller)
        self.assertEqual(spec["callback_token"], "private-token")
        return {"status": "queued", "run_token": "private-run", "seq": 0}

    async def call(self, name, params):
        content, result = await self.mcp.call_tool(name, params)
        self.assertNotIn("private-", str((content, result)))
        self.assertNotIn("mount_dir", result)
        self.assertNotIn("error_detail", result)
        return result

    async def test_tools_are_flat_writes_with_no_private_parameters(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertEqual(set(tools), {VAL, TRAIN})
        for name, required in ((VAL, set(self.val)), (TRAIN, set(self.train))):
            tool = tools[name]
            self.assertFalse(tool.annotations.readOnlyHint)
            self.assertFalse(tool.annotations.destructiveHint)
            self.assertEqual(set(tool.inputSchema["required"]), required)
            self.assertFalse({"body", "callback_token", "callback_url", "mount_dir"} & tool.inputSchema["properties"].keys())

    async def test_trigger_snapshot_and_active_job_reuse(self):
        params = {**self.val, "trigger_word": " ink "}
        result = await self.call(VAL, params)
        self.assertEqual((result["job_status"], result["cache_status"], result["progress_pct"]), ("queued", "building", 0))
        self.assertEqual((result["trigger_word"], result["item_count"], result["missing_count"]), ("ink", 2, 2))
        self.assertEqual(result["use_trigger_count"], 1)
        self.assertFalse(result["reused"])
        spec = self.agent.submit_precache_job.call_args.args[0]
        self.assertEqual((result["cache_id"], result["job_id"]), (spec["feature_cache_id"], spec["job_id"]))
        self.assertEqual([p["text"] for p in spec["prompts"]], ["ink，private-scene", "private-control"])
        self.assertEqual(spec["target_nodes"], ["spark-0"])
        self.assertEqual(spec["text_encoder_precision"], "bf16")
        self.assertEqual(await self.call(VAL, params), result)
        self.agent.submit_precache_job.assert_called_once()

    async def test_missing_embeddings_or_invalid_parameters_never_submit(self):
        for invalid in ({"reuse_only": True}, {"width": 100}, {"model_id": "missing"}, {"trigger_word": "，"},
                        {"trainer_image_id": "missing"}, {"text_encoder_precision": "fp32"}):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                await self.call(VAL, {**self.val, **invalid})
        for invalid in ({"target_nodes": []}, {"target_nodes": ["spark-1"]}, {"target_nodes": ["spark-0"] * 2},
                        {"target_nodes": ["spark-0", "../other"]}, {"resolution_profile": {"name": "../invalid"}},
                        {"resolution_profile": {"name": "fixed", "mode": "fixed"}}, {"dataset_id": "unknown"}):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                await self.call(TRAIN, {**self.train, **invalid})
        self.agent.submit_precache_job.assert_not_called()
        self.assertEqual(self.repo.feature_caches.list(), [])

    async def test_training_progress_and_ready_reuse(self):
        self.agent.submit_precache_job.side_effect = lambda spec: {
            **self.accept(spec), "status": "running", "current_stage": "P_ENCODING",
            "processed_count": 2, "total_count": 10,
        }
        params = {**self.train, "target_nodes": ["spark-0"], "trainer_image_id": "img"}
        result = await self.call(TRAIN, params)
        self.assertEqual((result["job_status"], result["progress_pct"]), ("running", 20))
        self.assertEqual((result["dataset_id"], result["dataset_purpose"], result["trigger_word"]), ("ds", "sft", "style"))
        spec = self.agent.submit_precache_job.call_args.args[0]
        self.assertEqual(spec["target_nodes"], ["spark-0"])
        self.assertEqual(spec["resolution_profile"]["max_pixels"], 921600)
        self.assertEqual(result["cache_id"], spec["feature_cache_id"])
        self.repo.precache_jobs.apply_state(result["job_id"], {
            "status": "succeeded", "seq": 1,
            "cache_result": {"item_count": 10, "total_bytes": 1000, "synced_nodes": ["spark-0"]},
        })
        reused = await self.call(TRAIN, params)
        self.assertEqual((reused["cache_status"], reused["item_count"], reused["progress_pct"]), ("ready", 10, 100))
        self.assertTrue(reused["reused"])
        self.assertIsNone(reused["job_id"])
        self.agent.submit_precache_job.assert_called_once()

    async def test_preference_pool_verification_cannot_be_skipped(self):
        with self.repo._connect() as conn, conn:
            self.repo.exported_datasets.insert(conn, {
                **self.dataset, "id": "ds_20261226_abcdef01", "mount_dir": "private-wrong-pool",
            }, purpose="preference")
        with self.assertRaisesRegex(ToolError, "核对数据"):
            await self.call(TRAIN, {**self.train, "dataset_id": "ds_20261226_abcdef01"})
        self.agent.submit_precache_job.assert_not_called()

    async def test_agent_error_does_not_expose_callback_or_host_path(self):
        self.agent.submit_precache_job.side_effect = ServiceError(422, "private-log /private-root private-token")
        with self.assertRaises(ToolError) as failure:
            await self.call(VAL, self.val)
        self.assertNotIn("private-", str(failure.exception))
        self.assertEqual(self.repo.precache_jobs.list()[0]["status"], "failed")

    async def test_train_default_dual_nodes_and_non_path_agent_detail(self):
        self.agent.submit_precache_job.side_effect = ServiceError(409, "private-node busy with private-workload")
        with self.assertRaises(ToolError) as failure:
            await self.call(TRAIN, self.train)
        self.assertNotIn("private-", str(failure.exception))
        self.assertEqual(self.agent.submit_precache_job.call_args.args[0]["target_nodes"], ["spark-0", "spark-1"])
