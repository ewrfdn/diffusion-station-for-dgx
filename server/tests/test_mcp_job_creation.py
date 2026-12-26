"""Exercise the training MCP boundary against temporary workbench data and a mock Agent."""

import asyncio
import unittest

from mcp.server.fastmcp.exceptions import ToolError

from server.app.mcp_tools.job_creation import register_job_creation_tools
from server.app.mcp_tools.server import WorkbenchMCP
from server.app.utils.errors import ServiceError
from server.tests import test_preference_training


class McpJobCreationTest(unittest.TestCase):
    def setUp(self):
        # Reuse the actual export, cache and checkpoint workflow without inheriting its tests.
        self.workspace = work = test_preference_training.PreferenceTrainingTest()
        self.addCleanup(work.doCleanups)
        work.setUp()
        self.submit = work.agent.submit_train_job
        self.mcp = WorkbenchMCP("test", log_level="WARNING")
        register_job_creation_tools(self.mcp, work.repo, work.agent, work.settings)

    def call(self, **request):
        _, result = asyncio.run(self.mcp.call_tool("create_training_job", {"request": request}))
        for private in ("spec", "output_dir", "target_nodes", "callback", "file_path",
                        self.workspace.settings.effective_train_agent_token, self.workspace.adapter.name):
            self.assertNotIn(private, str(result))
        return result

    def test_sft_with_validation_preserves_single_node_defaults(self):
        tool, = asyncio.run(self.mcp.list_tools())
        self.assertFalse(tool.annotations.readOnlyHint)
        self.assertFalse(tool.annotations.idempotentHint)
        self.assertNotIn("training_adapter", str(tool.inputSchema))
        result = self.call(
            display_name=" SFT ", train_cache_id="fc_old", val_cache_id=self.workspace.cid,
            target_nodes=["spark-0"], lora={"rank": 32, "alpha": 16},
        )
        self.submit.assert_called_once()
        spec = self.submit.call_args.args[0]
        self.assertEqual(result["id"], spec["job_id"])
        self.assertEqual(result["status"], "queued")
        self.assertEqual(result["display_name"], "SFT")
        self.assertEqual(result["objective"], "sft")
        self.assertEqual(spec["runtime"]["pg_timeout_seconds"], 600)
        self.assertEqual(spec["runtime"]["progress_stall_timeout_seconds"], 1200)
        self.assertEqual(spec["lora"]["rank"], 32)
        self.assertEqual(spec["validation"]["val_cache_id"], self.workspace.cid)
        self.assertTrue(spec["validation"]["enabled"])

    def test_flow_dpo_uses_frozen_version_and_inherits_checkpoint_adapter(self):
        work = self.workspace
        work.prepare()
        result = self.call(**work.request)
        self.submit.assert_called_once()
        spec = self.submit.call_args.args[0]
        self.assertEqual(result["objective"], "flow_dpo")
        self.assertEqual(result["preference_version_id"], work.exported["version_id"])
        self.assertEqual(spec["preference"]["version_id"], result["preference_version_id"])
        self.assertEqual(spec["init_checkpoint_id"], work.reference["id"])
        self.assertEqual(spec["model_weights"]["training_adapter"], str(work.adapter))
        self.assertEqual(spec["lora"], work.lora)
        self.assertFalse(spec["validation"]["enabled"])

    def test_invalid_requests_never_dispatch_or_create_jobs(self):
        basic = {"display_name": "test", "train_cache_id": "fc_old", "validation": {"enabled": False}}
        for invalid in (
            {"display_name": " "}, {"train_cache_id": "missing"}, {"training_adapter": str(self.workspace.adapter)},
            {"validation": {"enabled": True}}, {"target_nodes": []}, {"training": {"objective": "flow_dpo"}},
            {"training": {"micro_batch_size": 3}}, {"runtime": {"callback_token": "private-token"}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError) as error:
                self.call(**{**basic, **invalid})
            self.assertNotIn("private-token", str(error.exception))
            self.assertNotIn(self.workspace.adapter.name, str(error.exception))
        self.submit.assert_not_called()
        self.assertEqual(len(self.workspace.repo.train_jobs.list()), 1)

    def test_agent_rejection_is_not_retried_or_echoed(self):
        self.submit.side_effect = ServiceError(422, "private-token private-output")
        with self.assertRaises(ToolError) as error:
            self.call(display_name="拒绝", train_cache_id="fc_old", validation={"enabled": False})
        self.assertNotIn("private-", str(error.exception))
        self.submit.assert_called_once()
        job_id = self.submit.call_args.args[0]["job_id"]
        self.assertEqual(self.workspace.repo.train_jobs.get(job_id)["status"], "failed")
