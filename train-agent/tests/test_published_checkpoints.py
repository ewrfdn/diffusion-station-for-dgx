"""Publication guards use the same host job directories as old, pinned trainer images."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_agent.config import AgentConfig, PathsConfig
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState
from train_agent.models import ResumeJobRequest, TrainJobSpec
from train_agent.plugins.backend_base import TrainJobContext
from train_agent.plugins.registry import PluginRegistry


class TestPublishedCheckpoints(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = AgentConfig(
            role="master", node_id="spark-0", paths=PathsConfig(work_root=tmp, state_dir=tmp / "state")
        )
        self.orch = JobOrchestrator(self.config, PluginRegistry.default(), docker=MagicMock())
        self.orch._run_train_pipeline = AsyncMock()
        self.spec = TrainJobSpec(
            job_id="train_test",
            backend_id="diffsynth_studio",
            model_profile_id="minimax_h3_image",
            target_nodes=["spark-0"],
            dataset_id="ds_1",
            train_cache_id="fc_1",
            model_weights={"model_id": "mdl_1"},
            runtime={
                "trainer_image": {"id": "img", "image_ref": "local:v1", "expected_digest": "sha256:abc"},
                "callback_url": "http://localhost/unused",
            },
        )
        self.job = ManagedJobState(
            job_id=self.spec.job_id,
            spec=self.spec.model_dump(),
            kind="train",
            run_token="train_test:r0",
            status="failed",
            current_stage="T_FAILED",
            target_nodes=self.spec.target_nodes,
            callback_url="",
        )
        self.orch._jobs[self.job.job_id] = self.job
        self.root = self.config.paths.jobs_root / self.job.job_id
        self.marker = self.root / ".published-checkpoints" / "50.lock"
        self.marker.parent.mkdir(parents=True)
        self.marker.touch()
        self.weight = self.root / "checkpoints" / "step_000050.safetensors"
        self.weight.parent.mkdir()
        self.weight.write_bytes(b"original")
        self.index = self.weight.parent / "index.json"
        self.index.write_text(json.dumps([{"step": 50, "file_name": self.weight.name}]))
        self.metrics = self.root / "metrics.jsonl"
        self.metrics.write_text('{"step": 50}\n')

    def snapshot(self, step):
        directory = self.root / "resume_states" / f"step_{step:06d}"
        directory.mkdir(parents=True)
        (directory / "random_states_0.pkl").touch()
        (directory.parent / "latest.json").write_text(
            json.dumps({"complete_ranks": [0], "state_dir": directory.name, "step": step})
        )
        meta = directory / "trainer_meta.json"
        meta.write_text(json.dumps({"step": step}))
        return meta

    async def test_delete_and_restart_do_not_mutate_protected_job(self):
        with self.assertRaisesRegex(RuntimeError, "published checkpoint"):
            await self.orch.delete_job(self.job.job_id)
        result = await self.orch.local_executor.delete_job_artifacts(self.job.job_id)
        self.assertFalse(result.ok)
        self.assertIn("published checkpoint", result.error)
        with self.assertRaisesRegex(RuntimeError, "published checkpoint"):
            await self.orch.submit_train_job(self.spec)
        with self.assertRaisesRegex(RuntimeError, "published checkpoint"):
            await self.orch.resume_train_job(self.job.job_id, ResumeJobRequest(resume_mode="weights_only"))
        self.snapshot(30)
        with self.assertRaisesRegex(RuntimeError, "published checkpoint"):
            await self.orch.resume_train_job(self.job.job_id, ResumeJobRequest())
        with self.assertRaisesRegex(RuntimeError, "published checkpoint"):
            self.orch.cleanup_resume_tail_files(self.root, 30)
        self.assertIn("50", self.metrics.read_text())
        self.assertEqual(self.weight.read_bytes(), b"original")
        self.assertIs(self.orch._jobs[self.job.job_id], self.job)
        self.orch._run_train_pipeline.assert_not_called()

    async def test_safe_resume_checks_real_trainer_step_and_mounts_weight_read_only(self):
        meta = self.snapshot(50)
        meta.write_text('{"step": 25}')
        with self.assertRaisesRegex(RuntimeError, "step mismatch"):
            await self.orch.resume_train_job(self.job.job_id, ResumeJobRequest())
        meta.write_text('{"step": 50}')
        stale = self.weight.parent / "step_000100.safetensors"
        stale.touch()
        self.index.write_text(
            json.dumps([{"step": 50, "file_name": self.weight.name}, {"step": 100, "file_name": stale.name}])
        )
        resumed = await self.orch.resume_train_job(self.job.job_id, ResumeJobRequest())
        await self.orch._tasks[self.job.job_id]
        self.assertFalse(stale.exists())
        self.assertEqual(self.weight.read_bytes(), b"original")
        ctx = TrainJobContext(
            job=TrainJobSpec.model_validate(resumed.spec),
            model=self.orch.registry.get_model(self.spec.model_profile_id),
            config=self.config,
            run_token=resumed.run_token,
            job_output_dir=self.root,
            resume_state_container_dir="/workspace/output/resume_states/step_000050",
        )
        backend = self.orch.registry.get_backend(self.spec.backend_id)
        launch = backend.build_train_container(ctx, node_rank=0, world_size=1)
        self.assertIn(f"{self.weight}:/workspace/output/checkpoints/{self.weight.name}:ro", launch.volumes)

    def test_bad_marker_or_index_cannot_target_protected_weight(self):
        self.index.write_text(json.dumps([{"step": 100, "file_name": self.weight.name}]))
        with self.assertRaisesRegex(RuntimeError, "filename"):
            self.orch.cleanup_resume_tail_files(self.root, 50)
        self.marker.rename(self.marker.with_name("bad.lock"))
        with self.assertRaisesRegex(RuntimeError, "marker"):
            self.orch.cleanup_resume_tail_files(self.root, 50)
        self.assertEqual(self.weight.read_bytes(), b"original")
