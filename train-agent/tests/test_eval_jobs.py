"""All files, containers, GPU calls and agent state are test-local."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "docker" / "common")]

from train_agent.config import AgentConfig, AuthConfig, PathsConfig
from train_agent.master.api import create_master_app
from train_agent.master.evaluation import build_eval_container
from train_agent.master.orchestrator import JobOrchestrator
from train_agent.master.val_cache import publish_manifest
from train_agent.models import EvalJobSpec, ImageDeleteRequest, PrecacheJobSpec
from train_agent.plugins.backends import eval_runner, val_cache
from train_agent.plugins.registry import PluginRegistry


class TestEvaluation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = AgentConfig(
            role="master", node_id="spark-0", auth=AuthConfig(server_token="test"),
            paths=PathsConfig(model_root=root / "models", work_root=root / "work",
                              state_dir=root / "state", lora_assets_root=root / "assets"),
        )
        self.docker = MagicMock()
        self.registry = PluginRegistry.default()
        self.orch = JobOrchestrator(self.config, self.registry, docker=self.docker)
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.asset = root / "assets" / "lora_a" / "v1.safetensors"
        self.asset.parent.mkdir(parents=True)
        self.asset.write_bytes(b"test lora")
        prompts = [
            {"index": 0, "label": "first", "seed": 42, "text": "same input"},
            {"index": 1, "label": "second", "seed": 2026, "text": "same input"},
        ]
        self.spec = EvalJobSpec(
            job_id="eval_a", backend_id="diffsynth_studio", model_profile_id="minimax_h3_image",
            model_id="mdl_a", trainer_image={"id": "img", "image_ref": "local:v1", "expected_digest": "sha256:abc"},
            val_cache_id="vc_a", prompts=prompts, lora_asset_id="lora_a", lora_filename=self.asset.name,
            lora_sha256=val_cache.file_digest(self.asset), lora_weight=0.75, width=1280, height=704,
            callback_url="", callback_token="private-token",
        )
        digest = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
        legacy = self.config.paths.val_cache_root / "vc_a"
        legacy.mkdir(parents=True)
        (legacy / ".verified").write_text(digest)
        (legacy / "embeddings.pt").write_bytes(b"legacy")
        (legacy / "prompts.json").write_text(json.dumps({
            "model_id": "mdl_a", "feature_cache_id": "vc_a", "prompts_sha256": digest, "prompts": prompts,
        }))

    def v2(self):
        root = self.config.paths.val_cache_root
        revision = "a" * 64
        model_root = self.config.paths.model_root / self.spec.model_id
        model_root.mkdir(parents=True)
        (model_root / ".verified").write_text(revision)
        encoder = {
            "text_encoder_precision": "bf16", "model_revision_sha256": revision,
            "model_profile_id": self.spec.model_profile_id, "backend_id": self.spec.backend_id,
            "image_digest": self.spec.trainer_image.expected_digest,
        }
        key = val_cache.digest({"kind": "val_embedding_v2", "text": "same input", "encoder": encoder})
        prompts = [{**p.model_dump(), "encoding_key": key} for p in self.spec.prompts]
        cache_key = val_cache.manifest_key("set", "mdl_a", prompts, encoder)
        cache_id = "vc2_" + cache_key[5:29]
        build = PrecacheJobSpec(
            job_id="vc_test", feature_cache_id=cache_id, cache_type="val_prompt",
            model_id="mdl_a", model_profile_id=self.spec.model_profile_id, backend_id=self.spec.backend_id,
            target_nodes=["spark-0"], val_prompt_set_id="set", prompts=prompts, encoder_config=encoder,
            trainer_image=self.spec.trainer_image, callback_url="https://invalid.invalid/",
        )
        directory = val_cache.entry_dir(root, key)
        directory.mkdir(parents=True)
        data = b"single embedding"
        sha = hashlib.sha256(data).hexdigest()
        (directory / (sha + ".pt")).write_bytes(data)
        entry = {"encoding_key": key, "file_bytes": len(data), "file_sha256": sha}
        (directory / ".verified").write_text(json.dumps(entry))
        publish_manifest(root / cache_id, build, cache_key, [entry])
        return self.spec.model_copy(update={
            "prompts": build.prompts, "val_cache_id": cache_id, "model_revision_sha256": revision,
        })

    def test_v2_shared_embedding_and_snapshot_checks(self):
        spec = self.v2()
        profile = self.registry.get_model(spec.model_profile_id)
        launch = build_eval_container(self.config, spec, profile)
        self.assertEqual(launch.entrypoint, "python")
        self.assertFalse(launch.pass_infiniband)
        self.assertNotIn("private-token", launch.model_dump_json())
        self.assertIn(f"{self.asset}:/workspace/asset.safetensors:ro", launch.volumes)
        staged = {Path(p).name: content for p, content in launch.staged_files.items()}
        self.assertEqual(set(staged), {"eval_runner.py", "run_spec.json", "val_cache.py", "h3_image_generator.py"})
        self.assertEqual([p["seed"] for p in json.loads(staged["run_spec.json"])["prompts"]], [42, 2026])
        wrong = spec.model_copy(deep=True)
        wrong.prompts[1].seed = 42
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            build_eval_container(self.config, wrong, profile)
        with self.assertRaisesRegex(ValueError, "encoder configuration mismatch"):
            build_eval_container(self.config, spec.model_copy(update={"model_revision_sha256": "b" * 64}), profile)
        self.asset.write_bytes(b"wrong file")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            build_eval_container(self.config, spec, profile)

    def test_api_auth_and_invalid_inputs(self):
        app = create_master_app(self.config, docker=self.docker, enable_watchdog=False)
        headers = {"Authorization": "Bearer test"}
        with TestClient(app) as client:
            route = "/api/v1/eval-jobs"
            body = self.spec.model_dump()
            self.assertEqual(client.post(route, json=body).status_code, 401)
            for change in ({"lora_weight": 1.01}, {"width": 511}, {"cfg_scale": 2},
                           {"job_id": "eval_../bad"}, {"lora_filename": "../bad.safetensors"},
                           {"retry_count": -1}, {"retry_count": 1}, {"retry_indices": [0]},
                           {"retry_count": 1, "retry_indices": [1, 1]},
                           {"retry_count": 1, "retry_indices": [2]},
                           {"prompts": [body["prompts"][0]] * 2}):
                self.assertEqual(client.post(route, json={**body, **change}, headers=headers).status_code, 422)
            self.docker.start.assert_not_called()

    def test_staged_runner_uses_cached_vectors_and_requested_seeds(self):
        spec = self.v2().model_copy(update={"lora_weight": 0.0})
        launch = build_eval_container(self.config, spec, self.registry.get_model(spec.model_profile_id))
        workspace = self.config.paths.work_root
        (workspace / "asset.safetensors").write_bytes(self.asset.read_bytes())
        output = workspace / "output"
        output.mkdir()
        for name, content in launch.staged_files.items():
            (output / Path(name).name).write_text(content, encoding="utf-8")
        root = workspace / "models" / spec.model_id / "files"
        root.mkdir(parents=True)
        for name in ("pdd_fused_heads.safetensors", "transformer", "vae"):
            (root / name).touch()

        torch = MagicMock()
        torch.load.return_value = {
            "encoding_key": spec.prompts[0].encoding_key, "prompt_embeds": MagicMock(), "text_token_tags": MagicMock(),
        }
        pipe = MagicMock()
        pipe.units = ["skip text", "skip input", 1]
        pipe.unit_runner.side_effect = lambda unit, pipeline, *args: args
        pipe.in_iteration_models = ["dit"]
        pipe.scheduler.timesteps = [MagicMock() for _ in range(6)]
        pipe.decode_latents.return_value = SimpleNamespace(
            size=(spec.width, spec.height), save=lambda path, format: path.write_bytes(b"test png"),
        )
        h3 = SimpleNamespace(
            MiniMaxH3ImagePipeline=SimpleNamespace(from_pretrained=lambda **kwargs: pipe),
            ModelConfig=dict, MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH=1, MINIMAX_H3_IMAGE_MIN_GENERATION_AREA=1,
            MiniMaxH3ImageUnit_PromptEmbedder=str, MiniMaxH3ImageUnit_InputImageEmbedder=str,
        )
        modules = {"torch": torch, "val_cache": val_cache, "PIL": MagicMock(),
                   "diffsynth.pipelines.minimax_h3_image": h3}
        with patch.dict(sys.modules, modules), patch.object(eval_runner.os, "umask"):
            eval_runner.main(workspace)
        torch.load.assert_called_once()
        self.assertEqual([call.args[2]["seed"] for call in pipe.unit_runner.call_args_list], [42, 2026])
        self.assertEqual(pipe.cfg_guided_model_fn.call_count, 12)
        self.assertEqual(len(list(output.glob("prompt_*.png"))), 2)

    def test_authenticated_submission_and_cancellation(self):
        app = create_master_app(self.config, docker=self.docker, enable_watchdog=False)

        async def block_preflight(**kwargs):
            await asyncio.Event().wait()

        with TestClient(app, headers={"Authorization": "Bearer test"}) as client:
            app.state.orchestrator._run_preflight_and_align_images = block_preflight
            body = self.v2().model_dump()
            response = client.post("/api/v1/eval-jobs", json=body)
            self.assertEqual(response.status_code, 202)
            self.assertNotIn("private-token", response.text)
            self.assertEqual(response.json()["run_token"], "eval_a:r0")
            self.assertEqual(client.post("/api/v1/eval-jobs", json=body).status_code, 409)
            job_url = "/api/v1/jobs/eval_a"
            self.assertEqual(client.delete(job_url).status_code, 409)
            self.assertEqual(client.post(job_url + "/cancel").json()["status"], "cancelled")
            self.assertEqual(client.get(job_url).json()["status"], "cancelled")
            self.assertEqual(client.delete(job_url).status_code, 200)
            self.assertEqual(client.get(job_url).status_code, 404)
            self.docker.start.assert_not_called()

    async def test_queue_partial_results_recovery_and_cleanup(self):
        starts = []

        def start(launch, token):
            starts.append(token)
            out = Path(launch.ensure_dirs[0])
            out.mkdir(parents=True)
            self.assertIn("eval_", out.name)
            image = SimpleNamespace(save=lambda path, format: path.write_bytes(b"file"))
            with patch.object(eval_runner, "generate", side_effect=[image, ValueError("prompt failed")]):
                eval_runner.render_batch(None, {}, [p.model_dump() for p in self.spec.prompts], out)
            return "cid"

        self.docker.start.side_effect = start
        self.docker.inspect_status.return_value = SimpleNamespace(state="exited", classification="succeeded")
        async with self.orch._cluster_lock:
            events = self.orch.subscribe_sse(self.spec.job_id)
            first = await self.orch.submit_eval_job(self.spec)
            second = await self.orch.submit_eval_job(self.spec.model_copy(update={"job_id": "eval_b", "lora_weight": 0.0}))
            third = await self.orch.submit_eval_job(self.spec.model_copy(update={"job_id": "eval_c", "lora_weight": 1.0}))
            await asyncio.sleep(0)
            self.assertEqual(starts, [])
            self.assertIsNone(self.orch.get_active_run_info())
            with self.assertRaises(RuntimeError):
                await self.orch.delete_cache("vc_a", "val_prompt")
            with self.assertRaises(RuntimeError):
                await self.orch.delete_image(ImageDeleteRequest(image_ref="local:v1", image_digest="sha256:abc"))
            await self.orch.cancel_job(second.job_id)
            self.assertEqual(second.status, "cancelled")
        await asyncio.gather(self.orch._tasks[first.job_id], self.orch._tasks[third.job_id])
        self.assertEqual(starts, ["eval_a:r0", "eval_c:r0"])
        self.assertEqual(first.status, "partial")
        self.assertEqual(first.samples[0]["image_relpath"], "prompt_00.png")
        self.assertEqual(first.samples[0]["file_sha256"], hashlib.sha256(b"file").hexdigest())
        self.assertEqual(first.samples[0]["file_size_bytes"], 4)
        self.assertEqual(first.samples[1]["status"], "failed")
        self.assertNotIn("file_sha256", first.samples[1])
        results = [events.get_nowait() for _ in range(events.qsize())]
        self.assertEqual([e["type"] for e in results],
                         ["stage_changed", "stage_changed", "eval_sample", "eval_sample", "job_finished"])
        self.assertEqual(results[-1]["payload"]["samples"], first.samples)
        self.assertFalse(self.config.paths.jobs_root.exists())
        restored = JobOrchestrator(self.config, self.registry, docker=self.docker)
        self.assertEqual((await restored.get_job_snapshot(first.job_id))["samples"], first.samples)
        await restored.delete_job(first.job_id)
        await restored.delete_job(first.job_id)
        self.assertFalse((self.config.paths.state_dir / "jobs" / "eval_a.json").exists())
        self.assertTrue((self.config.paths.eval_root / "eval_a" / "prompt_00.png").is_file())

    async def test_retry_only_renders_selected_rows_and_separates_attempts(self):
        root = self.config.paths.eval_root / self.spec.job_id
        retry = EvalJobSpec.model_validate({**self.spec.model_dump(), "retry_count": 1, "retry_indices": [1]})

        def start(launch, token):
            out = Path(launch.ensure_dirs[0])
            self.assertEqual(out, root if token.endswith(":r0") else root / "retry_1")
            out.mkdir(parents=True)
            payload = json.loads(launch.staged_files[str(out / "run_spec.json")])
            self.assertEqual(len(payload["prompts"]), 2)
            image = SimpleNamespace(save=lambda path, format: path.write_bytes(token.encode()))
            with patch.object(eval_runner, "generate", side_effect=[image, ValueError("fail")]) as generate:
                eval_runner.render_batch(None, payload, payload["prompts"], out)
            if token.endswith(":r1"):
                self.assertEqual([call.args[2]["index"] for call in generate.call_args_list], [1])
                self.assertFalse((out / "prompt_00.png").exists())
            return "cid"

        self.docker.start.side_effect = start
        self.docker.inspect_status.return_value = SimpleNamespace(state="exited", classification="succeeded")
        first = await self.orch.submit_eval_job(self.spec)
        with self.assertRaises(RuntimeError):
            await self.orch.submit_eval_job(retry)
        await self.orch._tasks[first.job_id]
        self.assertEqual(first.status, "partial")
        with self.assertRaises(RuntimeError):
            await self.orch.submit_eval_job(retry.model_copy(update={"lora_weight": 0.25}))
        events = self.orch.subscribe_sse(retry.job_id)
        second = await self.orch.submit_eval_job(retry)
        self.assertEqual(second.seq, 0)
        await self.orch._tasks[second.job_id]
        self.assertEqual(second.status, "succeeded")
        self.assertEqual(second.run_token, "eval_a:r1")
        self.assertEqual((second.total_count, second.processed_count), (1, 1))
        self.assertEqual([r["image_relpath"] for r in second.samples], ["prompt_01.png"])
        self.assertEqual((root / "prompt_00.png").read_bytes(), b"eval_a:r0")
        self.assertEqual((root / "retry_1" / "prompt_01.png").read_bytes(), b"eval_a:r1")
        self.assertEqual(events.get_nowait()["seq"], 1)
        with self.assertRaises(RuntimeError):
            await self.orch.submit_eval_job(retry)
        with self.assertRaises(RuntimeError):
            await self.orch.submit_eval_job(self.spec)
        with self.assertRaisesRegex(ValueError, "new evaluation output"):
            build_eval_container(self.config, retry, self.registry.get_model(retry.model_profile_id))

    async def test_retry_recovery_reads_only_selected_positions_in_current_directory(self):
        spec = EvalJobSpec.model_validate({**self.spec.model_dump(), "retry_count": 2, "retry_indices": [1]})
        root = self.config.paths.eval_root / spec.job_id
        output = root / "retry_2"
        for link in (root, output):
            with (
                patch.object(Path, "is_symlink", lambda path, link=link: path == link),
                self.assertRaisesRegex(ValueError, "link"),
            ):
                build_eval_container(self.config, spec, self.registry.get_model(spec.model_profile_id))
        root.mkdir(parents=True)
        (root / "prompt_01.json").write_text('{"status":"failed","error_detail":"stale"}')
        running = asyncio.Event()

        async def wait_for_stop(cid):
            running.set()
            await asyncio.Event().wait()

        self.docker.start.return_value = "eval-cid"
        self.orch.local_executor.container_status = wait_for_stop
        state = await self.orch.submit_eval_job(spec)
        await asyncio.wait_for(running.wait(), timeout=5)
        output.mkdir()
        (output / "prompt_00.json").write_text('{"status":"failed","error_detail":"not requested"}')
        (output / "prompt_01.json").write_text('{"status":"succeeded"}')
        (output / "prompt_01.png").write_bytes(b"retry")
        restarted = JobOrchestrator(self.config, self.registry, docker=MagicMock())
        recovered = await restarted.get_job_snapshot(spec.job_id)
        self.assertEqual(recovered["run_token"], "eval_a:r2")
        self.assertEqual([r["image_relpath"] for r in recovered["samples"]], ["prompt_01.png"])
        await asyncio.wait_for(self.orch.cancel_job(spec.job_id), timeout=5)
        self.assertEqual(state.samples, recovered["samples"])

    async def test_cancellation_retains_completed_images_and_stops_only_eval(self):
        running = asyncio.Event()
        self.docker.start.return_value = "eval-cid"

        async def wait_for_stop(cid):
            running.set()
            await asyncio.Event().wait()

        self.orch.local_executor.container_status = wait_for_stop
        state = await self.orch.submit_eval_job(self.spec)
        await asyncio.wait_for(running.wait(), timeout=5)
        output = self.config.paths.eval_root / state.job_id
        output.mkdir(parents=True)
        (output / "prompt_00.png").write_bytes(b"file")
        (output / "prompt_00.json").write_text('{"status":"succeeded"}')
        restarted = JobOrchestrator(self.config, self.registry, docker=MagicMock())
        recovered = await restarted.get_job_snapshot(state.job_id)
        self.assertEqual(recovered["error_code"], "AGENT_RESTARTED")
        self.assertEqual(recovered["samples"][0]["prompt_index"], 0)
        self.assertEqual(recovered["samples"][0]["file_sha256"], hashlib.sha256(b"file").hexdigest())
        self.assertEqual(recovered["samples"][0]["file_size_bytes"], 4)
        self.assertGreater(recovered["seq"], state.seq)
        self.assertIsNone(restarted.get_active_run_info())
        await asyncio.wait_for(self.orch.cancel_job(state.job_id), timeout=5)
        self.docker.stop.assert_called_once_with("eval-cid", timeout_sec=15, reason="user_cancel")
        self.assertEqual(state.status, "cancelled")
        self.assertEqual(state.samples[0]["prompt_index"], 0)
        self.assertFalse(self.orch._cluster_lock.locked())

    def test_zero_and_scaled_lora(self):
        eval_runner.attach_published_lora(None, self.asset, 0.0)
        # Numeric doubles exercise the actual hook including alpha / rank scaling
        # without importing torch or mounting real weights.
        class Scalar(float):
            dtype = "bf16"

            def __mul__(self, other):
                return Scalar(float(self) * other)

            def to(self, _):
                return self

        class Linear:
            weight = object()
            in_features = out_features = 1

        layer = Linear()
        layer.register_forward_hook = MagicMock()
        dit = SimpleNamespace(named_modules=lambda: [("block", layer)])
        down, up = Scalar(3), Scalar(4)
        down.ndim, down.shape, up.shape = 2, (2, 1), (1, 2)
        weights = {
            "diffusion_model.block.lora_down.weight": down, "diffusion_model.block.lora_up.weight": up,
            "diffusion_model.block.alpha": SimpleNamespace(item=lambda: 1.0),
        }
        tensors = MagicMock()
        tensors.safe_open.return_value.__enter__.return_value = SimpleNamespace(keys=weights.keys, get_tensor=weights.get)
        mock_torch = SimpleNamespace(nn=SimpleNamespace(Linear=Linear))
        functional = SimpleNamespace(linear=lambda x, w: Scalar(x * w))
        with patch.dict(sys.modules, {"torch": mock_torch, "safetensors": tensors, "torch.nn.functional": functional}):
            eval_runner.attach_published_lora(dit, self.asset, 0.5)
        hook = layer.register_forward_hook.call_args.args[0]
        self.assertEqual(hook(layer, (Scalar(2),), Scalar(1)), 1 + 2 * 3 * 4 * 0.5 / 2)
