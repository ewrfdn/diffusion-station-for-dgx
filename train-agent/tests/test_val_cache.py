"""Validation cache v2, exercising the host planner and staged scripts without a GPU."""
from __future__ import annotations

import asyncio
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from test_train_agent import _make_config
from train_agent.docker_runner import DockerRunner
from train_agent.master.orchestrator import JobOrchestrator
from train_agent.models import EvalJobSpec, PrecacheJobSpec, TrainJobSpec
from train_agent.plugins.backend_base import BackendValidationError, TrainJobContext
from train_agent.plugins.backends import val_cache
from train_agent.plugins.registry import PluginRegistry


class FakeTorch:
    @staticmethod
    def save(data, target):
        if isinstance(target, Path):
            target.write_text(json.dumps(data), encoding="utf-8")
        else:
            target.write(json.dumps(data).encode())

    @staticmethod
    def load(path, *, map_location, weights_only):
        if map_location != "cpu" or not weights_only:
            raise AssertionError("Expected CPU tensor-only loading")
        return json.loads(path.read_text(encoding="utf-8"))


class TestPromptCache(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = _make_config(base)
        model = self.cfg.paths.model_root / "m"
        model.mkdir(parents=True)
        (model / ".verified").write_text("rev")
        self.root = self.cfg.paths.val_cache_root
        self.orch = JobOrchestrator(self.cfg, PluginRegistry.default(), docker=MagicMock())
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._wait_containers_and_enforce = AsyncMock()
        client = self.enterContext(patch("train_agent.master.orchestrator.httpx.AsyncClient"))
        client.return_value.__aenter__.return_value.post.return_value.status_code = 200
        self.orch.local_executor.start_container = self._start
        self.encoder = {
            "model_profile_id": "minimax_h3_image", "model_revision_sha256": "rev",
            "backend_id": "diffsynth_studio", "cache_schema_version": "v1", "image_digest": "sha256:img",
            "text_encoder_precision": "bf16", "encoder_sha256": "1" * 64, "processor_sha256": "2" * 64,
        }
        self.encoded = []
        self.enterContext(patch.dict(sys.modules, {"torch": FakeTorch, "val_precache": self}))

    def _encode_prompts_with_diffsynth(self, spec):
        self.encoded.append([p["text"] for p in spec["prompts"]])
        return [dict(p, prompt_embeds="tensor:" + p["text"], text_token_tags=[42]) for p in spec["prompts"]]

    async def _start(self, req):
        container = req.docker_spec
        self.assertEqual(container.entrypoint, "python")
        self.assertEqual(container.command[0], "/workspace/output/val_cache.py")
        staged = self.cfg.paths.jobs_root / req.run_token.split(":")[0]
        self.assertIn(str(staged / "val_cache.py"), container.staged_files)
        DockerRunner(docker_bin="unused")._materialize_staged_files(container)
        source = staged / "run_spec.json"
        run = json.loads(source.read_text(encoding="utf-8"))
        run["val_cache_dir"] = str(self.root / run["feature_cache_id"])
        source.write_text(json.dumps(run), encoding="utf-8")
        script = str(staged / "val_cache.py")
        with patch.object(sys, "argv", [script, str(source)]), patch.object(sys, "path", sys.path.copy()):
            runpy.run_path(script, run_name="__main__")
        return "container"

    def spec(self, job_id, set_id, rows):
        prompts = [
            {"index": i, "label": f"{set_id}{i}", "text": text, "seed": seed,
                 "encoding_key": val_cache.digest({"kind": "val_embedding_v2", "text": text, "encoder": self.encoder})}
            for i, (text, seed) in enumerate(rows)
        ]
        key = val_cache.manifest_key(set_id, "m", prompts, self.encoder)
        return PrecacheJobSpec(
            job_id=job_id, feature_cache_id="vc2_" + key[5:29], cache_type="val_prompt",
            backend_id="diffsynth_studio", model_profile_id="minimax_h3_image",
            model_id="m", model_revision_sha256="rev", target_nodes=[self.cfg.node_id],
            trainer_image={"id": "img", "image_ref": "test:v1", "expected_digest": "sha256:img"},
            val_prompt_set_id=set_id, prompts=prompts, encoder_config=self.encoder, callback_url="http://test.invalid",
        )

    async def build(self, spec):
        job = await self.orch.submit_precache_job(spec)
        await self.orch._tasks[job.job_id]
        self.assertEqual(job.status, "succeeded", job.error_detail)
        return self.root / spec.feature_cache_id

    async def test_shared_hits_are_cpu_only_and_snapshot_seeds_do_not_leak(self):
        a = self.spec("a", "A", [("教室", 42), ("band", 7), ("教室", 2026)])
        b = self.spec("b", "B", [("band", 9), ("教室", 100)])
        # Submit simultaneously to ensure the second job rechecks after the first writer.
        one, two = await asyncio.gather(self.build(a), self.build(b))
        self.assertNotEqual(one, two)
        self.assertEqual(self.encoded, [["教室", "band"]])
        self.orch._run_preflight_and_align_images.assert_awaited_once()
        result = self.orch.get_job("a")["cache_result"]
        self.assertEqual(result["item_count"], 3)
        self.assertEqual(len(result["embeddings"]), 2)
        self.assertFalse((one / "embeddings.pt").exists())
        first = val_cache.load_cached_prompts(one)
        second = val_cache.load_cached_prompts(two)
        self.assertEqual([p["seed"] for p in first], [42, 7, 2026])
        self.assertEqual([(p["label"], p["index"], p["seed"]) for p in second], [("B0", 0, 9), ("B1", 1, 100)])
        self.assertEqual(second[1]["prompt_embeds"], first[0]["prompt_embeds"])
        self.assertEqual(second[1]["encoding_key"], first[2]["encoding_key"])
        await self.build(self.spec("c", "A", [("band", 9), ("教室", 101)]))
        self.assertEqual(len(self.encoded), 1)
        await self.build(self.spec("d", "A", [("band!", 9), ("教室", 101)]))
        self.assertEqual(self.encoded[-1], ["band!"])
        self.encoder["processor_sha256"] = "3" * 64
        await self.build(self.spec("e", "B", [("band", 9), ("教室", 100)]))
        self.assertEqual(self.encoded[-1], ["band", "教室"])

    async def test_manifest_and_vector_corruption_are_not_hits(self):
        spec = self.spec("a", "A", [("hello", 2), ("world", 3)])
        directory = await self.build(spec)
        entry = val_cache.verify_manifest(directory)["embeddings"][0]
        target = val_cache.verify_entry(self.root, entry)
        target.write_bytes(b"x" * target.stat().st_size)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            val_cache.load_cached_prompts(directory)
        await self.build(spec.model_copy(update={"job_id": "retry"}))
        self.assertEqual(self.encoded[-1], ["hello"])
        val_cache.verify_manifest(directory)
        (directory / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            val_cache.verify_manifest(directory)
        spec.prompts[0].text = "changed"
        with self.assertRaises(BackendValidationError):
            await self.orch.submit_precache_job(spec)

    async def test_reuse_only_rechecks_markers_and_never_starts_a_gpu(self):
        spec = self.spec("a", "A", [("hello", 1), ("world", 2)])
        directory = await self.build(spec)
        receipt = val_cache.verify_manifest(directory)["embeddings"][0]
        (directory / ".verified").unlink()
        with self.assertRaises(FileNotFoundError):
            val_cache.verify_manifest(directory)
        await self.build(spec.model_copy(update={"job_id": "republish", "reuse_only": True}))
        val_cache.verify_manifest(directory)
        target = val_cache.verify_entry(self.root, receipt)
        (target.parent / ".verified").unlink()
        with self.assertRaisesRegex(ValueError, "receipt"):
            val_cache.verify_manifest(directory)
        only = spec.model_copy(update={"job_id": "verify", "reuse_only": True})
        failed = await self.orch.submit_precache_job(only)
        await self.orch._tasks[failed.job_id]
        self.assertEqual(failed.status, "failed")
        self.assertIn("Cannot reuse 1", failed.error_detail)
        self.assertEqual(self.encoded, [["hello", "world"]])
        self.orch._run_preflight_and_align_images.assert_awaited_once()
        await self.build(spec.model_copy(update={"job_id": "repair"}))
        self.assertEqual(self.encoded[-1], ["hello"])
        val_cache.verify_manifest(directory)

    async def test_cancellation_holds_the_gpu_and_preserves_queued_inputs_until_stop(self):
        other = self.spec("b", "B", [("hello", 2)])
        await self.build(other)
        spec = self.spec("a", "A", [("hey", 1)])
        running, stopping, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def wait_for_cancel(_job):
            running.set()
            await asyncio.Event().wait()

        async def stop(cid, req):
            self.assertEqual(cid, "container")
            self.assertEqual(req.reason, "user_cancel")
            stopping.set()
            await stopped.wait()

        self.orch._wait_containers_and_enforce = wait_for_cancel
        self.orch.local_executor.stop_container = stop
        current = await self.orch.submit_precache_job(spec)
        await asyncio.wait_for(running.wait(), 5)
        eva = EvalJobSpec(
            job_id="eval_compare", backend_id=other.backend_id, model_profile_id=other.model_profile_id,
            model_id=other.model_id, trainer_image=other.trainer_image, val_cache_id=other.feature_cache_id,
            prompts=other.prompts, lora_asset_id="a", lora_filename="a.safetensors", lora_sha256="0" * 64,
            lora_weight=0.25, width=1024, height=768, callback_url="",
        )
        queued = await self.orch.submit_eval_job(eva)
        cancel = asyncio.create_task(self.orch.cancel_job(current.job_id))
        await asyncio.wait_for(stopping.wait(), 5)
        again = asyncio.create_task(self.orch.cancel_job(current.job_id))
        await asyncio.sleep(0)
        self.assertEqual(queued.status, "queued")
        self.assertEqual(current.status, "running")
        self.assertTrue(self.orch._cluster_lock.locked())
        for cache_id in (spec.feature_cache_id, other.feature_cache_id):
            with self.assertRaisesRegex(RuntimeError, "currently in use"):
                await self.orch.delete_cache(cache_id, "val_prompt")
        await self.orch.cancel_job(queued.job_id)
        stopped.set()
        await asyncio.wait_for(asyncio.gather(cancel, again), 5)
        self.assertEqual(current.status, "cancelled")
        self.assertFalse(self.orch._cluster_lock.locked())
        async with self.orch._val_cache_lock:
            deletion = asyncio.create_task(self.orch.delete_cache(other.feature_cache_id, "val_prompt"))
            await asyncio.sleep(0)
            with self.assertRaisesRegex(RuntimeError, "being deleted"):
                await self.orch.submit_eval_job(eva.model_copy(update={"job_id": "eval_race"}))
        self.assertTrue((await deletion).deleted_nodes)

    async def test_gc_preserves_queued_inputs_and_shared_entries(self):
        a = self.spec("a", "A", [("same", 1), ("single", 2)])
        b = self.spec("b", "B", [("same", 3)])
        await self.build(a)
        job = await self.orch.submit_precache_job(b)
        with self.assertRaises(RuntimeError):
            await self.orch.delete_cache(b.feature_cache_id, "val_prompt")
        await self.orch._tasks[job.job_id]
        result = await self.orch.delete_cache(a.feature_cache_id, "val_prompt")
        self.assertEqual(result.evicted_keys, [a.prompts[1].encoding_key])
        val_cache.verify_manifest(self.root / b.feature_cache_id)
        result = await self.orch.delete_cache(b.feature_cache_id, "val_prompt")
        self.assertEqual(result.evicted_keys, [a.prompts[0].encoding_key])
        self.assertFalse(list(self.root.rglob("*.pt")))

    async def test_legacy_cache_identity_and_pinned_training_input(self):
        v2 = self.spec("v2", "s", [("x", 0), ("x", 2**63 - 1)])
        directory = await self.build(v2)
        backend = self.orch.registry.get_backend(v2.backend_id)
        model = self.orch.registry.get_model(v2.model_profile_id)
        old = PrecacheJobSpec.model_validate({
            **v2.model_dump(), "feature_cache_id": "vc_legacy", "encoder_config": None,
            "prompts": [{"index": 0, "label": "", "text": "x", "seed": 7}],
        })
        expected = val_cache.digest({
            "cache_type": "val_prompt", "model_revision_sha256": "rev", "model_profile_id": v2.model_profile_id,
            "text_encoder_precision": "bf16", "prompts": [{"index": 0, "label": "", "text": "x", "seed": 7}],
            "backend_id": v2.backend_id, "cache_schema_version": "v1",
        })[:16]
        self.assertEqual(backend.compute_cache_key(old, model), expected)
        with self.assertRaisesRegex(ValueError, "reuse_only"):
            PrecacheJobSpec.model_validate({**old.model_dump(), "reuse_only": True})
        legacy = self.root / "vc_legacy"
        legacy.mkdir()
        FakeTorch.save([{"seed": 42}], legacy / "embeddings.pt")
        self.assertEqual(val_cache.load_cached_prompts(legacy), [{"seed": 42}])
        for cache_id in [v2.feature_cache_id, old.feature_cache_id]:
            train = TrainJobSpec(
                job_id="train", backend_id=v2.backend_id, model_profile_id=model.id, dataset_id="d",
                model_weights={"model_id": "m"}, target_nodes=["spark-0", "spark-1"], train_cache_id="train",
                validation={"enabled": True, "val_cache_id": cache_id},
                runtime={"trainer_image": v2.trainer_image, "callback_url": "http://test.invalid"},
            )
            output = self.cfg.paths.jobs_root / "train"
            ctx = TrainJobContext(train, model, self.cfg, "train:r0", output)
            root = backend.build_train_container(ctx, 0, 2)
            worker = backend.build_train_container(ctx, 1, 2)
            self.assertIsNone(worker.entrypoint)
            self.assertFalse(any("val-cache" in v for v in worker.volumes))
            if cache_id == old.feature_cache_id:
                self.assertIsNone(root.entrypoint)
                continue
            self.assertEqual(root.entrypoint, "python")
            src = output / "run_spec_rank0.json"
            run = json.loads(src.read_text(encoding="utf-8"))
            run["validation"]["val_cache_dir"] = str(directory)
            with patch.object(tempfile, "mkdtemp", return_value=str(output)):
                prepared = val_cache.prepare_training(run, src)
            self.assertNotEqual(prepared, src)
            rows = FakeTorch.load(output / "embeddings.pt", map_location="cpu", weights_only=True)
            self.assertEqual([p["seed"] for p in rows], [0, 2**63 - 1])
