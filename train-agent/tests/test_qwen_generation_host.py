"""Host protocol for Qwen validation, raw evaluations and candidate generation."""
from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_qwen_precache import PROFILE, prompt_request
from test_qwen_training import (
    DIGEST,
    IMAGE,
    P2_DIGEST,
    REF,
    TRAINER,
    QwenTrainingFixtures,
)
from train_agent.generation_inputs import write_json
from train_agent.master.evaluation import build_eval_container
from train_agent.master.generation import GenerationCoordinator
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.master.orchestrator import ManagedJobState
from train_agent.models import EvalJobSpec, WorkerHeartbeat
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.plugins.backends import eval_runner
from train_agent.sync import sha256_file

P4 = IMAGE.model_copy(update={"profile_tasks": {
    PROFILE: "v1:precache_train,precache_val,train_dit,evaluation,batch", PROFILE + ".encoder_digest": P2_DIGEST,
}})
GUIDANCE = {"cfg_scale": 2.75, "negative_prompt": "不要文字", "width": 512, "height": 384}


class QwenGenerationHost(QwenTrainingFixtures, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.docker.inspect_training_image.return_value = P4
        self.val = self.prompts()
        self.cache_key = prompt_request()[1]
        self.weights = self.cfg.paths.jobs_root / "raw/checkpoints/step_000004.safetensors"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"weights")
        self.runtime = {
            "model_profile_id": PROFILE, "backend_id": self.backend.id, "model_revision_sha256": "rev",
            "image_digest": DIGEST,
        }
        self.orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id="spark-1", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker",
            agent_version="0.5.0", hardware={"mem_available_gb": 100.0, "disk_free_gb": 200.0},
        ))

    def evaluation(self, count=1, **updates):
        images = []
        for prompt in self.val.prompts:
            for ordinal in range(count):
                i = len(images)
                params = {
                    **GUIDANCE, "steps": 40, "lora_weight": 0.5, "positive_prompt": prompt.text,
                    "seed": str(420 + i), "cache_seed": str(prompt.seed),
                    "runtime": {**self.runtime, "lora_sha256": sha256_file(self.weights)},
                    "source": {"run_id": "eval_a", "cache_key": self.cache_key},
                }
                if count > 1:
                    params["source"].update(group_id="group", candidate_id=f"candidate{i}",
                                            prompt_item_id=f"prompt{prompt.index}", prompt_index=prompt.index,
                                            ordinal=ordinal)
                images.append({"generated_image_id": f"gi_{i:032x}", "prompt_index": i, "retry_count": 0,
                               "params": params})
        spec = {
            **GUIDANCE, "model_profile_id": PROFILE, "backend_id": self.backend.id, "model_revision_sha256": "rev",
            "model_id": "model", "trainer_image": TRAINER, "cache_schema_version": "v1",
            "job_id": "eval_a", "val_cache_id": self.val.feature_cache_id, "prompts": self.val.prompts,
            "lora_sha256": sha256_file(self.weights), "lora_weight": 0.5,
            "checkpoint": {"job_id": "raw", "step": 4, "rank": 32, "alpha": 16, "target_modules": ["attn.to_q"]},
            "callback_url": "", "type": "batch" if count > 1 else "evaluation",
            "images_per_prompt": count, "images": images, "round_id": "gr_a",
        }
        return EvalJobSpec.model_validate({**spec, **updates})

    async def test_generation_capabilities_require_a_compatible_image_on_each_selected_node(self):
        caps = self.model.to_discovery_dict()["capabilities"]
        self.assertTrue(caps["parallel_generation"] and caps["negative_prompt"])
        self.assertEqual(list(caps["cfg_scale_range"]), [1.0, 10.0])
        self.assertEqual(caps["parallel_steps"], [])
        self.assertEqual(set(self.model.lora.target_modules), eval_runner.QWEN_TARGETS)
        path = "/api/v1/images/check-generation"
        query = {
            "backend_id": self.backend.id, "model_profile_id": PROFILE,
            "target_nodes": ["spark-0", "spark-1"], "image_ref": REF, "expected_digest": DIGEST,
        }
        with patch.object(RemoteWorkerClient, "inspect_training_image") as remote:
            for task in ("train_dit", "evaluation", "batch"):
                remote.return_value = P4
                response = await self.client.post(path, json={**query, "task": task})
                self.assertEqual(response.json(), {
                    "image_digest": DIGEST, "encoder_image_digest": P2_DIGEST, "task": task, "model_profile_id": PROFILE,
                })
                remote.return_value = IMAGE  # P3 can only do unguided rank-zero validation.
                response = await self.client.post(path, json={**query, "task": task})
                self.assertEqual(response.status_code, 409)
                self.assertIn("spark-1", response.json()["detail"])
        self.assertFalse(self.orch._jobs)

    async def test_sampling_and_dispatch_snapshot_mismatches_are_rejected(self):
        for invalid in ({"cfg_scale": 1}, {"cfg_scale": 10.1}, {"width": 513}, {"height": 513},
                        {"cfg_scale": 0.5, "negative_prompt": ""}, {"negative_prompt": "x" * 4001}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                spec = self.evaluation(images=[], round_id=None, **invalid)
                self.backend.validate_eval(spec, self.model)
        for field in ("negative_prompt", "steps"):
            body = self.evaluation().model_dump()
            body["inference_steps"] = 40
            body["images"][0]["params"][field] = "bad"
            with self.assertRaisesRegex(ValueError, field):
                EvalJobSpec.model_validate(body)
        for section, field in (("runtime", "image_digest"), ("runtime", "model_revision_sha256"),
                               ("runtime", "lora_sha256"), ("source", "cache_key")):
            job = self.evaluation()
            job.images[0].params[section][field] = "wrong"
            with self.assertRaisesRegex(ValueError, section):
                await self.orch.submit_eval_job(job)
        self.docker.inspect_training_image.return_value = IMAGE
        with self.assertRaisesRegex(BackendValidationError, "evaluation"):
            await self.orch.submit_eval_job(self.evaluation())
        self.assertFalse(self.orch._jobs)

    async def test_staged_qwen_uses_p2_validation_and_only_its_own_renderer(self):
        spec = self.evaluation(images=[], round_id=None, encoder_image_digest=P2_DIGEST, inference_steps=17)
        launch = build_eval_container(self.cfg, spec, self.model)
        files = {Path(path).name: content for path, content in launch.staged_files.items()}
        self.assertIn("qwen_image_21_generator.py", files)
        self.assertNotIn("h3_image_generator.py", files)
        run = json.loads(files["run_spec.json"])
        self.assertEqual((run["negative_prompt"], run["inference_steps"]), (GUIDANCE["negative_prompt"], 17))
        self.assertNotIn("callback_token", run)
        self.assertEqual(run["checkpoint"]["target_modules"], ["attn.to_q"])
        self.assertIn(f"{self.weights}:/workspace/asset.safetensors:ro", launch.volumes)
        cfg = replace(self.cfg, paths=replace(self.cfg.paths, lora_assets_root=self.root / "assets"))
        asset = cfg.paths.lora_assets_root / "pub" / "v1.safetensors"
        asset.parent.mkdir(parents=True)
        asset.write_bytes(self.weights.read_bytes())
        published = spec.model_copy(update={"checkpoint": None, "lora_asset_id": "pub", "lora_filename": asset.name})
        self.assertIn(f"{asset}:/workspace/asset.safetensors:ro", build_eval_container(cfg, published, self.model).volumes)

    async def test_base_only_dual_stages_model_without_weight_file_and_retries_one_image(self):
        from types import SimpleNamespace

        from train_agent.generation_inputs import inputs_dir

        body = self.evaluation().model_dump(exclude={"checkpoint", "lora_sha256"})
        body.update(node_mode="dual", base_only=True, inference_steps=40, lora_weight=0)
        for item in body["images"]:
            item["params"]["lora_weight"] = 0
            item["params"]["runtime"].pop("lora_sha256")
            item["params"]["source"].update(source_type="base", base_model_id="model")
        spec = EvalJobSpec.model_validate(body)
        self.weights.unlink()
        for field, extra in (("source", {"base_model_id": "wrong"}), ("source", {"lora_asset_id": "stale"}),
                             ("runtime", {"checkpoint_id": "stale"}), ("runtime", {"lora_sha256": "f" * 64})):
            changed = spec.model_dump()
            changed["images"][0]["params"][field].update(extra)
            with self.subTest(field=field, extra=extra), self.assertRaisesRegex(ValueError, field):
                EvalJobSpec.model_validate(changed)

        async def launch(coordinator, rid, renderer):
            token = coordinator.job.run_token
            self.assertFalse((inputs_dir(self.cfg, token) / "asset.safetensors").exists())
            for node in coordinator.job.target_nodes:
                launch_spec = renderer(node, rid)
                self.assertFalse(any("asset.safetensors" in mount for mount in launch_spec.volumes))
                run = json.loads(next(v for k, v in launch_spec.staged_files.items() if k.endswith("run_spec.json")))
                self.assertTrue(run["base_only"])
                self.assertNotIn("lora_sha256", run)
                self.assertEqual(run["encoder_image_digest"], P2_DIGEST)
            for image in coordinator.job.spec["images"]:
                status = "failed" if rid == "gr_a" and image["prompt_index"] == 1 else "succeeded"
                await self.orch.on_generation_committed(spec.job_id, token, {**image, "status": status})

        with (patch.object(RemoteWorkerClient, "inspect_training_image", return_value=P4),
              patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")) as sync,
              patch.object(RemoteWorkerClient, "verify_generation_inputs") as verify,
              patch.object(RemoteWorkerClient, "register_round") as register,
              patch.object(RemoteWorkerClient, "release_generation_inputs"),
              patch("train_agent.master.orchestrator.evaluation_weights", side_effect=AssertionError),
              patch("train_agent.master.evaluation.evaluation_weights", side_effect=AssertionError),
              patch.object(GenerationCoordinator, "launch", launch),
              patch.object(GenerationCoordinator, "watch_renderers", AsyncMock())):
            first = await self.orch.submit_eval_job(spec)
            await self.orch._tasks[first.job_id]
            self.assertEqual(first.status, "partial", first.error_detail)
            self.assertEqual(first.target_nodes, ["spark-0", "spark-1"])
            self.assertEqual([call.args[0].scope for call in sync.await_args_list], ["model", "generation_input"])
            self.assertIsNone(verify.await_args.args[0]["asset_sha256"])
            self.assertEqual([i["prompt_index"] for i in register.await_args.args[0]["images"]], [1])
            retry = EvalJobSpec.model_validate({
                **first.spec, "retry_count": 1, "round_id": "gr_b", "retry_indices": [1],
                "images": [{**body["images"][1], "retry_count": 1}],
            })
            second = await self.orch.submit_eval_job(retry)
            await self.orch._tasks[second.job_id]
            self.assertEqual(second.status, "succeeded", second.error_detail)
            self.assertEqual(second.target_nodes, ["spark-0"])
            self.assertEqual(register.await_count, 1)

    async def test_sparse_candidate_retry_reuses_seed_identity_and_only_failed_rows(self):
        spec = self.evaluation(2)
        seen = []

        async def launch(coordinator, rid, renderer):
            container = renderer("spark-0", rid)
            run = json.loads(next(s for p, s in container.staged_files.items() if p.endswith("run_spec.json")))
            self.assertEqual(run["encoder_image_digest"], P2_DIGEST)
            self.assertEqual(run["inference_steps"], 40)
            directory = coordinator.work / "rounds" / rid
            rows = json.loads((directory / "plan.json").read_bytes())["images"]
            seen.append([r["prompt_index"] for r in rows])
            for row in rows:
                gid, slot = row["generated_image_id"], row["prompt_index"]
                payload = json.loads((directory / "input" / gid / "params.json").read_bytes())
                self.assertEqual(payload["params"], spec.images[slot].params)
                tensors = json.loads((directory / "input" / gid / "prompt.pth").read_bytes())
                self.assertIsNone(tensors["prompt_embeds_mask"])
                self.assertIn("edit_image_pad_mask", tensors)
                status = "failed" if slot in (1, 5) and rid == "gr_a" else "succeeded"
                await self.orch.on_generation_committed(spec.job_id, coordinator.job.run_token, {**row, "status": status})

        with (patch.object(GenerationCoordinator, "launch", launch),
              patch.object(GenerationCoordinator, "watch_renderers", AsyncMock())):
            first = await self.orch.submit_eval_job(spec)
            await self.orch._tasks[first.job_id]
            self.assertEqual(first.status, "partial", first.error_detail)
            self.docker.inspect_training_image.return_value = None
            self.assertIs(await self.orch.submit_eval_job(spec), first)
            self.docker.inspect_training_image.return_value = P4
            retry = EvalJobSpec.model_validate({
                **first.spec, "retry_count": 1, "retry_indices": [1, 5], "round_id": "gr_retry",
                "images": [{**spec.images[i].model_dump(), "retry_count": 1} for i in (1, 5)],
            })
            altered = retry.model_copy(deep=True)
            altered.images[0].params["seed"] = "47"
            with self.assertRaisesRegex(RuntimeError, "identity or parameters"):
                await self.orch.submit_eval_job(altered)
            state = await self.orch.submit_eval_job(retry)
            await self.orch._tasks[state.job_id]
            self.assertEqual(state.status, "succeeded", state.error_detail)
        self.assertEqual(seen, [list(range(6)), [1, 5]])

    async def test_parallel_training_freezes_guidance_and_handles_an_empty_worker_shard(self):
        spec = self.spec(target_nodes=["spark-0", "spark-1"], validation={
            **GUIDANCE, "parallel_generation": True, "val_cache_id": self.val.feature_cache_id,
        }).with_profile_defaults(self.model)
        self.backend.validate_train(spec, self.model, P4)
        state = ManagedJobState(job_id="train", run_token="train:r0", kind="train", status="running",
                                current_stage="T_TRAINING", spec=spec.model_dump(),
                                target_nodes=spec.target_nodes, callback_url="")
        self.orch._jobs[state.job_id] = state
        coordinator = GenerationCoordinator(self.orch, state, self.val.feature_cache_id)
        from train_agent.generation_inputs import stage_inputs

        stage_inputs(self.cfg, state.run_token, self.val.feature_cache_id, "model")
        path = coordinator.work / "requests" / "step_000002.json"
        write_json(path, {"step": 2, "total_steps": 4, "reason": "periodic"})
        prompt = self.val.prompts[0]
        params = {
            **GUIDANCE, "steps": 40, "positive_prompt": prompt.text, "seed": str(prompt.seed),
            "runtime": {**self.runtime, "checkpoint_sha256": None},
            "source": {"job_id": state.job_id, "step": 2, "prompt_index": 0,
                       "train_cache_id": spec.train_cache_id, "cache_key": self.cache_key},
        }
        response = {"action": "generate", "round_id": "gr_step", "images": [{
            "generated_image_id": "gi_" + "a" * 32, "prompt_index": 0, "retry_count": 0, "params": params,
        }]}
        with (patch.object(coordinator, "_decision", return_value=response),
              patch.object(RemoteWorkerClient, "register_round") as remote):
            params["negative_prompt"] = "wrong"
            with self.assertRaisesRegex(ValueError, "negative_prompt"):
                await coordinator._handle_request(path)
            params.update(GUIDANCE)
            await coordinator._handle_request(path)
            self.assertEqual(remote.await_args.args[0]["images"], [])
        self.assertTrue((coordinator.work / "rounds/gr_step/plan.json").is_file())
        result = json.loads((coordinator.work / "decisions" / path.name).read_bytes())
        self.assertEqual(result, {"action": "generate", "step": 2, "round_id": "gr_step"})
