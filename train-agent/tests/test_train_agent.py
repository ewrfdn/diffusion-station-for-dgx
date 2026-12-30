from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

AGENT_SRC = Path(__file__).resolve().parents[1] / "src"
DOCKER_COMMON = Path(__file__).resolve().parents[1] / "docker" / "common"
for p in (str(AGENT_SRC), str(DOCKER_COMMON)):
    if p not in sys.path:
        sys.path.insert(0, p)

from contract_sdk import ContractWriter  # noqa: E402
from train_agent.config import AgentConfig, AuthConfig, LimitsConfig, NetworkConfig, PathsConfig  # noqa: E402
from train_agent.docker_runner import classify_container_exit  # noqa: E402
from train_agent.master.api import create_master_app  # noqa: E402
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState  # noqa: E402
from train_agent.models import (  # noqa: E402
    ActiveTaskState,
    ContainerLaunchSpec,
    ContainerStartRequest,
    ContainerStatus,
    HardwareTelemetry,
    NodeInventory,
    PrecacheJobSpec,
    ResolutionProfileSpec,
    RuntimeSpec,
    TrainerImageRef,
    TrainJobSpec,
    ValidationPromptItemSpec,
    ValidationSpec,
    WorkerHeartbeat,
)
from train_agent.plugins.backend_base import BackendValidationError, TrainJobContext  # noqa: E402
from train_agent.plugins.dataset_views import (  # noqa: E402
    build_diffsynth_sharded_csv_view,
    extract_images,
)
from train_agent.plugins.registry import PluginRegistry  # noqa: E402
from train_agent.worker.api import create_worker_app  # noqa: E402


def _write_tar(path: Path, entries: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _make_config(tmp: Path, role: str = "master") -> AgentConfig:
    return AgentConfig(
        role=role,  # type: ignore[arg-type]
        node_id="spark-0" if role == "master" else "spark-1",
        network=NetworkConfig(
            rdma_ip="10.0.0.10" if role == "master" else "10.0.0.11",
            worker_listen="10.0.0.11:9101",
        ),
        auth=AuthConfig(server_token="srv-tok", cluster_secret="cls-sec"),
        paths=PathsConfig(
            model_root=tmp / "model",
            dataset_root=tmp / "train-data",
            work_root=tmp / "train-work",
            state_dir=tmp / "train-work" / "agent-state",
        ),
        limits=LimitsConfig(heartbeat_timeout_sec=30, worker_lease_ttl_sec=45),
    )


class TestMasterQueries(unittest.IsolatedAsyncioTestCase):
    async def test_plugins_and_heartbeats_respond_during_master_collection(self) -> None:
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        started = asyncio.Event()
        release = threading.Event()

        def hardware(config: AgentConfig) -> HardwareTelemetry:
            self.assertNotEqual(threading.get_ident(), loop_thread)
            return HardwareTelemetry(gpu_util_pct=42)

        def inventory(config: AgentConfig) -> NodeInventory:
            loop.call_soon_threadsafe(started.set)
            self.assertTrue(release.wait(timeout=5), "Inventory scan blocked the event loop")
            return NodeInventory(models={"model1": "rev1"})

        with (
            tempfile.TemporaryDirectory() as td,
            patch("train_agent.master.orchestrator.collect_hardware_telemetry", hardware),
            patch("train_agent.master.orchestrator.collect_inventory", inventory),
        ):
            cfg = _make_config(Path(td))
            app = create_master_app(cfg, docker=MagicMock(), enable_watchdog=False)
            heartbeat = WorkerHeartbeat(
                node_id="spark-1", rdma_ip="10.0.0.11", rdma_ifname="rdma0",
                worker_api_url="http://worker.invalid", hardware=HardwareTelemetry(gpu_util_pct=81),
                inventory=NodeInventory(models={"model1": "rev1"}),
            )
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://master",
                headers={"Authorization": f"Bearer {cfg.auth.server_token}"},
            ) as client:
                for path in ("/api/v1/cluster/status", "/api/v1/models"):
                    with self.subTest(path=path):
                        started.clear()
                        release.clear()
                        query = asyncio.create_task(client.get(path))
                        try:
                            async with asyncio.timeout(3):
                                await started.wait()
                                plugins = await client.get("/api/v1/plugins")
                                ack = await client.post(
                                    "/internal/v1/nodes/heartbeat", json=heartbeat.model_dump(),
                                    headers={"X-Cluster-Secret": cfg.auth.cluster_secret},
                                )
                            self.assertEqual(plugins.status_code, 200)
                            self.assertEqual(ack.status_code, 200)
                            self.assertFalse(query.done())
                        finally:
                            release.set()
                            response = await asyncio.wait_for(query, timeout=3)
                        self.assertEqual(response.status_code, 200)
                        if path.endswith("/status"):
                            master, worker = response.json()["nodes"]
                            self.assertEqual(master["hardware"]["gpu_util_pct"], 42)
                            self.assertEqual(master["inventory"]["models"], {"model1": "rev1"})
                            self.assertEqual(worker["node_id"], heartbeat.node_id)
                            self.assertTrue(worker["online"])
                            self.assertGreaterEqual(worker["last_seen_sec_ago"], 0)
                        else:
                            self.assertEqual(response.json()["items"], [{
                                "model_id": "model1", "revision_sha256": "rev1",
                                "synced_nodes": [cfg.node_id, heartbeat.node_id],
                            }])
                metrics = await app.state.orchestrator._collect_node_metric_snapshots([cfg.node_id, heartbeat.node_id])
                self.assertEqual(metrics[cfg.node_id].gpu_util_pct, 42)
                self.assertEqual(metrics[heartbeat.node_id].gpu_util_pct, 81)


class TestTrainAgentSuite(unittest.TestCase):
    def test_plugin_registry_and_validation(self) -> None:
        reg = PluginRegistry.default()
        payload = reg.to_discovery_payload()
        self.assertEqual({m["id"] for m in payload["models"]}, {"minimax_h3_image", "qwen_image_21", "moss_image_base"})
        self.assertEqual(payload["models"][0]["id"], "minimax_h3_image")
        self.assertTrue(payload["backends"][0]["capabilities"]["supports_mid_train_validation"])
        self.assertTrue(payload["models"][0]["comfyui_lora_format"]["write_alpha_tensors"])

        model = reg.get_model("minimax_h3_image")
        backend = reg.get_backend("diffsynth_studio")

        # Reject :latest image tag
        with self.assertRaises(ValueError):
            TrainerImageRef(id="i1", image_ref="10.0.0.10:5000/h3:latest", expected_digest="sha256:abc")

        # Reject width/height in max_pixels mode
        with self.assertRaises(ValueError):
            ResolutionProfileSpec(name="720p_ar", mode="max_pixels", max_pixels=921600, width=1280, height=704)

        # Deterministic cache keys
        img = TrainerImageRef(id="img_1", image_ref="10.0.0.10:5000/h3:v1", expected_digest="sha256:123")
        p_train = PrecacheJobSpec(
            job_id="pc_1",
            feature_cache_id="fc_1",
            cache_type="train_feature",
            backend_id="diffsynth_studio",
            model_profile_id="minimax_h3_image",
            target_nodes=["spark-0", "spark-1"],
            model_id="mdl_1",
            model_revision_sha256="mrev",
            dataset_id="ds_1",
            dataset_manifest_sha256="drev",
            resolution_profile=ResolutionProfileSpec(name="720p_ar", mode="max_pixels", max_pixels=921600),
            trainer_image=img,
            callback_url="http://127.0.0.1:8000/api/internal/training/events",
        )
        backend.validate_precache(p_train, model)
        k1 = backend.compute_cache_key(p_train, model)
        self.assertEqual(len(k1), 16)

        p_val = PrecacheJobSpec(
            job_id="pc_2",
            feature_cache_id="vc_1",
            cache_type="val_prompt",
            backend_id="diffsynth_studio",
            model_profile_id="minimax_h3_image",
            target_nodes=["spark-0"],
            model_id="mdl_1",
            model_revision_sha256="mrev",
            val_prompt_set_id="vps_1",
            prompts=[ValidationPromptItemSpec(index=0, label="t", text="rainy anime street", seed=42)],
            trainer_image=img,
            callback_url="http://127.0.0.1:8000/api/internal/training/events",
        )
        backend.validate_precache(p_val, model)
        self.assertNotEqual(k1, backend.compute_cache_key(p_val, model))

        # Reject forbidden adaln_proj in target_modules
        bad_train = TrainJobSpec(
            job_id="tr_1",
            backend_id="diffsynth_studio",
            model_profile_id="minimax_h3_image",
            target_nodes=["spark-0", "spark-1"],
            dataset_id="ds_1",
            train_cache_id="fc_1",
            model_weights={"model_id": "mdl_1"},  # type: ignore[arg-type]
            lora={"rank": 64, "alpha": 32, "target_modules": ["attn.qkv_proj", "adaln_proj"]},  # type: ignore[arg-type]
            validation=ValidationSpec(enabled=False),
            runtime=RuntimeSpec(trainer_image=img, callback_url="http://127.0.0.1:8000/cb"),
        )
        with self.assertRaises(BackendValidationError):
            backend.validate_train(bad_train, model)

    def test_val_cache_mounted_exclusively_on_rank0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_config(tmp, "master")
            reg = PluginRegistry.default()
            model = reg.get_model("minimax_h3_image")
            backend = reg.get_backend("diffsynth_studio")
            img = TrainerImageRef(id="img_1", image_ref="10.0.0.10:5000/h3:v1", expected_digest="sha256:123")
            job = TrainJobSpec(
                job_id="tr_val_mount",
                backend_id="diffsynth_studio",
                model_profile_id="minimax_h3_image",
                target_nodes=["spark-0", "spark-1"],
                dataset_id="ds_1",
                train_cache_id="fc_1",
                model_weights={"model_id": "mdl_1"},  # type: ignore[arg-type]
                validation=ValidationSpec(enabled=True, val_cache_id="vc_1"),
                runtime=RuntimeSpec(trainer_image=img, callback_url="http://127.0.0.1:8000/cb"),
            )
            out_dir = tmp / "train-work" / "jobs" / "tr_val_mount"
            ctx = TrainJobContext(
                job=job,
                model=model,
                config=cfg,
                run_token="tr_val_mount:r0",
                job_output_dir=out_dir,
                init_lora_container_path="/workspace/output/init/init_lora.safetensors",
            )
            spec0 = backend.build_train_container(ctx, node_rank=0, world_size=2)
            spec1 = backend.build_train_container(ctx, node_rank=1, world_size=2)
            self.assertTrue(any("/workspace/val-cache:ro" in v for v in spec0.volumes))
            self.assertFalse(any("/workspace/val-cache" in v for v in spec1.volumes))
            self.assertIn("/workspace/output/run_spec_rank0.json", spec0.command)
            self.assertIn("/workspace/output/run_spec_rank1.json", spec1.command)
            spec0_key = str(out_dir / "run_spec_rank0.json")
            spec1_key = str(out_dir / "run_spec_rank1.json")
            self.assertIn(spec0_key, spec0.staged_files)
            self.assertIn(spec1_key, spec1.staged_files)
            run_spec0 = json.loads(spec0.staged_files[spec0_key])
            run_spec1 = json.loads(spec1.staged_files[spec1_key])
            self.assertEqual(run_spec0["node_rank"], 0)
            self.assertEqual(run_spec1["node_rank"], 1)
            self.assertEqual(run_spec0["init_lora_path"], "/workspace/output/init/init_lora.safetensors")

            # Verify collect_artifacts remaps /workspace/output/... to host job_output_dir
            (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (out_dir / "checkpoints" / "index.json").write_text(
                json.dumps([{"step": 50, "file_name": "step_000050.safetensors", "file_path": "/workspace/output/checkpoints/step_000050.safetensors"}]),
                encoding="utf-8",
            )
            (out_dir / "samples" / "step_000050").mkdir(parents=True, exist_ok=True)
            (out_dir / "samples" / "step_000050" / "manifest.json").write_text(
                json.dumps({"step": 50, "images": [{"prompt_index": 0, "image_path": "/workspace/output/samples/step_000050/prompt_00.png"}]}),
                encoding="utf-8",
            )
            arts = backend.collect_artifacts(out_dir)
            self.assertEqual(arts.checkpoints[0]["file_path"], str(out_dir / "checkpoints" / "step_000050.safetensors"))
            self.assertEqual(
                arts.samples[0]["images"][0]["image_path"],
                str(out_dir / "samples" / "step_000050" / "prompt_00.png"),
            )

    def test_training_timeouts_by_world_size_and_explicit_overrides(self) -> None:
        registry = PluginRegistry.default()
        model = registry.get_model("minimax_h3_image")
        backend = registry.get_backend("diffsynth_studio")
        image = TrainerImageRef(id="img_1", image_ref="h3:v1", expected_digest="sha256:123")
        cases = (
            (2, {}, 1800, 2400),
            (1, {}, 600, 1200),
            (2, {"pg_timeout_seconds": 600, "progress_stall_timeout_seconds": 1200}, 600, 1200),
            (1, {"pg_timeout_seconds": 900}, 900, 1200),
            (1, {"progress_stall_timeout_seconds": 2100}, 600, 2100),
        )
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            for world_size, overrides, expected_pg, expected_stall in cases:
                with self.subTest(world_size=world_size, overrides=overrides):
                    job = TrainJobSpec(
                        job_id="tr_timeout",
                        backend_id="diffsynth_studio",
                        model_profile_id="minimax_h3_image",
                        target_nodes=["spark-0", "spark-1"][:world_size],
                        dataset_id="ds_1",
                        train_cache_id="fc_1",
                        model_weights={"model_id": "mdl_1"},  # type: ignore[arg-type]
                        runtime=RuntimeSpec(trainer_image=image, callback_url="http://127.0.0.1:8000/cb", **overrides),
                    )
                    self.assertEqual(job.runtime.pg_timeout_seconds, expected_pg)
                    self.assertEqual(job.runtime.progress_stall_timeout_seconds, expected_stall)
                    ctx = TrainJobContext(
                        job=job, model=model, config=cfg, run_token="tr_timeout:r0", job_output_dir=Path(td)
                    )
                    for rank in range(world_size):
                        spec = backend.build_train_container(ctx, node_rank=rank, world_size=world_size)
                        self.assertFalse(any("/workspace/datasets" in v for v in spec.volumes))
                        self.assertIn(f"{cfg.paths.cache_root}:/workspace/cache:rw", spec.volumes)
                        staged = spec.staged_files[str(ctx.job_output_dir / f"run_spec_rank{rank}.json")]
                        self.assertEqual(json.loads(staged)["pg_timeout_seconds"], expected_pg)
                        self.assertEqual(spec.env["TRAIN_PG_TIMEOUT_SEC"], str(expected_pg))

    def test_webdataset_tar_index_matches_v1_csv_without_unpacking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dataset = Path(td) / "dataset"
            shards = dataset / "shards"
            shards.mkdir(parents=True)
            # Tar order and grouping differ from the original sorted, round-robin CSV order.
            _write_tar(shards / "shard_000.tar", [
                ("000003.webp", b"third"),
                ("000003.json", b'{"caption": " json fallback "}'),
                ("000001.png", b"first"),
                ("000001.json", b'{"caption": "overridden"}'),
                ("000001.txt", ' 第一行, "引号"\r\n第二行 '.encode()),
                ("000005.txt", b"no image"),
                ("000006.jpg", b"no prompt"),
            ])
            _write_tar(shards / "shard_001.tar", [
                ("000002.txt", b" second "),
                ("000002.jpg", b"second"),
                ("000004.jpeg", b"fourth"),
                ("000004.txt", b"fourth"),
                ("000004.json", b'{"caption": "overridden too"}'),
                ("000007.txt", b" "),
                ("000007.png", b"blank txt"),
                ("000007.json", b'{"caption": "blank txt still wins"}'),
            ])
            expected = [
                (
                    'image,prompt,sample_id\r\nimages/000001.png,"第一行, ""引号""\r\n第二行",000001\r\n'
                    "images/000003.webp,json fallback,000003\r\n"
                ),
                'image,prompt,sample_id\r\nimages/000002.jpg,second,000002\r\nimages/000004.jpeg,fourth,000004\r\n',
            ]
            result = build_diffsynth_sharded_csv_view(dataset, num_shards=2)
            self.assertEqual(result.sample_count, 4)
            self.assertEqual(result.csv_sha256, [hashlib.sha256(s.encode()).hexdigest() for s in expected])
            self.assertEqual([s.sample_id for s in result.shards[1]], ["000002", "000004"])
            self.assertEqual([p.name for p in dataset.iterdir()], ["shards"])

            destination = Path(td) / "temporary"
            extract_images([result.shards[1][0], result.shards[0][1]], destination)
            self.assertEqual({p.name: p.read_bytes() for p in (destination / "images").iterdir()},
                             {"000002.jpg": b"second", "000003.webp": b"third"})
            self.assertFalse((dataset / "unpacked").exists())

            legacy = dataset / "unpacked"
            legacy.mkdir()
            (legacy / ".unpacked_rev").write_text("")
            stale = legacy / "canonical_manifest.jsonl"
            stale.write_bytes(b"stale")
            self.assertEqual(build_diffsynth_sharded_csv_view(dataset, 2), result)
            self.assertEqual(stale.read_bytes(), b"stale")
            self.assertFalse((legacy / "views").exists())

    def test_worker_plans_shards_without_extracting_or_returning_captions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td), "worker")
            dataset = cfg.paths.dataset_root / "ds"
            (dataset / "shards").mkdir(parents=True)
            _write_tar(dataset / "shards/shard_000.tar", [("1.jpg", b"image"), ("1.txt", b"caption")])
            headers = {"X-Cluster-Secret": cfg.auth.cluster_secret}
            with TestClient(create_worker_app(cfg, enable_heartbeat_loop=False)) as client:
                response = client.post("/worker/v1/datasets/plan-shards", headers=headers, json={"dataset_id": "ds"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {
                    "dataset_id": "ds", "sample_count": 1,
                    "csv_sha256": build_diffsynth_sharded_csv_view(dataset, 2).csv_sha256,
                })
            self.assertFalse((dataset / "unpacked").exists())

    def test_webdataset_rejects_unsafe_members_and_duplicate_samples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dataset = Path(td)
            shards = dataset / "shards"
            shards.mkdir()
            path = shards / "a.tar"
            for name in ("../x.png", "/x.png", "sub/x.png", r"..\x.png", "C:x.png"):
                with self.subTest(name=name):
                    _write_tar(path, [(name, b"image")])
                    with self.assertRaisesRegex(ValueError, "Unsafe"):
                        build_diffsynth_sharded_csv_view(dataset, 1)
            with tarfile.open(path, "w") as archive:
                link = tarfile.TarInfo("x.jpg")
                link.type = tarfile.SYMTYPE
                link.linkname = "../other"
                archive.addfile(link)
            with self.assertRaisesRegex(ValueError, "regular"):
                build_diffsynth_sharded_csv_view(dataset, 1)

            _write_tar(path, [("a.png", b"image"), ("a.txt", b"caption"), ("a.json", b"{}")])
            for duplicate in ("a.jpg", "a.png", "a.txt", "a.json"):
                with self.subTest(duplicate=duplicate):
                    _write_tar(shards / "b.tar", [(duplicate, b"other")])
                    with self.assertRaisesRegex(ValueError, "Duplicate"):
                        build_diffsynth_sharded_csv_view(dataset, 1)

    def test_webdataset_extract_verifies_ranges_and_preserves_existing_images(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dataset = Path(td)
            path = dataset / "shards" / "a.tar"
            path.parent.mkdir()
            image = b"real bytes" * 120_000
            meta = {"caption": "caption", "sha256": hashlib.sha256(image).hexdigest()}
            _write_tar(path, [("a.json", json.dumps(meta).encode()), ("a.jpg", image)])
            samples = build_diffsynth_sharded_csv_view(dataset, 1).shards[0]
            destination = dataset / "temporary"
            extract_images(samples, destination)
            target = destination / "images/a.jpg"
            self.assertEqual(target.read_bytes(), image)
            with self.assertRaises(FileExistsError):
                extract_images(samples, destination)
            self.assertEqual(target.read_bytes(), image)

            failed = dataset / "failed"
            with path.open("r+b") as archive:
                archive.seek(samples[0].offset_data)
                archive.write(b"X")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                extract_images(samples, failed)
            self.assertFalse((failed / "images/a.jpg").exists())
            with path.open("r+b") as archive:
                archive.truncate(samples[0].offset_data + len(image) - 1)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                extract_images(samples, failed)
            self.assertFalse((failed / "images/a.jpg").exists())

    def test_4_tier_container_exit_classification_p0_5(self) -> None:
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=0, oom_killed=False, stop_requested=False, stop_reason=None),
            "succeeded",
        )
        # cgroup --memory 116g OOMKill emits exit_code=137 + oom_killed=True -> MUST be oom_killed!
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=137, oom_killed=True, stop_requested=False, stop_reason=None),
            "oom_killed",
        )
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=137, oom_killed=True, stop_requested=True, stop_reason="user_cancel"),
            "oom_killed",
        )
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=42, oom_killed=False, stop_requested=False, stop_reason=None),
            "oom_killed",
        )
        # Agent-initiated user cancel
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=137, oom_killed=False, stop_requested=True, stop_reason="user_cancel"),
            "cancelled",
        )
        # Agent-initiated peer failure stop
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=137, oom_killed=False, stop_requested=True, stop_reason="peer_failed"),
            "peer_failed",
        )
        # External kill without stop_requested -> NOT cancelled!
        self.assertEqual(
            classify_container_exit(state="exited", exit_code=137, oom_killed=False, stop_requested=False, stop_reason=None),
            "container_killed_externally",
        )

    def test_init_checkpoint_materialization_and_resume_completeness_p0_2_p0_3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_config(tmp, "master")
            mock_docker = MagicMock()
            mock_docker.cleanup_zombies.return_value = []
            orch = JobOrchestrator(cfg, PluginRegistry.default(), docker=mock_docker)

            # P0-3: materialize init checkpoint into child job dir
            parent_ckpt = tmp / "parent_step_750.safetensors"
            parent_ckpt.write_bytes(b"fake-safetensors-payload")
            expected_sha = hashlib.sha256(b"fake-safetensors-payload").hexdigest()
            dest = orch.materialize_init_checkpoint(
                job_id="train_child_002",
                source_path=parent_ckpt,
                checkpoint_id="ckpt_parent_750",
                expected_sha256=expected_sha,
            )
            self.assertEqual(dest, cfg.paths.jobs_root / "train_child_002" / "init" / "init_lora.safetensors")
            self.assertTrue((dest.parent / "manifest.json").is_file())

            # P0-2: validate multi-rank resume state completeness & rolling pruning
            job_dir = cfg.paths.jobs_root / "train_child_002"
            writer = ContractWriter(job_dir)
            for step in (250, 500, 750):
                sdir = writer.resume_states_dir / f"step_{step:06d}"
                sdir.mkdir(parents=True)
                (sdir / "random_states_0.pkl").write_bytes(b"r0")
                (sdir / "random_states_1.pkl").write_bytes(b"r1")
                writer.finalize_resume_state(
                    step=step, epoch=1.0, step_dir=sdir, complete_ranks=[0, 1], keep_last_snapshots=2
                )
            # Rolling window keeps only 500 & 750 (250 pruned)
            self.assertFalse((writer.resume_states_dir / "step_000250").exists())
            self.assertTrue((writer.resume_states_dir / "step_000750").is_dir())

            latest = orch.validate_resume_state_completeness(job_dir, expected_world_size=2)
            self.assertEqual(latest["step"], 750)

            # Removing rank-1 RNG state must fail validation!
            (writer.resume_states_dir / "step_000750" / "random_states_1.pkl").unlink()
            with self.assertRaises(FileNotFoundError):
                orch.validate_resume_state_completeness(job_dir, expected_world_size=2)

            # Tail cleanup removes step > 500
            writer.append_metric(step=500, total_steps=1000, epoch=1.0, loss=0.1, lr=1e-4, step_time_sec=10.0)
            writer.append_metric(step=505, total_steps=1000, epoch=1.1, loss=0.09, lr=1e-4, step_time_sec=10.0)
            orch.cleanup_resume_tail_files(job_dir, resume_step=500)
            kept = [json.loads(line)["step"] for line in writer.metrics_path.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(kept, [500])

    def test_master_worker_http_lease_and_conflict_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            master_cfg = _make_config(tmp / "m", "master")
            worker_cfg = _make_config(tmp / "w", "worker")

            mock_docker_m = MagicMock()
            mock_docker_m.cleanup_zombies.return_value = []
            master_app = create_master_app(master_cfg, docker=mock_docker_m, enable_watchdog=False)

            mock_docker_w = MagicMock()
            mock_docker_w.start.return_value = "cid_worker_1"
            mock_docker_w.inspect_status.return_value = ContainerStatus(
                container_id="cid_worker_1",
                container_name="c1",
                run_token="job_a:r0",
                state="running",
            )
            mock_docker_w.stop.return_value = ContainerStatus(
                container_id="cid_worker_1",
                container_name="c1",
                run_token="job_a:r0",
                state="exited",
                exit_code=137,
                stop_requested=True,
                stop_reason="lease_expired",
                classification="lease_expired",
            )
            worker_app = create_worker_app(worker_cfg, docker=mock_docker_w, enable_heartbeat_loop=False)

            with TestClient(master_app) as mc, TestClient(worker_app) as wc:
                # Master auth check
                self.assertEqual(mc.get("/api/v1/plugins").status_code, 401)
                r = mc.get("/api/v1/plugins", headers={"Authorization": "Bearer srv-tok"})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["models"][0]["id"], "minimax_h3_image")

                # Worker reports stale active task unknown to Master -> Master responds lease.action = "abort"
                hb = WorkerHeartbeat(
                    node_id="spark-1",
                    rdma_ip="10.0.0.11",
                    rdma_ifname="enp1s0f0np0",
                    worker_api_url="http://worker.invalid",
                    hardware=HardwareTelemetry(mem_total_gb=128.0, mem_available_gb=115.0),
                    active_task=ActiveTaskState(run_token="orphan_job:r0", container_id="cid_old", state="running"),
                )
                hb_res = mc.post(
                    "/internal/v1/nodes/heartbeat",
                    json=hb.model_dump(),
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(hb_res.status_code, 200)
                self.assertEqual(hb_res.json()["lease"]["action"], "abort")

                # Worker starts container for job_a:r0, then rejects job_b:r0 with 409 Conflict
                start_a = ContainerStartRequest(
                    run_token="job_a:r0",
                    stage="T_TRAINING",
                    docker_spec=ContainerLaunchSpec(container_name="c1", image_ref="10.0.0.10:5000/h3:v1"),
                )
                res_a = wc.post(
                    "/worker/v1/containers/start",
                    json=start_a.model_dump(),
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(res_a.status_code, 200)

                start_b = ContainerStartRequest(
                    run_token="job_b:r0",
                    stage="T_TRAINING",
                    docker_spec=ContainerLaunchSpec(container_name="c2", image_ref="10.0.0.10:5000/h3:v1"),
                )
                res_b = wc.post(
                    "/worker/v1/containers/start",
                    json=start_b.model_dump(),
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(res_b.status_code, 409)

                # Simulate 45s lease expiry on Worker -> self-stops container & frees lease
                runtime = worker_app.state.runtime
                runtime.lease.expires_at_monotonic = time.monotonic() - 1.0
                expired = asyncio.run(runtime.check_local_lease_expiry())
                self.assertTrue(expired)
                self.assertIsNone(runtime.lease)
                mock_docker_w.stop.assert_called_once()

                # Worker cache deletion deletes local directory & rejects invalid cache_id
                w_cache_dir = worker_cfg.paths.cache_root / "fc_test_del"
                (w_cache_dir / "shard_1").mkdir(parents=True)
                (w_cache_dir / "shard_1" / "0.pth").write_bytes(b"worker-cache-bytes")
                w_del = wc.delete(
                    "/worker/v1/caches/fc_test_del",
                    params={"cache_type": "train_feature"},
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(w_del.status_code, 200)
                self.assertTrue(w_del.json()["ok"])
                self.assertTrue(w_del.json()["existed"])
                self.assertGreater(w_del.json()["freed_bytes"], 0)
                self.assertFalse(w_cache_dir.exists())

                # Master cache deletion cleans local cache and flags offline Worker in failed_nodes
                # Keep cleanup entirely in-process. The synthetic worker from the
                # lease test must not receive requests through a real HTTP transport.
                worker = master_app.state.orchestrator._workers["spark-1"]
                worker.last_seen_monotonic = time.monotonic() - master_cfg.limits.heartbeat_timeout_sec - 1
                m_cache_dir = master_cfg.paths.cache_root / "fc_master_del"
                (m_cache_dir / "shard_0").mkdir(parents=True)
                (m_cache_dir / "shard_0" / "0.pth").write_bytes(b"master-cache-bytes")
                m_del = mc.delete(
                    "/api/v1/caches/fc_master_del",
                    params={"cache_type": "train_feature", "target_nodes": "spark-0,spark-2-offline"},
                    headers={"Authorization": "Bearer srv-tok"},
                )
                self.assertEqual(m_del.status_code, 200)
                body = m_del.json()
                self.assertIn("spark-0", body["deleted_nodes"])
                self.assertIn("spark-2-offline", body["failed_nodes"])
                self.assertFalse(m_cache_dir.exists())

                # Worker job artifact deletion deletes local jobs/<job_id>
                w_job_dir = worker_cfg.paths.jobs_root / "train_test_del"
                (w_job_dir / "logs").mkdir(parents=True)
                (w_job_dir / "logs" / "worker.log").write_bytes(b"worker-job-logs")
                w_jdel = wc.delete(
                    "/worker/v1/jobs/train_test_del/artifacts",
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(w_jdel.status_code, 200)
                self.assertTrue(w_jdel.json()["ok"])
                self.assertTrue(w_jdel.json()["existed"])
                self.assertGreater(w_jdel.json()["freed_bytes"], 0)
                self.assertFalse(w_job_dir.exists())

                # Master job deletion cleans local jobs/<job_id> + agent-state/<job_id>.json
                m_job_dir = master_cfg.paths.jobs_root / "train_master_del"
                (m_job_dir / "checkpoints").mkdir(parents=True)
                (m_job_dir / "checkpoints" / "step_000100.safetensors").write_bytes(b"fake-lora-weights")
                m_state_file = master_cfg.paths.state_dir / "train_master_del.json"
                m_state_file.parent.mkdir(parents=True, exist_ok=True)
                m_state_file.write_text('{"job_id": "train_master_del"}', encoding="utf-8")
                m_jdel = mc.delete(
                    "/api/v1/jobs/train_master_del",
                    params={"target_nodes": "spark-0,spark-2-offline"},
                    headers={"Authorization": "Bearer srv-tok"},
                )
                self.assertEqual(m_jdel.status_code, 200)
                jbody = m_jdel.json()
                self.assertIn("spark-0", jbody["deleted_nodes"])
                self.assertIn("spark-2-offline", jbody["failed_nodes"])
                self.assertGreater(jbody["total_freed_bytes"], 0)
                self.assertFalse(m_job_dir.exists())
                self.assertFalse(m_state_file.exists())

    def test_training_sample_hashes_for_legacy_manifests_and_rewritten_steps(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        registry = PluginRegistry.default()
        orch = JobOrchestrator(_make_config(root), registry, docker=MagicMock())
        job = ManagedJobState(
            job_id="train_sample", kind="train", run_token="train_sample:r1", status="running",
            current_stage="T_TRAINING", target_nodes=["spark-0"], spec={}, callback_url="",
            node_containers={"spark-0": "cid"},
        )
        output = orch.config.paths.jobs_root / job.job_id
        writer = ContractWriter(output)

        def publish(step: int, data: bytes) -> None:
            relative = f"samples/step_{step:06d}/prompt_00.png"
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            writer.write_sample_manifest(
                step=step, checkpoint_file=None,
                images=[{"prompt_index": 0, "image_path": f"/workspace/output/{relative}"}],
            )

        publish(0, b"baseline")
        publish(50, b"old")

        async def on_exit(cid):
            # A new manifest can land in the final polling interval.
            publish(50, b"new")
            return ContainerStatus(
                container_id=cid, container_name="test", run_token=job.run_token,
                state="exited", classification="succeeded", exit_code=0,
            )

        orch.local_executor.container_status = on_exit
        events = orch.subscribe_sse(job.job_id)
        asyncio.run(orch._monitor_training_until_done(job, output, registry.get_backend("diffsynth_studio")))
        self.assertEqual(events.qsize(), 3)
        for step, data in [(0, b"baseline"), (50, b"old"), (50, b"new")]:
            event = events.get_nowait()
            self.assertEqual(event["type"], "validation_samples")
            self.assertEqual(event["payload"]["step"], step)
            image = event["payload"]["images"][0]
            self.assertEqual(image["file_sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(image["file_size_bytes"], len(data))

    def test_h3_trainer_batch_plan_ema_and_step0_samples(self) -> None:
        docker_diffsynth = Path(__file__).resolve().parents[1] / "docker" / "diffsynth"
        if str(docker_diffsynth) not in sys.path:
            sys.path.insert(0, str(docker_diffsynth))
        import diffsynth_h3_train as h3_train  # noqa: E402

        # Exact grad_accum tail-drop math (e.g., 593 samples / 2 ranks -> 297 batches -> 296 usable, 37 steps)
        self.assertEqual(h3_train._compute_epoch_batch_plan(297, 8), (296, 37))
        self.assertEqual(h3_train._compute_epoch_batch_plan(296, 8), (296, 37))
        self.assertEqual(h3_train._compute_epoch_batch_plan(300, 8), (296, 37))
        # Smoke-test dataset smaller than grad_accum falls back to 1 step covering all batches
        self.assertEqual(h3_train._compute_epoch_batch_plan(3, 8), (3, 1))

        # EMA warmup and smoothing
        ema1 = h3_train._update_ema(None, 0.70, 0.9)
        self.assertAlmostEqual(ema1, 0.70, places=6)
        ema2 = h3_train._update_ema(ema1, 0.50, 0.9)
        self.assertAlmostEqual(ema2, 0.68, places=6)

        # ContractWriter ema_loss + raw_loss + Step 0 baseline sample manifest preserved on resume cleanup
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_config(tmp, "master")
            reg = PluginRegistry.default()
            orch = JobOrchestrator(cfg, reg)
            job_dir = tmp / "job_step0"
            writer = ContractWriter(job_dir)
            writer.append_metric(
                step=1,
                total_steps=37,
                epoch=0.027,
                loss=0.65,
                ema_loss=0.65,
                lr=4e-5,
                step_time_sec=26.1,
                samples_per_sec=0.61,
            )
            fake_ckpt = writer.checkpoints_dir / "step_000025.safetensors"
            fake_ckpt.write_bytes(b"ckpt-bytes")
            ckpt_entry = writer.record_checkpoint(
                step=25,
                epoch=0.675,
                loss=0.33,
                raw_loss=0.41,
                file_path=fake_ckpt,
            )
            self.assertAlmostEqual(ckpt_entry["loss"], 0.33, places=6)
            self.assertAlmostEqual(ckpt_entry["raw_loss"], 0.41, places=6)

            writer.write_sample_manifest(
                step=0,
                checkpoint_file=None,
                images=[{"prompt_index": 0, "image_path": "/workspace/output/samples/step_000000/prompt_00.png"}],
            )
            writer.write_sample_manifest(
                step=50,
                checkpoint_file="step_000050.safetensors",
                images=[{"prompt_index": 0, "image_path": "/workspace/output/samples/step_000050/prompt_00.png"}],
            )
            backend = reg.get_backend("diffsynth_studio")
            arts = backend.collect_artifacts(job_dir)
            self.assertEqual([int(s["step"]) for s in arts.samples], [0, 50])
            self.assertEqual(
                arts.samples[0]["images"][0]["image_path"],
                str(job_dir / "samples" / "step_000000" / "prompt_00.png"),
            )

            # Cleanup tail after resume_step=25 drops step_000050 but preserves step_000000 baseline
            orch.cleanup_resume_tail_files(job_dir, resume_step=25)
            self.assertTrue((job_dir / "samples" / "step_000000" / "manifest.json").is_file())
            self.assertFalse((job_dir / "samples" / "step_000050").exists())

            # ValidationSpec defaults eval_at_step_zero to True
            val_spec = ValidationSpec(enabled=True, val_cache_id="vc_1")
            self.assertTrue(val_spec.eval_at_step_zero)

    def test_timestep_weighting_and_training_adapter_staging(self) -> None:
        docker_diffsynth = Path(__file__).resolve().parents[1] / "docker" / "diffsynth"
        if str(docker_diffsynth) not in sys.path:
            sys.path.insert(0, str(docker_diffsynth))
        import diffsynth_h3_train as h3_train  # noqa: E402
        from train_agent.sync import verify_directory_manifest  # noqa: E402

        # 1. Timestep weighting presets & interpolation
        w_pdd = h3_train._compute_timestep_weights(6, "pdd_balanced")
        assert w_pdd is not None
        self.assertEqual(len(w_pdd), 6)
        self.assertAlmostEqual(sum(w_pdd) / len(w_pdd), 1.0, places=6)
        self.assertLess(w_pdd[0], w_pdd[4])
        self.assertIsNone(h3_train._compute_timestep_weights(6, "bell"))
        w_interp = h3_train._compute_timestep_weights(10, "detail_focus")
        assert w_interp is not None
        self.assertEqual(len(w_interp), 10)
        self.assertAlmostEqual(sum(w_interp) / len(w_interp), 1.0, places=6)
        with self.assertRaises(ValueError):
            h3_train._compute_timestep_weights(6, "invalid_curve")

        # 2. Key parser & Diffusers layout translator for Training Adapters
        self.assertEqual(
            h3_train._parse_lora_safetensors_key("diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight"),
            ("blocks.0.attn.qkv_proj", "down"),
        )
        self.assertEqual(
            h3_train._parse_lora_safetensors_key("base_model.model.blocks.3.mlp.fc1.lora_B.default.weight"),
            ("blocks.3.mlp.fc1", "up"),
        )
        self.assertEqual(
            h3_train._parse_lora_safetensors_key("transformer.transformer_blocks.2.attn.to_q.alpha"),
            ("transformer_blocks.2.attn.to_q", "alpha"),
        )
        self.assertEqual(
            h3_train._translate_diffusers_module_key("transformer_blocks.2.attn.to_q"),
            ("blocks.2.attn.qkv_proj", "q", False),
        )
        self.assertEqual(
            h3_train._translate_diffusers_module_key("transformer_blocks.2.attn.to_out.0"),
            ("blocks.2.attn.out_proj", None, False),
        )
        self.assertEqual(
            h3_train._translate_diffusers_module_key("transformer_blocks.2.ff.net.0.proj"),
            ("blocks.2.mlp.fc1", None, True),
        )
        self.assertEqual(
            h3_train._translate_diffusers_module_key("transformer_blocks.2.ff.net.2"),
            ("blocks.2.mlp.fc2", None, False),
        )

        # 3. Coexisting init_lora + training_adapter staging & manifest verification + container run_spec
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_config(tmp, "master")
            reg = PluginRegistry.default()
            orch = JobOrchestrator(cfg, reg)
            model = reg.get_model("minimax_h3_image")
            backend = reg.get_backend("diffsynth_studio")

            init_src = tmp / "parent_step50.safetensors"
            init_src.write_bytes(b"init-lora-bytes")
            ta_src = tmp / "fizgig_training_adapter.safetensors"
            ta_src.write_bytes(b"training-adapter-bytes")

            orch.materialize_init_checkpoint(job_id="tr_ta", source_path=init_src, checkpoint_id="ckpt_50")
            orch.materialize_training_adapter(job_id="tr_ta", source_path=ta_src)

            init_dir = cfg.paths.jobs_root / "tr_ta" / "init"
            verify_directory_manifest(init_dir, verify_hashes=True)
            manifest = json.loads((init_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [f["rel_path"] for f in manifest["files"]],
                ["init_lora.safetensors", "training_adapter.safetensors"],
            )

            img = TrainerImageRef(id="img_1", image_ref="10.0.0.10:5000/h3:v7", expected_digest="sha256:123")
            job = TrainJobSpec(
                job_id="tr_ta",
                backend_id="diffsynth_studio",
                model_profile_id="minimax_h3_image",
                target_nodes=["spark-0", "spark-1"],
                dataset_id="ds_1",
                train_cache_id="fc_1",
                model_weights={"model_id": "mdl_1", "training_adapter": str(ta_src)},  # type: ignore[arg-type]
                training={"timestep_weighting": "pdd_balanced", "training_adapter_strength": 0.9},  # type: ignore[arg-type]
                validation=ValidationSpec(enabled=False),
                runtime=RuntimeSpec(trainer_image=img, callback_url="http://127.0.0.1:8000/cb"),
            )
            backend.validate_train(job, model)
            ctx = TrainJobContext(
                job=job,
                model=model,
                config=cfg,
                run_token="tr_ta:r0",
                job_output_dir=cfg.paths.jobs_root / "tr_ta",
                init_lora_container_path="/workspace/output/init/init_lora.safetensors",
                training_adapter_container_path="/workspace/output/init/training_adapter.safetensors",
            )
            spec0 = backend.build_train_container(ctx, node_rank=0, world_size=2)
            run_spec0 = json.loads(spec0.staged_files[str(cfg.paths.jobs_root / "tr_ta" / "run_spec_rank0.json")])
            self.assertEqual(run_spec0["training_adapter_path"], "/workspace/output/init/training_adapter.safetensors")
            self.assertEqual(run_spec0["training"]["timestep_weighting"], "pdd_balanced")
            self.assertAlmostEqual(run_spec0["training"]["training_adapter_strength"], 0.9, places=6)

    @patch("train_agent.registry.docker_basic_auth", new=lambda host: None)
    def test_private_registry_and_multi_node_image_delete(self) -> None:
        import httpx
        from unittest.mock import AsyncMock, patch
        from train_agent.registry import RegistryDeleteOutcome, delete_from_private_registry, parse_image_ref

        self.assertEqual(
            parse_image_ref("192.168.100.1:5000/h3-diffsynth:2026.12.1-arm64"),
            ("192.168.100.1:5000", "h3-diffsynth", "2026.12.1-arm64"),
        )
        self.assertEqual(
            parse_image_ref("192.168.100.1:5000/team/h3@sha256:deadbeef"),
            ("192.168.100.1:5000", "team/h3", "sha256:deadbeef"),
        )
        self.assertEqual(parse_image_ref("ubuntu:24.04"), ("", "ubuntu", "24.04"))

        # 1. Registry v2 checks that the digest isn't shared and verifies removal.
        calls: list[tuple[str, str]] = []
        digest = "sha256:" + "a" * 64
        tags = {"name": "h3-diffsynth", "tags": ["2026.12.1-arm64"]}

        def _handler_ok(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, str(request.url)))
            if request.method == "HEAD":
                if any(method == "DELETE" for method, _ in calls):
                    return httpx.Response(404)
                return httpx.Response(200, headers={"Docker-Content-Digest": digest})
            if request.method == "DELETE":
                return httpx.Response(202)
            if request.url.path.endswith("/tags/list"):
                return httpx.Response(200, json=tags)
            return httpx.Response(200, headers={"Docker-Distribution-Api-Version": "registry/2.0"})

        out_ok = asyncio.run(
            delete_from_private_registry(
                image_ref="192.168.100.1:5000/h3-diffsynth:2026.12.1-arm64",
                expected_digest=digest,
                configured_registry_host="192.168.100.1:5000",
                transport=httpx.MockTransport(_handler_ok),
            )
        )
        self.assertTrue(out_ok.deleted)
        self.assertEqual(out_ok.status, "deleted")
        self.assertEqual(out_ok.resolved_digest, digest)
        self.assertEqual(calls[3][0], "DELETE")
        self.assertIn(f"/v2/h3-diffsynth/manifests/{digest}", calls[3][1])

        # 2. Registry v2 405 Method Not Allowed -> delete_disabled
        def _handler_405(request: httpx.Request) -> httpx.Response:
            if request.method == "HEAD":
                return httpx.Response(200, headers={"Docker-Content-Digest": digest})
            if request.url.path.endswith("/tags/list"):
                return httpx.Response(200, json=tags)
            return httpx.Response(405)

        out_405 = asyncio.run(
            delete_from_private_registry(
                image_ref="192.168.100.1:5000/h3-diffsynth:2026.12.1-arm64",
                expected_digest=digest,
                configured_registry_host="192.168.100.1:5000",
                transport=httpx.MockTransport(_handler_405),
            )
        )
        self.assertFalse(out_405.deleted)
        self.assertEqual(out_405.status, "delete_disabled")

        # 3. External registry -> skipped_external without calling remote
        out_ext = asyncio.run(
            delete_from_private_registry(
                image_ref="nvcr.io/nvidia/pytorch:26.07-py3",
                expected_digest="sha256:ext",
                configured_registry_host="192.168.100.1:5000",
            )
        )
        self.assertFalse(out_ext.deleted)
        self.assertEqual(out_ext.status, "skipped_external")

        # 4. Worker + Master HTTP image deletion endpoints
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            master_cfg = _make_config(tmp / "m", "master")
            worker_cfg = _make_config(tmp / "w", "worker")

            mock_docker_m = MagicMock()
            mock_docker_m.cleanup_zombies.return_value = []
            mock_docker_m.remove_image.return_value = (True, True, "Untagged")
            mock_docker_m.run_registry_gc.return_value = (True, "0 blobs marked")
            master_app = create_master_app(master_cfg, docker=mock_docker_m, enable_watchdog=False)

            mock_docker_w = MagicMock()
            mock_docker_w.remove_image.return_value = (True, True, "Untagged")
            worker_app = create_worker_app(worker_cfg, docker=mock_docker_w, enable_heartbeat_loop=False)

            with TestClient(master_app) as mc, TestClient(worker_app) as wc:
                w_res = wc.post(
                    "/worker/v1/images/remove",
                    json={"image_ref": "10.0.0.10:5000/h3:v1"},
                    headers={"X-Cluster-Secret": "cls-sec"},
                )
                self.assertEqual(w_res.status_code, 200)
                self.assertTrue(w_res.json()["ok"])
                self.assertTrue(w_res.json()["existed"])

                with patch(
                    "train_agent.master.orchestrator.delete_from_private_registry",
                    new=AsyncMock(return_value=RegistryDeleteOutcome(True, "deleted", "sha256:v1")),
                ):
                    m_res = mc.post(
                        "/api/v1/images/delete",
                        json={
                            "image_ref": "10.0.0.10:5000/h3:v1",
                            "image_digest": "sha256:v1",
                            "delete_from_registry": True,
                            "run_gc": True,
                            "target_nodes": ["spark-0", "spark-2-offline"],
                        },
                        headers={"Authorization": "Bearer srv-tok"},
                    )
                self.assertEqual(m_res.status_code, 200)
                body = m_res.json()
                self.assertTrue(body["registry_deleted"])
                self.assertEqual(body["registry_status"], "deleted")
                self.assertTrue(body["gc_ran"])
                self.assertIn("spark-0", body["deleted_nodes"])
                self.assertIn("spark-2-offline", body["failed_nodes"])
                mock_docker_m.run_registry_gc.assert_called_once()


if __name__ == "__main__":
    unittest.main()
