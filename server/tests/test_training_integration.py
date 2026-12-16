from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import struct
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.app.config import Settings  # noqa: E402
from server.app.controllers.training import CreateTrainJobRequest  # noqa: E402
from server.app.main import create_app  # noqa: E402
from server.app.models.captions import CaptionRepository  # noqa: E402
from server.app.models.tasks import TaskRepository  # noqa: E402
from server.app.models.training import TrainingRepository  # noqa: E402
from server.app.services.dataset_export import DatasetExportService, ExportFilterRules  # noqa: E402
from server.app.services.local_models import LocalModelService  # noqa: E402
from server.app.services.lora_assets import (  # noqa: E402
    LoraAssetService,
    convert_lora_safetensors_for_comfyui,
    verify_comfyui_lora_safetensors,
)
from server.tests.test_caption_soft_delete import _seed_caption_task  # noqa: E402


def _write_synthetic_peft_safetensors(path: Path) -> None:
    """Create a valid safetensors file with PEFT/DiffSynth keys and intentionally NO .alpha tensors."""
    down_bytes = struct.pack("<8f", *[0.1] * 8)
    up_bytes = struct.pack("<8f", *[0.2] * 8)
    header = {
        "__metadata__": {"lora_rank": "64", "lora_alpha": "32"},
        "pipe.dit.blocks.0.attn.qkv_proj.lora_A.default.weight": {
            "dtype": "F32",
            "shape": [2, 4],
            "data_offsets": [0, len(down_bytes)],
        },
        "pipe.dit.blocks.0.attn.qkv_proj.lora_B.default.weight": {
            "dtype": "F32",
            "shape": [4, 2],
            "data_offsets": [len(down_bytes), len(down_bytes) + len(up_bytes)],
        },
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(down_bytes)
        f.write(up_bytes)


def _make_settings(tmp: Path) -> Settings:
    return Settings(
        password="pw",
        token="test-token-123",
        input_roots=(tmp / "input",),
        output_roots=(tmp / "output",),
        db_path=tmp / "tasks.sqlite3",
        scan_interval_seconds=60.0,
        train_agent_url="http://127.0.0.1:19999",
        train_agent_token="agent-tok-123",
        train_callback_base_url="http://127.0.0.1:8000",
        train_model_root=tmp / "srv" / "model",
        train_data_root=tmp / "srv" / "train-data",
        train_work_root=tmp / "srv" / "train-work",
        lora_assets_root=tmp / "srv" / "lora-assets",
        comfyui_loras_dir=tmp / "comfyui_loras",
    )


class TestServerTrainingIntegration(unittest.TestCase):
    def test_training_timeout_defaults_and_explicit_overrides(self) -> None:
        for nodes, expected in [(["spark-0"], (600, 1200)), (["spark-0", "spark-1"], (1800, 2400))]:
            with self.subTest(nodes=nodes):
                fields = {"display_name": "timeout-test", "train_cache_id": "fc_test", "target_nodes": nodes}
                defaults = CreateTrainJobRequest.model_validate(fields)
                self.assertEqual((defaults.pg_timeout_seconds, defaults.progress_stall_timeout_seconds), expected)
                custom = CreateTrainJobRequest.model_validate(
                    {**fields, "pg_timeout_seconds": 900, "progress_stall_timeout_seconds": 1500}
                )
                self.assertEqual((custom.pg_timeout_seconds, custom.progress_stall_timeout_seconds), (900, 1500))

    def test_db_constraints_check_and_partial_unique_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = TrainingRepository(tmp / "test.sqlite3")
            repo.initialize()

            model = repo.create_local_model(
                {
                    "id": "mdl_1",
                    "display_name": "H3",
                    "model_profile_id": "minimax_h3_image",
                    "bind_mode": "bundle_dir",
                    "source_paths": {"root": "/src"},
                    "mount_dir": str(tmp / "m1"),
                    "revision_sha256": "rev1",
                    "total_bytes": 100,
                }
            )
            img = repo.create_trainer_image(
                {
                    "backend_id": "diffsynth_studio",
                    "image_ref": "10.0.0.10:5000/h3:v1",
                    "image_digest": "sha256:aaa",
                    "is_default": True,
                }
            )
            ds = repo.create_exported_dataset(
                {
                    "id": "ds_1",
                    "display_name": "ds",
                    "sample_count": 10,
                    "shard_count": 1,
                    "total_bytes": 1000,
                    "mount_dir": str(tmp / "d1"),
                    "manifest_sha256": "drev",
                }
            )

            # feature_caches CHECK constraint rejects train_feature without resolution_profile
            with self.assertRaises(sqlite3.IntegrityError):
                repo.create_feature_cache(
                    {
                        "id": "fc_bad",
                        "cache_type": "train_feature",
                        "cache_key": "k_bad",
                        "dataset_id": ds["id"],
                        "model_id": model["id"],
                        "backend_id": "diffsynth_studio",
                        "resolution_profile": None,
                        "mount_dir": str(tmp / "c_bad"),
                    }
                )

            fc = repo.create_feature_cache(
                {
                    "id": "fc_ok",
                    "cache_type": "train_feature",
                    "cache_key": "k_ok",
                    "dataset_id": ds["id"],
                    "model_id": model["id"],
                    "backend_id": "diffsynth_studio",
                    "resolution_profile": "720p_ar",
                    "mount_dir": str(tmp / "c_ok"),
                }
            )

            # precache_jobs partial unique index blocks concurrent active builds, allows N:1 retries after failure
            repo.create_precache_job(
                {
                    "id": "pj_1",
                    "feature_cache_id": fc["id"],
                    "trainer_image_id": img["id"],
                    "image_digest": img["image_digest"],
                    "target_nodes": ["spark-0"],
                    "status": "running",
                }
            )
            with self.assertRaises(sqlite3.IntegrityError):
                repo.create_precache_job(
                    {
                        "id": "pj_dup",
                        "feature_cache_id": fc["id"],
                        "trainer_image_id": img["id"],
                        "image_digest": img["image_digest"],
                        "target_nodes": ["spark-0"],
                        "status": "queued",
                    }
                )
            repo.update_precache_job("pj_1", status="failed", error_code="OOM_KILLED")
            # Retry now succeeds (N:1 history preserved!)
            pj2 = repo.create_precache_job(
                {
                    "id": "pj_2",
                    "feature_cache_id": fc["id"],
                    "trainer_image_id": img["id"],
                    "image_digest": img["image_digest"],
                    "target_nodes": ["spark-0"],
                    "status": "queued",
                }
            )
            self.assertEqual(pj2["id"], "pj_2")

    def test_local_model_hardlink_and_dataset_export_and_lora_alpha_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = _make_settings(tmp)
            repo = TrainingRepository(settings.db_path)
            repo.initialize()

            # 1. LocalModelService Scheme 1B hard links (ignores .cache)
            src_model = tmp / "raw_h3"
            (src_model / "transformer").mkdir(parents=True)
            (src_model / ".cache").mkdir(parents=True)
            w_file = src_model / "transformer" / "model.safetensors"
            w_file.write_bytes(b"weights-data-12345")
            (src_model / ".cache" / "ignored.tmp").write_bytes(b"skip")

            model_svc = LocalModelService(settings, repo)
            mdl = model_svc.register_model(
                display_name="H3 Test",
                model_profile_id="minimax_h3_image",
                bind_mode="bundle_dir",
                source_paths={"root": str(src_model)},
            )
            mount_dir = Path(mdl["mount_dir"])
            linked = mount_dir / "files" / "transformer" / "model.safetensors"
            self.assertTrue(linked.is_file())
            self.assertFalse((mount_dir / "files" / ".cache").exists())
            self.assertEqual(linked.stat().st_ino, w_file.stat().st_ino)
            self.assertTrue((mount_dir / "id.txt").is_file())
            self.assertTrue((mount_dir / ".verified").is_file())

            # 2. DB caption preview -> WebDataset .tar preserving original formats
            raw_ds = tmp / "captions_dir"
            raw_ds.mkdir()
            img_png = raw_ds / "01.png"
            img_jpg = raw_ds / "02.jpg"
            img_bad = raw_ds / "03.jpg"
            Image.new("RGB", (512, 320), (120, 80, 200)).save(img_png)
            Image.new("RGB", (512, 320), (40, 180, 90)).save(img_jpg)
            Image.new("RGB", (512, 320), (10, 10, 10)).save(img_bad)

            tasks = TaskRepository(settings.db_path)
            captions = CaptionRepository(settings.db_path)
            tasks.initialize()
            captions.initialize()
            task_id = _seed_caption_task(tasks, captions, raw_ds, [
                (img_png.name, img_png, img_png.with_suffix(".json"), "柔光日系动漫少女站在铁道旁"),
                (img_jpg.name, img_jpg, img_jpg.with_suffix(".json"), "温暖夕阳下的教室窗边空镜"),
                (img_bad.name, img_bad, img_bad.with_suffix(".json"), "抱歉，我无法描述这张图片"),
            ])
            collection_id = tasks.get(task_id).collection_id

            exporter = DatasetExportService(settings, repo)
            rules = ExportFilterRules(trigger_word="xyz_style，")
            prev = exporter.preview_export(collection_ids=[collection_id], rules=rules)
            self.assertEqual(prev["valid_count"], 2)
            self.assertEqual(prev["rejected_counts"]["refusal_or_blacklist"], 1)

            exported = exporter.execute_export(
                display_name="anime_test_ds",
                preview_snapshot_id=prev["preview_snapshot_id"],
            )
            self.assertEqual(exported["sample_count"], 2)
            self.assertEqual(exported["collection_ids"], [collection_id])
            tar_path = Path(exported["mount_dir"]) / "shards" / "shard_000.tar"
            with tarfile.open(tar_path, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("000001.png", names)
            self.assertIn("000002.jpg", names)
            self.assertIn("000001.txt", names)

            # 3. P0-4: Pure-Python safetensors ComfyUI key mapping & explicit .alpha=32.0 injection
            raw_ckpt = tmp / "step_000500.safetensors"
            out_lora = tmp / "converted.safetensors"
            _write_synthetic_peft_safetensors(raw_ckpt)
            meta = convert_lora_safetensors_for_comfyui(
                raw_ckpt, out_lora, rank=64, alpha=32.0, model_profile_id="minimax_h3_image"
            )
            self.assertEqual(meta["layer_pairs"], 1)
            self.assertTrue(meta["alpha_verified"])
            verify_comfyui_lora_safetensors(out_lora, expected_alpha=32.0)

            # Read back raw header to confirm exact ComfyUI key naming & scalar alpha=32.0
            with out_lora.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                self.assertIn("diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight", hdr)
                self.assertIn("diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight", hdr)
                self.assertIn("diffusion_model.blocks.0.attn.qkv_proj.alpha", hdr)
                alpha_info = hdr["diffusion_model.blocks.0.attn.qkv_proj.alpha"]
                self.assertEqual(alpha_info["dtype"], "F32")
                self.assertEqual(alpha_info["shape"], [])
                f.seek(8 + hlen + alpha_info["data_offsets"][0])
                alpha_val = struct.unpack("<f", f.read(4))[0]
                self.assertAlmostEqual(alpha_val, 32.0, places=5)

    def test_fastapi_endpoints_callbacks_and_publish_flow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = _make_settings(tmp)
            app = create_app(settings)
            auth_h = {"Authorization": f"Bearer {settings.token}"}
            cb_h = {"Authorization": f"Bearer {settings.effective_train_agent_token}"}

            with TestClient(app) as client:
                # 1. Plugins discovery falls back cleanly when train-agent is offline
                p_res = client.get("/api/training/plugins", headers=auth_h)
                self.assertEqual(p_res.status_code, 200)
                self.assertEqual(p_res.json()["models"][0]["id"], "minimax_h3_image")

                # 2. Reject :latest trainer image
                bad_img = client.post(
                    "/api/training/images",
                    json={
                        "backend_id": "diffsynth_studio",
                        "image_ref": "10.0.0.10:5000/h3:latest",
                        "image_digest": "sha256:bad",
                    },
                    headers=auth_h,
                )
                self.assertEqual(bad_img.status_code, 400)

                ok_img = client.post(
                    "/api/training/images",
                    json={
                        "backend_id": "diffsynth_studio",
                        "image_ref": "10.0.0.10:5000/h3:2026.12.1-arm64",
                        "image_digest": "sha256:good123",
                        "is_default": True,
                    },
                    headers=auth_h,
                )
                self.assertEqual(ok_img.status_code, 201)
                image_id = ok_img.json()["id"]

                # 3. Create and edit validation prompt set
                vps_res = client.post(
                    "/api/training/val-prompt-sets",
                    json={
                        "name": "anime_eval_3",
                        "description": "3 cross-domain prompts",
                        "items": [{"label": "street", "prompt_text": "rainy neon anime street", "seed": 42}],
                    },
                    headers=auth_h,
                )
                self.assertEqual(vps_res.status_code, 201)
                vps_id = vps_res.json()["id"]

                vps_edit = client.put(
                    f"/api/training/val-prompt-sets/{vps_id}",
                    json={
                        "name": "anime_eval_3_edited",
                        "description": "updated description",
                        "items": [
                            {"label": "street", "prompt_text": "updated anime street", "seed": 42},
                            {"label": "room", "prompt_text": "cozy sunlit anime classroom", "seed": 99},
                        ],
                    },
                    headers=auth_h,
                )
                self.assertEqual(vps_edit.status_code, 200)
                self.assertEqual(vps_edit.json()["name"], "anime_eval_3_edited")
                self.assertEqual(len(vps_edit.json()["items"]), 2)

                # 4. Seed model, dataset, cache, train_job directly via app.state.training to test callbacks & LoRA publish
                repo: TrainingRepository = app.state.training
                mdl = repo.create_local_model(
                    {
                        "id": "mdl_e2e",
                        "display_name": "H3",
                        "model_profile_id": "minimax_h3_image",
                        "bind_mode": "bundle_dir",
                        "source_paths": {"root": "/src"},
                        "mount_dir": str(tmp / "srv" / "model" / "mdl_e2e"),
                        "revision_sha256": "rev",
                        "total_bytes": 100,
                    }
                )
                ds = repo.create_exported_dataset(
                    {
                        "id": "ds_e2e",
                        "display_name": "ds",
                        "trigger_word": "xyz_style，",
                        "sample_count": 100,
                        "shard_count": 1,
                        "total_bytes": 1000,
                        "mount_dir": str(tmp / "srv" / "train-data" / "ds_e2e"),
                        "manifest_sha256": "drev",
                    }
                )
                fc = repo.create_feature_cache(
                    {
                        "id": "fc_e2e",
                        "cache_type": "train_feature",
                        "cache_key": "ck_e2e",
                        "dataset_id": ds["id"],
                        "model_id": mdl["id"],
                        "backend_id": "diffsynth_studio",
                        "resolution_profile": "720p_ar",
                        "mount_dir": str(tmp / "srv" / "train-work" / "cache" / "fc_e2e"),
                        "status": "ready",
                    }
                )
                job = repo.create_train_job(
                    {
                        "id": "train_e2e",
                        "display_name": "H3 Run 1",
                        "model_id": mdl["id"],
                        "model_profile_id": "minimax_h3_image",
                        "backend_id": "diffsynth_studio",
                        "trainer_image_id": image_id,
                        "image_digest": "sha256:good123",
                        "dataset_id": ds["id"],
                        "train_cache_id": fc["id"],
                        "target_nodes": ["spark-0", "spark-1"],
                        "spec": {
                            "lora": {"rank": 64, "alpha": 32},
                            "training": {"epochs": 3, "learning_rate": 1e-4, "gradient_accumulation_steps": 8},
                            "runtime": {"callback_token": "super-secret-token", "pg_timeout_seconds": 1800},
                        },
                        "output_dir": str(tmp / "srv" / "train-work" / "jobs" / "train_e2e"),
                    }
                )

                # Send batched metric_batch callback + duplicate seq check
                metric_evt = {
                    "event_id": "evt_1",
                    "seq": 1,
                    "job_id": job["id"],
                    "run_token": "train_e2e:r0",
                    "timestamp": "2026-12-13T18:00:00Z",
                    "type": "metric_batch",
                    "payload": {
                        "total_steps": 500,
                        "points": [
                            {"ts": "2026-12-13T18:00:00Z", "step": 249, "epoch": 1.0, "loss": 0.12, "lr": 4e-5},
                            {"ts": "2026-12-13T18:00:10Z", "step": 250, "epoch": 1.01, "loss": 0.11, "lr": 4e-5},
                        ],
                    },
                }
                r1 = client.post("/api/internal/training/events", json=metric_evt, headers=cb_h)
                self.assertEqual(r1.status_code, 200)
                self.assertFalse(r1.json()["duplicate"])
                r1_dup = client.post("/api/internal/training/events", json=metric_evt, headers=cb_h)
                self.assertTrue(r1_dup.json()["duplicate"])

                # Send checkpoint_saved + validation_samples callbacks
                ckpt_file = tmp / "srv" / "train-work" / "jobs" / "train_e2e" / "checkpoints" / "step_000250.safetensors"
                _write_synthetic_peft_safetensors(ckpt_file)
                sample_png = tmp / "srv" / "train-work" / "jobs" / "train_e2e" / "samples" / "step_000250" / "prompt_00.png"
                sample_png.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64), (200, 100, 150)).save(sample_png)

                client.post(
                    "/api/internal/training/events",
                    json={
                        "event_id": "evt_2",
                        "seq": 2,
                        "job_id": job["id"],
                        "run_token": "train_e2e:r0",
                        "timestamp": "2026-12-13T18:01:00Z",
                        "type": "checkpoint_saved",
                        "payload": {
                            "step": 250,
                            "epoch": 1.01,
                            "loss": 0.11,
                            "file_path": str(ckpt_file),
                            "file_size_bytes": ckpt_file.stat().st_size,
                            "sha256": "abc",
                            "is_final": False,
                        },
                    },
                    headers=cb_h,
                )
                client.post(
                    "/api/internal/training/events",
                    json={
                        "event_id": "evt_3",
                        "seq": 3,
                        "job_id": job["id"],
                        "run_token": "train_e2e:r0",
                        "timestamp": "2026-12-13T18:01:10Z",
                        "type": "validation_samples",
                        "payload": {
                            "step": 250,
                            "images": [
                                {
                                    "prompt_index": 0,
                                    "prompt_text": "rainy neon anime street",
                                    "seed": 42,
                                    "steps": 6,
                                    "cfg_scale": 1.0,
                                    "width": 64,
                                    "height": 64,
                                    "image_path": str(sample_png),
                                }
                            ],
                        },
                    },
                    headers=cb_h,
                )

                detail = client.get(f"/api/training/jobs/{job['id']}", headers=auth_h).json()
                self.assertEqual(len(detail["metrics"]), 2)
                self.assertEqual(len(detail["checkpoints"]), 1)
                self.assertEqual(len(detail["samples"]), 1)
                # Ensure callback_token is sanitized out of historical job spec responses
                self.assertNotIn("callback_token", detail["job"]["spec"].get("runtime", {}))
                self.assertEqual(detail["job"]["spec"]["lora"]["rank"], 64)

                # Serve sample image
                sample_id = detail["samples"][0]["id"]
                img_resp = client.get(f"/api/loras/samples/{sample_id}/image", headers=auth_h)
                self.assertEqual(img_resp.status_code, 200)

                # Publish formal LoRA with ComfyUI .alpha conversion & hard-link
                ckpt_id = detail["checkpoints"][0]["id"]
                pub_resp = client.post(
                    "/api/loras/assets/publish",
                    json={
                        "checkpoint_id": ckpt_id,
                        "name": "Anime Soft Glow",
                        "version": "v1",
                        "recommended_weight": 0.85,
                        "link_to_comfyui": True,
                    },
                    headers=auth_h,
                )
                self.assertEqual(pub_resp.status_code, 201, pub_resp.text)
                asset = pub_resp.json()
                self.assertEqual(asset["trigger_word"], "xyz_style，")
                self.assertTrue(asset["verification"]["alpha_verified"])
                self.assertTrue(Path(asset["comfyui_link_path"]).is_file())

                # Download published safetensors
                dl = client.get(f"/api/loras/assets/{asset['id']}/download", headers=auth_h)
                self.assertEqual(dl.status_code, 200)
                self.assertGreater(len(dl.content), 64)

                # Delete feature cache: 409 when active job uses it, evicted (preserving historical job) once finished
                del_busy = client.delete(f"/api/training/caches/{fc['id']}", headers=auth_h)
                self.assertEqual(del_busy.status_code, 409)

                # Delete running train job must be rejected with 409
                del_job_busy = client.delete(f"/api/training/jobs/{job['id']}", headers=auth_h)
                self.assertEqual(del_job_busy.status_code, 409)

                repo.update_train_job(job["id"], status="succeeded", current_stage="T_SUCCEEDED")
                # Job detail now reports the published linked LoRA asset
                detail_after_pub = client.get(f"/api/training/jobs/{job['id']}", headers=auth_h).json()
                self.assertEqual([a["id"] for a in detail_after_pub["lora_assets"]], [asset["id"]])

                orig_delete = app.state.train_agent.delete_cache
                orig_delete_job = app.state.train_agent.delete_job
                try:
                    app.state.train_agent.delete_cache = lambda cid, cache_type="train_feature", target_nodes=None: {
                        "cache_id": cid,
                        "cache_type": cache_type,
                        "deleted_nodes": ["spark-0", "spark-1"],
                        "failed_nodes": {},
                        "total_freed_bytes": 123456,
                        "results": [],
                    }
                    del_ref = client.delete(f"/api/training/caches/{fc['id']}", headers=auth_h)
                    self.assertEqual(del_ref.status_code, 200)
                    self.assertTrue(del_ref.json()["deleted"])
                    self.assertEqual(del_ref.json()["mode"], "evicted")
                    # Hidden from default active list, historical train job still accessible
                    listed = client.get("/api/training/caches", headers=auth_h).json()["items"]
                    self.assertFalse(any(item["id"] == fc["id"] for item in listed))
                    self.assertEqual(client.get(f"/api/training/jobs/{job['id']}", headers=auth_h).status_code, 200)

                    # Unreferenced cache is hard-deleted
                    fc_unused = repo.create_feature_cache(
                        {
                            "id": "fc_unused",
                            "cache_type": "train_feature",
                            "cache_key": "ck_unused",
                            "dataset_id": ds["id"],
                            "model_id": mdl["id"],
                            "backend_id": "diffsynth_studio",
                            "resolution_profile": "1080p_ar",
                            "mount_dir": str(tmp / "srv" / "train-work" / "cache" / "fc_unused"),
                            "synced_nodes": ["spark-0", "spark-1"],
                            "status": "ready",
                        }
                    )
                    del_unused = client.delete(f"/api/training/caches/{fc_unused['id']}", headers=auth_h)
                    self.assertEqual(del_unused.status_code, 200)
                    self.assertEqual(del_unused.json()["mode"], "deleted")
                    self.assertIsNone(repo.get_feature_cache(fc_unused["id"]))

                    # Cascade delete finished train job -> deletes formal LoRA asset (archive + ComfyUI link + DB) & job rows
                    archived_asset_path = Path(asset["file_path"])
                    comfy_link_path = Path(asset["comfyui_link_path"])
                    self.assertTrue(archived_asset_path.is_file())
                    self.assertTrue(comfy_link_path.is_file())

                    app.state.train_agent.delete_job = lambda jid, target_nodes=None: {
                        "job_id": jid,
                        "deleted_nodes": ["spark-0", "spark-1"],
                        "failed_nodes": {},
                        "total_freed_bytes": 987654,
                        "results": [],
                    }
                    del_job_res = client.delete(f"/api/training/jobs/{job['id']}", headers=auth_h)
                    self.assertEqual(del_job_res.status_code, 200, del_job_res.text)
                    del_payload = del_job_res.json()
                    self.assertTrue(del_payload["deleted"])
                    self.assertEqual(del_payload["deleted_lora_assets"], [asset["id"]])
                    self.assertEqual(del_payload["deleted_checkpoints_count"], 1)
                    self.assertEqual(del_payload["deleted_samples_count"], 1)
                    self.assertEqual(del_payload["deleted_nodes"], ["spark-0", "spark-1"])
                    self.assertGreater(del_payload["total_freed_bytes"], 987654)

                    # Confirm files, ComfyUI link, LoRA asset DB row, and train job are all gone
                    self.assertFalse(archived_asset_path.exists())
                    self.assertFalse(archived_asset_path.parent.exists())
                    self.assertFalse(comfy_link_path.exists())
                    self.assertEqual(client.get(f"/api/training/jobs/{job['id']}", headers=auth_h).status_code, 404)
                    remaining_loras = client.get("/api/loras/assets", headers=auth_h).json()["items"]
                    self.assertFalse(any(a["id"] == asset["id"] for a in remaining_loras))
                finally:
                    app.state.train_agent.delete_cache = orig_delete
                    app.state.train_agent.delete_job = orig_delete_job

    def test_ema_loss_migration_and_step0_baseline_samples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "legacy.sqlite3"
            # Simulate a pre-existing DB whose train_metrics table lacked the ema_loss column
            repo = TrainingRepository(db_path)
            repo.initialize()
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("DROP TABLE train_metrics")
                conn.execute(
                    """
                    CREATE TABLE train_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
                        step INTEGER NOT NULL,
                        epoch REAL NOT NULL,
                        loss REAL NOT NULL,
                        lr REAL NOT NULL,
                        step_time_sec REAL,
                        samples_per_sec REAL,
                        recorded_at TEXT NOT NULL,
                        UNIQUE (job_id, step)
                    )
                    """
                )
                conn.commit()

            # Re-initializing migrates ema_loss cleanly
            repo.initialize()
            with closing(sqlite3.connect(db_path)) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(train_metrics)").fetchall()}
                self.assertIn("ema_loss", cols)

            mdl = repo.create_local_model(
                {
                    "id": "mdl_s0",
                    "display_name": "H3",
                    "model_profile_id": "minimax_h3_image",
                    "bind_mode": "bundle_dir",
                    "source_paths": {"root": "/src"},
                    "mount_dir": str(tmp / "m_s0"),
                    "revision_sha256": "rev_s0",
                    "total_bytes": 100,
                }
            )
            img = repo.create_trainer_image(
                {
                    "backend_id": "diffsynth_studio",
                    "image_ref": "10.0.0.10:5000/h3:v7",
                    "image_digest": "sha256:bbb",
                    "is_default": True,
                }
            )
            ds = repo.create_exported_dataset(
                {
                    "id": "ds_s0",
                    "display_name": "ds",
                    "sample_count": 593,
                    "shard_count": 2,
                    "total_bytes": 1000,
                    "mount_dir": str(tmp / "d_s0"),
                    "manifest_sha256": "drev_s0",
                }
            )
            fc = repo.create_feature_cache(
                {
                    "id": "fc_s0",
                    "cache_type": "train_feature",
                    "cache_key": "k_s0",
                    "dataset_id": ds["id"],
                    "model_id": mdl["id"],
                    "backend_id": "diffsynth_studio",
                    "resolution_profile": "720p_ar",
                    "mount_dir": str(tmp / "c_s0"),
                    "status": "ready",
                }
            )
            job = repo.create_train_job(
                {
                    "id": "train_s0",
                    "display_name": "step0_test",
                    "model_id": mdl["id"],
                    "model_profile_id": "minimax_h3_image",
                    "backend_id": "diffsynth_studio",
                    "trainer_image_id": img["id"],
                    "image_digest": img["image_digest"],
                    "dataset_id": ds["id"],
                    "train_cache_id": fc["id"],
                    "target_nodes": ["spark-0", "spark-1"],
                    "spec": {},
                    "output_dir": str(tmp / "job_s0"),
                }
            )

            repo.upsert_train_metrics(
                job["id"],
                [
                    {"step": 1, "epoch": 0.03, "loss": 0.62, "ema_loss": 0.62, "lr": 2e-5},
                    {"step": 2, "epoch": 0.06, "loss": 0.42, "ema_loss": 0.60, "lr": 3e-5},
                ],
                total_steps=111,
            )
            metrics = repo.list_train_metrics(job["id"])
            self.assertEqual(len(metrics), 2)
            self.assertAlmostEqual(metrics[1]["loss"], 0.42, places=5)
            self.assertAlmostEqual(metrics[1]["ema_loss"], 0.60, places=5)
            updated_job = repo.get_train_job(job["id"])
            assert updated_job is not None
            self.assertAlmostEqual(updated_job["latest_loss"], 0.60, places=5)

            # Step 0 baseline samples coexist with later steps and survive resume tail pruning
            repo.upsert_samples(
                job["id"],
                0,
                [{"prompt_index": 0, "prompt_text": "baseline", "image_path": str(tmp / "s0.png")}],
            )
            repo.upsert_samples(
                job["id"],
                50,
                [{"prompt_index": 0, "prompt_text": "baseline", "image_path": str(tmp / "s50.png")}],
            )
            repo.prune_job_tail_after_step(job["id"], 25)
            remaining = repo.list_samples(job["id"])
            self.assertEqual([s["step"] for s in remaining], [0])
            self.assertIsNone(remaining[0]["checkpoint_id"])

    def test_training_adapters_discovery_and_job_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = _make_settings(tmp)
            app = create_app(settings)
            auth_h = {"Authorization": f"Bearer {settings.token}"}

            with TestClient(app) as client:
                repo: TrainingRepository = app.state.training
                ta_dir = settings.train_model_root / "training_adapters"
                ta_dir.mkdir(parents=True, exist_ok=True)
                ta_file = ta_dir / "fizgig_minimax_h3_image_training_adapter.safetensors"
                ta_file.write_bytes(b"synthetic-adapter-bytes")

                # Discover available adapters
                res = client.get("/api/training/training-adapters", headers=auth_h)
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertEqual(data["recommended_dir"], str(ta_dir))
                self.assertEqual(len(data["items"]), 1)
                self.assertEqual(data["items"][0]["name"], ta_file.name)
                self.assertEqual(data["items"][0]["path"], str(ta_file.resolve()))

                # Browse safetensors files via /api/directories?kind=input&files=safetensors
                (ta_dir / "ignore.txt").write_text("skip", encoding="utf-8")
                root_browse = client.get("/api/directories", params={"kind": "input", "files": "safetensors"}, headers=auth_h)
                self.assertEqual(root_browse.status_code, 200)
                root_paths = [d["path"] for d in root_browse.json()["directories"]]
                self.assertIn(str(ta_dir), root_paths)

                dir_browse = client.get(
                    "/api/directories",
                    params={"kind": "input", "path": str(ta_dir), "files": "safetensors"},
                    headers=auth_h,
                )
                self.assertEqual(dir_browse.status_code, 200)
                listed_files = dir_browse.json()["files"]
                self.assertEqual(len(listed_files), 1)
                self.assertEqual(listed_files[0]["name"], ta_file.name)
                self.assertEqual(listed_files[0]["size"], len(b"synthetic-adapter-bytes"))

                # Setup minimal ready cache + model + image to test POST /api/training/jobs validation
                mdl = repo.create_local_model(
                    {
                        "id": "mdl_ta",
                        "display_name": "H3",
                        "model_profile_id": "minimax_h3_image",
                        "bind_mode": "bundle_dir",
                        "source_paths": {"root": str(tmp / "raw_m")},
                        "mount_dir": str(settings.train_model_root / "mdl_ta"),
                        "revision_sha256": "rev_ta",
                        "total_bytes": 100,
                    }
                )
                repo.create_trainer_image(
                    {
                        "backend_id": "diffsynth_studio",
                        "image_ref": "10.0.0.10:5000/h3:v8",
                        "image_digest": "sha256:ccc",
                        "is_default": True,
                    }
                )
                ds = repo.create_exported_dataset(
                    {
                        "id": "ds_ta",
                        "display_name": "ds",
                        "sample_count": 400,
                        "shard_count": 2,
                        "total_bytes": 1000,
                        "mount_dir": str(tmp / "d_ta"),
                        "manifest_sha256": "drev_ta",
                    }
                )
                fc = repo.create_feature_cache(
                    {
                        "id": "fc_ta",
                        "cache_type": "train_feature",
                        "cache_key": "k_ta",
                        "dataset_id": ds["id"],
                        "model_id": mdl["id"],
                        "backend_id": "diffsynth_studio",
                        "resolution_profile": "720p_ar",
                        "mount_dir": str(tmp / "c_ta"),
                        "status": "ready",
                    }
                )

                # Reject missing training adapter file
                bad_resp = client.post(
                    "/api/training/jobs",
                    json={
                        "display_name": "ta_missing",
                        "train_cache_id": fc["id"],
                        "training_adapter": str(ta_dir / "does_not_exist.safetensors"),
                        "validation": {"enabled": False},
                    },
                    headers=auth_h,
                )
                self.assertEqual(bad_resp.status_code, 404)

                # Accept valid adapter & forward into agent_spec
                captured_specs: list[dict] = []
                orig_submit = app.state.train_agent.submit_train_job
                app.state.train_agent.submit_train_job = lambda spec: captured_specs.append(spec) or {"accepted": True}
                try:
                    ok_resp = client.post(
                        "/api/training/jobs",
                        json={
                            "display_name": "ta_ok",
                            "train_cache_id": fc["id"],
                            "training_adapter": str(ta_file),
                            "training": {
                                "epochs": 4,
                                "micro_batch_size": 1,
                                "gradient_accumulation_steps": 4,
                                "learning_rate": 3e-5,
                                "lr_scheduler": "cosine",
                                "timestep_weighting": "pdd_balanced",
                                "training_adapter_strength": 1.0,
                                "warmup_ratio": 0.05,
                                "optimizer": "adamw8bit",
                                "weight_decay": 0.01,
                                "caption_dropout": 0.08,
                                "save_every_steps": 25,
                                "eval_every_steps": 25,
                                "keep_last_snapshots": 2,
                            },
                            "validation": {"enabled": False},
                        },
                        headers=auth_h,
                    )
                    self.assertEqual(ok_resp.status_code, 202, ok_resp.text)
                    self.assertEqual(len(captured_specs), 1)
                    self.assertEqual(captured_specs[0]["runtime"]["pg_timeout_seconds"], 1800)
                    self.assertEqual(captured_specs[0]["runtime"]["progress_stall_timeout_seconds"], 2400)
                    self.assertEqual(captured_specs[0]["model_weights"]["training_adapter"], str(ta_file.resolve()))
                    self.assertEqual(captured_specs[0]["training"]["timestep_weighting"], "pdd_balanced")
                finally:
                    app.state.train_agent.submit_train_job = orig_submit

    def test_delete_trainer_image_guards_registry_and_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = _make_settings(tmp)
            app = create_app(settings)
            auth_h = {"Authorization": f"Bearer {settings.token}"}
            with TestClient(app) as client:
                repo: TrainingRepository = app.state.training
                img_old = client.post(
                    "/api/training/images",
                    json={
                        "backend_id": "diffsynth_studio",
                        "image_ref": "10.0.0.10:5000/h3:v1",
                        "image_digest": "sha256:digest_v1",
                        "is_default": True,
                    },
                    headers=auth_h,
                ).json()

                # 1. Default image cannot be deleted (409)
                self.assertEqual(client.delete(f"/api/training/images/{img_old['id']}", headers=auth_h).status_code, 409)

                # Promote v2 as default so v1 becomes historical
                img_new = client.post(
                    "/api/training/images",
                    json={
                        "backend_id": "diffsynth_studio",
                        "image_ref": "10.0.0.10:5000/h3:v2",
                        "image_digest": "sha256:digest_v2",
                        "is_default": True,
                    },
                    headers=auth_h,
                ).json()
                self.assertEqual(img_new["is_default"], 1)

                # Attach an active job to img_old -> must refuse with 409
                mdl = repo.create_local_model(
                    {
                        "id": "mdl_imgdel",
                        "display_name": "H3",
                        "model_profile_id": "minimax_h3_image",
                        "bind_mode": "bundle_dir",
                        "source_paths": {"root": "/src"},
                        "mount_dir": str(tmp / "m_imgdel"),
                        "revision_sha256": "rev",
                        "total_bytes": 10,
                    }
                )
                ds = repo.create_exported_dataset(
                    {
                        "id": "ds_imgdel",
                        "display_name": "ds",
                        "sample_count": 10,
                        "shard_count": 1,
                        "total_bytes": 100,
                        "mount_dir": str(tmp / "d_imgdel"),
                        "manifest_sha256": "drev",
                    }
                )
                fc = repo.create_feature_cache(
                    {
                        "id": "fc_imgdel",
                        "cache_type": "train_feature",
                        "cache_key": "k_imgdel",
                        "dataset_id": ds["id"],
                        "model_id": mdl["id"],
                        "backend_id": "diffsynth_studio",
                        "resolution_profile": "720p_ar",
                        "mount_dir": str(tmp / "c_imgdel"),
                        "status": "ready",
                    }
                )
                job = repo.create_train_job(
                    {
                        "id": "train_imgdel",
                        "display_name": "run_v1",
                        "model_id": mdl["id"],
                        "model_profile_id": "minimax_h3_image",
                        "backend_id": "diffsynth_studio",
                        "trainer_image_id": img_old["id"],
                        "image_digest": img_old["image_digest"],
                        "dataset_id": ds["id"],
                        "train_cache_id": fc["id"],
                        "target_nodes": ["spark-0"],
                        "spec": {"lora": {"rank": 64}},
                        "output_dir": str(tmp / "job_imgdel"),
                    }
                )
                self.assertEqual(client.delete(f"/api/training/images/{img_old['id']}", headers=auth_h).status_code, 409)

                # Finish the job -> img_old can now be deleted
                repo.update_train_job(job["id"], status="succeeded", current_stage="T_SUCCEEDED")

                orig_del_img = app.state.train_agent.delete_image
                try:
                    # 2. If registry reports delete_disabled -> 502 and DB row remains intact
                    app.state.train_agent.delete_image = lambda **kw: {
                        "image_ref": kw["image_ref"],
                        "image_digest": kw["image_digest"],
                        "registry_deleted": False,
                        "registry_status": "delete_disabled",
                        "registry_error": "405 UNSUPPORTED",
                        "gc_ran": False,
                        "deleted_nodes": [],
                        "failed_nodes": {},
                    }
                    r_fail = client.delete(f"/api/training/images/{img_old['id']}", headers=auth_h)
                    self.assertEqual(r_fail.status_code, 502)
                    self.assertIsNotNone(repo.get_trainer_image(img_old["id"]))

                    # 3. Registry delete succeeds -> historical referenced image is archived (FK preserved!)
                    app.state.train_agent.delete_image = lambda **kw: {
                        "image_ref": kw["image_ref"],
                        "image_digest": kw["image_digest"],
                        "registry_deleted": bool(kw["delete_from_registry"]),
                        "registry_status": "deleted" if kw["delete_from_registry"] else "skipped_shared_digest",
                        "registry_error": None,
                        "gc_ran": bool(kw["run_gc"]),
                        "deleted_nodes": ["spark-0", "spark-1"],
                        "failed_nodes": {},
                    }
                    r_arch = client.delete(f"/api/training/images/{img_old['id']}", headers=auth_h)
                    self.assertEqual(r_arch.status_code, 200, r_arch.text)
                    self.assertEqual(r_arch.json()["mode"], "archived")
                    self.assertTrue(r_arch.json()["registry_deleted"])
                    self.assertTrue(r_arch.json()["gc_ran"])
                    # Hidden from image list, but historical job remains readable
                    imgs_left = client.get("/api/training/images", headers=auth_h).json()["items"]
                    self.assertFalse(any(i["id"] == img_old["id"] for i in imgs_left))
                    self.assertEqual(client.get(f"/api/training/jobs/{job['id']}", headers=auth_h).status_code, 200)

                    # 4. Unreferenced image sharing digest with default -> hard-deleted & skips registry manifest delete!
                    img_shared = client.post(
                        "/api/training/images",
                        json={
                            "backend_id": "diffsynth_studio",
                            "image_ref": "10.0.0.10:5000/h3:v2-alias",
                            "image_digest": "sha256:digest_v2",
                            "is_default": False,
                        },
                        headers=auth_h,
                    ).json()
                    r_shared = client.delete(f"/api/training/images/{img_shared['id']}", headers=auth_h)
                    self.assertEqual(r_shared.status_code, 200)
                    self.assertEqual(r_shared.json()["mode"], "deleted")
                    self.assertEqual(r_shared.json()["registry_status"], "skipped_shared_digest")
                    self.assertFalse(r_shared.json()["registry_deleted"])
                    self.assertIsNone(repo.get_trainer_image(img_shared["id"]))
                finally:
                    app.state.train_agent.delete_image = orig_del_img


if __name__ == "__main__":
    unittest.main()
