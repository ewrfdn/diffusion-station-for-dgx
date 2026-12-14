from __future__ import annotations

import json
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.app.config import Settings  # noqa: E402
from server.app.main import create_app  # noqa: E402
from server.app.models.captions import CaptionRepository, SeedCaptionItem  # noqa: E402
from server.app.models.tasks import CaptionParams, CaptionSnapshot, TaskRepository  # noqa: E402


def _make_settings(tmp: Path) -> Settings:
    return Settings(
        password="pw",
        token="test-token-456",
        input_roots=(tmp / "input",),
        output_roots=(tmp / "output",),
        db_path=tmp / "tasks.sqlite3",
        scan_interval_seconds=60.0,
        train_agent_url="http://127.0.0.1:19999",
        train_agent_token="agent-tok-456",
        train_callback_base_url="http://127.0.0.1:8000",
        train_model_root=tmp / "srv" / "model",
        train_data_root=tmp / "srv" / "train-data",
        train_work_root=tmp / "srv" / "train-work",
        lora_assets_root=tmp / "srv" / "lora-assets",
        comfyui_loras_dir=tmp / "comfyui_loras",
    )


def _create_sample_caption_dir(root: Path) -> list[tuple[str, Path, Path, str]]:
    root.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01.png", "柔光日系动漫少女站在铁道旁等待电车", (120, 80, 200)),
        ("02.jpg", "温暖夕阳下的教室窗边空镜与飘动窗帘", (40, 180, 90)),
        ("03.jpg", "雨后霓虹街道反射出温暖灯光与倒影", (200, 120, 60)),
        ("sub/04.png", "清晨樱花树下安静的小路与远山", (220, 160, 180)),
    ]
    created: list[tuple[str, Path, Path, str]] = []
    for rel, caption, color in specs:
        img_path = root / rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 320), color).save(img_path)
        sidecar = img_path.with_suffix(".json")
        sidecar.write_text(
            json.dumps({"caption": caption, "tags": ["anime"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        created.append((rel, img_path.resolve(), sidecar.resolve(), caption))
    return created


def _seed_caption_task(
    task_repo: TaskRepository,
    caption_repo: CaptionRepository,
    input_dir: Path,
    files: list[tuple[str, Path, Path, str]],
    *,
    status: str = "succeeded",
) -> str:
    params = CaptionParams(
        template_id=1,
        model_id=1,
        concurrency=2,
        overwrite=False,
        snapshot=CaptionSnapshot(
            template_name="默认二次元模板",
            prompt_role="system",
            system_prompt="描述图片内容",
            references=[],
        ),
    )
    task_id = str(uuid4())
    from server.app.models.tasks import utc_now

    with closing(sqlite3.connect(task_repo.db_path)) as conn:
        conn.execute(
            """INSERT INTO tasks
               (id, task_type, status, input_dir, output_dir, params_json, created_at, created_by)
               VALUES (?, 'image_caption', ?, ?, ?, ?, ?, 'admin')""",
            (
                task_id,
                status,
                str(input_dir.resolve()),
                str(input_dir.resolve()),
                params.model_dump_json(),
                utc_now(),
            ),
        )
        conn.commit()
    caption_repo.seed_items(
        task_id,
        [
            SeedCaptionItem(
                rel_path=rel,
                path=str(img_path),
                sidecar_path=str(sidecar_path),
                status="succeeded",
                caption=caption,
            )
            for rel, img_path, sidecar_path, caption in files
        ],
    )
    summary = caption_repo.summarize_task(task_id)
    with closing(sqlite3.connect(task_repo.db_path)) as conn:
        conn.execute(
            "UPDATE tasks SET summary_json = ? WHERE id = ?",
            (json.dumps(summary, ensure_ascii=False), task_id),
        )
        conn.commit()
    return task_id


def _read_tar_source_paths(mount_dir: Path) -> list[str]:
    paths: list[str] = []
    for tar_path in sorted((mount_dir / "shards").glob("shard_*.tar")):
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".json"):
                    extracted = tf.extractfile(member)
                    assert extracted is not None
                    meta = json.loads(extracted.read().decode("utf-8"))
                    paths.append(meta["source_path"])
    return paths


class TestCaptionSoftDeleteAndExport(unittest.TestCase):
    def test_legacy_db_migration_adds_deleted_at_column(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "legacy.sqlite3"
            task_repo = TaskRepository(db_path)
            task_repo.initialize()
            # Create legacy caption_items table without deleted_at
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    """CREATE TABLE caption_items (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL,
                        rel_path TEXT NOT NULL,
                        path TEXT NOT NULL,
                        sidecar_path TEXT NOT NULL,
                        image_id INTEGER,
                        status TEXT NOT NULL,
                        caption TEXT,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        last_error TEXT,
                        last_call_id INTEGER,
                        updated_at TEXT NOT NULL,
                        UNIQUE (task_id, rel_path)
                    )"""
                )
                conn.commit()

            caption_repo = CaptionRepository(db_path)
            caption_repo.initialize()

            with closing(sqlite3.connect(db_path)) as conn:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(caption_items)")}
            self.assertIn("deleted_at", cols)

    def test_soft_delete_restore_and_dataset_export_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = _make_settings(tmp)
            images_dir = tmp / "input" / "anime_set"
            files = _create_sample_caption_dir(images_dir)

            app = create_app(settings)
            auth_h = {"Authorization": f"Bearer {settings.token}"}

            with TestClient(app) as client:
                task_repo: TaskRepository = app.state.tasks.repository
                caption_repo: CaptionRepository = app.state.captions

                task_id = _seed_caption_task(task_repo, caption_repo, images_dir, files)

                # 1. List active items & verify counts + search + sidecar detail
                list_res = client.get(f"/api/tasks/{task_id}/caption-items", headers=auth_h)
                self.assertEqual(list_res.status_code, 200)
                payload = list_res.json()
                self.assertEqual(payload["total"], 4)
                self.assertEqual(payload["counts"]["active_total"], 4)
                self.assertEqual(payload["counts"]["deleted_total"], 0)
                items_by_rel = {item["rel_path"]: item for item in payload["items"]}

                search_res = client.get(f"/api/tasks/{task_id}/caption-items?q=夕阳", headers=auth_h)
                self.assertEqual(search_res.status_code, 200)
                self.assertEqual(search_res.json()["total"], 1)
                self.assertEqual(search_res.json()["items"][0]["rel_path"], "02.jpg")

                item_01 = items_by_rel["01.png"]
                detail_res = client.get(f"/api/tasks/{task_id}/caption-items/{item_01['id']}", headers=auth_h)
                self.assertEqual(detail_res.status_code, 200)
                self.assertTrue(detail_res.json()["sidecar_exists"])
                self.assertEqual(detail_res.json()["sidecar_json"]["tags"], ["anime"])

                # 2. Single soft delete (DB-only: disk image and .json MUST remain intact!)
                del_res = client.delete(f"/api/tasks/{task_id}/caption-items/{item_01['id']}", headers=auth_h)
                self.assertEqual(del_res.status_code, 200)
                self.assertIsNotNone(del_res.json()["deleted_at"])
                self.assertTrue(Path(item_01["path"]).is_file())
                self.assertTrue(Path(item_01["sidecar_path"]).is_file())

                active_res = client.get(f"/api/tasks/{task_id}/caption-items?deleted=active", headers=auth_h).json()
                deleted_res = client.get(f"/api/tasks/{task_id}/caption-items?deleted=deleted", headers=auth_h).json()
                all_res = client.get(f"/api/tasks/{task_id}/caption-items?deleted=all", headers=auth_h).json()
                self.assertEqual(active_res["total"], 3)
                self.assertEqual(deleted_res["total"], 1)
                self.assertEqual(all_res["total"], 4)
                self.assertEqual(active_res["counts"]["active_total"], 3)
                self.assertEqual(active_res["counts"]["deleted_total"], 1)

                task_after = client.get(f"/api/tasks/{task_id}", headers=auth_h).json()
                self.assertEqual(task_after["summary"]["deleted"], 1)
                self.assertEqual(task_after["summary"]["succeeded"], 3)

                # 3. Batch soft delete items 02.jpg and 03.jpg, then restore 01.png and 02.jpg
                item_02 = items_by_rel["02.jpg"]
                item_03 = items_by_rel["03.jpg"]
                item_04 = items_by_rel["sub/04.png"]

                batch_del = client.post(
                    f"/api/tasks/{task_id}/caption-items/batch-delete",
                    json={"item_ids": [item_02["id"], item_03["id"]]},
                    headers=auth_h,
                )
                self.assertEqual(batch_del.status_code, 200)
                self.assertEqual(batch_del.json()["affected"], 2)
                self.assertEqual(batch_del.json()["counts"]["deleted_total"], 3)
                self.assertTrue(Path(item_02["path"]).is_file())
                self.assertTrue(Path(item_03["sidecar_path"]).is_file())

                restore_01 = client.post(
                    f"/api/tasks/{task_id}/caption-items/{item_01['id']}/restore",
                    headers=auth_h,
                )
                self.assertEqual(restore_01.status_code, 200)
                self.assertIsNone(restore_01.json()["deleted_at"])

                batch_restore = client.post(
                    f"/api/tasks/{task_id}/caption-items/batch-restore",
                    json={"item_ids": [item_02["id"]]},
                    headers=auth_h,
                )
                self.assertEqual(batch_restore.status_code, 200)
                self.assertEqual(batch_restore.json()["affected"], 1)
                # Now ONLY 03.jpg is soft-deleted!

                # 4. Preview & export by source_task_ids MUST exclude 03.jpg
                prev_res = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [task_id], "source_dirs": []},
                    headers=auth_h,
                )
                self.assertEqual(prev_res.status_code, 200)
                prev_data = prev_res.json()
                self.assertEqual(prev_data["valid_count"], 3)
                self.assertEqual(prev_data["rejected_counts"]["soft_deleted"], 1)
                preview_paths = {item["image_path"] for item in prev_data["sample_preview"]}
                self.assertNotIn(item_03["path"], preview_paths)

                exp_res = client.post(
                    "/api/training/datasets/export",
                    json={
                        "display_name": "filtered_by_task",
                        "preview_snapshot_id": prev_data["preview_snapshot_id"],
                        "source_task_ids": [task_id],
                    },
                    headers=auth_h,
                )
                self.assertEqual(exp_res.status_code, 201, exp_res.text)
                exported = exp_res.json()
                self.assertEqual(exported["sample_count"], 3)
                packed_paths = set(_read_tar_source_paths(Path(exported["mount_dir"])))
                self.assertEqual(packed_paths, {item_01["path"], item_02["path"], item_04["path"]})
                self.assertNotIn(item_03["path"], packed_paths)

                # 5. Late soft-delete AFTER preview is STILL filtered out on execute_export
                prev_res2 = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [task_id], "source_dirs": []},
                    headers=auth_h,
                ).json()
                self.assertEqual(prev_res2["valid_count"], 3)

                client.delete(f"/api/tasks/{task_id}/caption-items/{item_02['id']}", headers=auth_h)

                exp_res2 = client.post(
                    "/api/training/datasets/export",
                    json={
                        "display_name": "filtered_late_delete",
                        "preview_snapshot_id": prev_res2["preview_snapshot_id"],
                        "source_task_ids": [task_id],
                    },
                    headers=auth_h,
                )
                self.assertEqual(exp_res2.status_code, 201, exp_res2.text)
                exported2 = exp_res2.json()
                self.assertEqual(exported2["sample_count"], 2)
                packed_paths2 = set(_read_tar_source_paths(Path(exported2["mount_dir"])))
                self.assertEqual(packed_paths2, {item_01["path"], item_04["path"]})

                # 6. Export by source_dirs (without source_task_ids) also honors DB soft-delete state
                prev_dir = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [], "source_dirs": [str(images_dir)]},
                    headers=auth_h,
                ).json()
                self.assertEqual(prev_dir["valid_count"], 2)
                self.assertEqual(prev_dir["rejected_counts"]["soft_deleted"], 2)

                # 7. Second newer task on the same directory isolates task-specific soft-deletes
                task_id_2 = _seed_caption_task(task_repo, caption_repo, images_dir, files)
                t2_items = {
                    i["rel_path"]: i
                    for i in client.get(f"/api/tasks/{task_id_2}/caption-items", headers=auth_h).json()["items"]
                }
                client.delete(
                    f"/api/tasks/{task_id_2}/caption-items/{t2_items['sub/04.png']['id']}",
                    headers=auth_h,
                )

                # Exporting T1 still excludes 02.jpg & 03.jpg (and includes sub/04.png)
                prev_t1 = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [task_id], "source_dirs": []},
                    headers=auth_h,
                ).json()
                self.assertEqual(prev_t1["valid_count"], 2)
                self.assertEqual(
                    {i["image_path"] for i in prev_t1["sample_preview"]},
                    {item_01["path"], item_04["path"]},
                )

                # Exporting T2 excludes only sub/04.png (and includes 01, 02, 03)
                prev_t2 = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [task_id_2], "source_dirs": []},
                    headers=auth_h,
                ).json()
                self.assertEqual(prev_t2["valid_count"], 3)
                self.assertEqual(
                    {i["image_path"] for i in prev_t2["sample_preview"]},
                    {item_01["path"], item_02["path"], item_03["path"]},
                )

                # Exporting by raw source_dirs uses latest task T2 state -> excludes sub/04.png only
                prev_dir_latest = client.post(
                    "/api/training/datasets/preview",
                    json={"source_task_ids": [], "source_dirs": [str(images_dir)]},
                    headers=auth_h,
                ).json()
                self.assertEqual(prev_dir_latest["valid_count"], 3)
                self.assertEqual(prev_dir_latest["rejected_counts"]["soft_deleted"], 1)
                self.assertNotIn(
                    item_04["path"],
                    {i["image_path"] for i in prev_dir_latest["sample_preview"]},
                )

                # 8. Running task rejects soft-delete / restore with 409
                with closing(sqlite3.connect(settings.db_path)) as conn:
                    conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (task_id_2,))
                    conn.commit()
                conflict_res = client.delete(
                    f"/api/tasks/{task_id_2}/caption-items/{t2_items['01.png']['id']}",
                    headers=auth_h,
                )
                self.assertEqual(conflict_res.status_code, 409)
                with closing(sqlite3.connect(settings.db_path)) as conn:
                    conn.execute("UPDATE tasks SET status = 'succeeded' WHERE id = ?", (task_id_2,))
                    conn.commit()

    def test_export_overlapping_tasks_honors_both_deletions_in_either_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = _make_settings(Path(td))
            parent = settings.input_roots[0] / "collection"
            child = parent / "nested"
            parent_files = _create_sample_caption_dir(parent)
            child_files = _create_sample_caption_dir(child)
            parent_files.extend((f"nested/{rel}", img, meta, text) for rel, img, meta, text in child_files)
            app = create_app(settings)
            with TestClient(app) as client:
                client.headers.update({"Authorization": f"Bearer {settings.token}"})
                tasks = app.state.tasks.repository
                captions = app.state.captions
                parent_id = _seed_caption_task(tasks, captions, parent, parent_files)
                child_id = _seed_caption_task(tasks, captions, child, child_files)

                # Each task hides a different image under the shared subtree.
                for task_id, rel in ((parent_id, "nested/01.png"), (child_id, "02.jpg")):
                    url = f"/api/tasks/{task_id}/caption-items"
                    rows = client.get(url).json()["items"]
                    item_id = next(row["id"] for row in rows if row["rel_path"] == rel)
                    self.assertEqual(client.delete(f"{url}/{item_id}").status_code, 200)

                expected = {str(img) for _, img, _, _ in parent_files} - {
                    str(child / "01.png"),
                    str(child / "02.jpg"),
                }
                for ids in ([parent_id, child_id], [child_id, parent_id]):
                    with self.subTest(source_task_ids=ids):
                        sources = {"source_task_ids": ids}
                        preview = client.post("/api/training/datasets/preview", json=sources)
                        self.assertEqual(preview.status_code, 200, preview.text)
                        data = preview.json()
                        self.assertEqual(data["valid_count"], len(expected))
                        self.assertEqual(data["rejected_counts"]["soft_deleted"], 2)
                        self.assertEqual(data["rejected_counts"]["duplicate_path"], len(child_files))
                        self.assertEqual({item["image_path"] for item in data["sample_preview"]}, expected)

                        exported = client.post(
                            "/api/training/datasets/export",
                            json={
                                **sources,
                                "display_name": "merged",
                                "preview_snapshot_id": data["preview_snapshot_id"],
                            },
                        )
                        self.assertEqual(exported.status_code, 201, exported.text)
                        dataset = exported.json()
                        self.assertEqual(dataset["sample_count"], data["valid_count"])
                        self.assertCountEqual(_read_tar_source_paths(Path(dataset["mount_dir"])), expected)

    def test_retry_failed_caption_task_ignores_soft_deleted_failed_items(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "retry.sqlite3"
            images_dir = tmp / "imgs"
            files = _create_sample_caption_dir(images_dir)

            task_repo = TaskRepository(db_path)
            task_repo.initialize()
            caption_repo = CaptionRepository(db_path)
            caption_repo.initialize()

            task_id = _seed_caption_task(task_repo, caption_repo, images_dir, files, status="failed")
            items, _ = caption_repo.list_items(task_id)
            # Mark first two items failed, soft-delete the first one
            caption_repo.finish_item(items[0].id, "failed", error="bad image")
            caption_repo.finish_item(items[1].id, "failed", error="timeout")
            caption_repo.soft_delete_item(task_id, items[0].id)

            retried = task_repo.retry(task_id)
            self.assertIsNotNone(retried)
            self.assertEqual(retried.status, "pending")

            pending = caption_repo.list_pending_items(task_id)
            self.assertEqual([item.id for item in pending], [items[1].id])
            deleted_item = caption_repo.get_item(task_id, items[0].id)
            self.assertIsNotNone(deleted_item)
            self.assertEqual(deleted_item.status, "failed")
            self.assertIsNotNone(deleted_item.deleted_at)


if __name__ == "__main__":
    unittest.main()
