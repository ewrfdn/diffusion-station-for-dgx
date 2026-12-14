import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .captions import LEGACY_PATHS, CaptionRepository


class DeletionConflict(Exception):
    pass


def _key(path: str | Path) -> str:
    # Stored paths are absolute. Compare without following a redirected file.
    return os.path.normcase(os.path.normpath(path))


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    task_id: str
    image_ids: tuple[int, ...]
    caption_ids: tuple[int, ...]
    caption_tasks: tuple[str, ...]
    call_count: int
    fingerprint: str

    @property
    def caption_count(self) -> int:
        return len(self.caption_ids)

    def apply(self, db: sqlite3.Connection, summary: dict) -> None:
        """Run on the same write transaction that produced this plan."""
        # image_id uses SET NULL, so remove the linked items before the images.
        # llm_calls.item_id cascades when its caption item is removed.
        db.execute(
            "DELETE FROM caption_items WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps(self.caption_ids),),
        )
        db.execute(
            "DELETE FROM extracted_images WHERE task_id = ? AND id IN (SELECT value FROM json_each(?))",
            (self.task_id, json.dumps(self.image_ids)),
        )
        db.execute(
            "UPDATE tasks SET summary_json = ? WHERE id = ?",
            (json.dumps(summary, ensure_ascii=False), self.task_id),
        )
        for task_id in self.caption_tasks:
            error = db.execute(
                "SELECT json_extract(summary_json, '$.error') FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()[0]
            updated = CaptionRepository.summarize_in_transaction(db, task_id, error=error)
            db.execute(
                "UPDATE tasks SET summary_json = ? WHERE id = ?",
                (json.dumps(updated, ensure_ascii=False), task_id),
            )


def plan_deletion(db: sqlite3.Connection, task_id: str, images: dict[str, Path]) -> DeletionPlan:
    """Identify every caption referencing the selected gallery entries, including legacy rows."""
    keys = {_key(image): _key(image.with_suffix(".json")) for image in images.values()}
    if not keys or len(keys) != len(images):
        raise DeletionConflict("请选择有效且不重复的抽帧图片")
    sidecars = set(keys.values())
    # A worker scanning a parent folder may not have seeded its caption items yet.
    parents = {_key(folder) for image in images.values() for folder in image.parents}
    for row in db.execute(
        """SELECT input_dir FROM tasks
           WHERE task_type = 'image_caption' AND status IN ('pending', 'running')"""
    ):
        if _key(row["input_dir"]) in parents:
            raise DeletionConflict("标注任务正在处理此目录，请等待结束后再删除图片")

    digest = hashlib.sha256()
    digest.update(json.dumps([task_id, sorted(keys)]).encode())
    image_ids: dict[int, str] = {}
    for row in db.execute(
        """SELECT id, rel_path, path FROM extracted_images
           WHERE task_id = ? AND rel_path IN (SELECT value FROM json_each(?)) ORDER BY id""",
        (task_id, json.dumps(list(images))),
    ):
        path = _key(row["path"])
        if path != _key(images[row["rel_path"]]):
            raise DeletionConflict("图片记录与任务索引不一致，请检查抽帧结果")
        image_ids[row["id"]] = path
        digest.update(json.dumps(tuple(row)).encode())

    # Look up both paths, even for rows without image_id. The last branch is
    # limited to legacy spellings. Recheck every candidate by normalized path.
    collation = "COLLATE NOCASE" if os.name == "nt" else ""
    candidates = f"""
        SELECT id FROM caption_items WHERE image_id IN (SELECT value FROM json_each(?))
        UNION SELECT id FROM caption_items WHERE path {collation} IN (SELECT value FROM json_each(?))
        UNION SELECT id FROM caption_items WHERE sidecar_path {collation} IN (SELECT value FROM json_each(?))
        UNION SELECT id FROM caption_items WHERE {LEGACY_PATHS}
    """
    params = [json.dumps(list(image_ids)), json.dumps(list(keys)), json.dumps(list(sidecars))]
    # SQLite NOCASE only folds ASCII. Restrict the Unicode fallback to collections
    # that could have scanned the selected folders.
    if os.name == "nt" and any(not c.isascii() and c.lower() != c.upper() for key in keys for c in key):
        roots = db.execute("SELECT id, input_dir FROM tasks WHERE task_type = 'image_caption'")
        candidates += " UNION SELECT id FROM caption_items WHERE task_id IN (SELECT value FROM json_each(?))"
        params.append(json.dumps([row["id"] for row in roots if _key(row["input_dir"]) in parents]))
    caption_ids: list[int] = []
    caption_tasks: set[str] = set()
    for row in db.execute(
        f"""SELECT id, task_id, image_id, path, sidecar_path, status, updated_at, deleted_at
            FROM caption_items WHERE id IN ({candidates}) ORDER BY id""", params
    ):
        path = _key(row["path"])
        sidecar = _key(row["sidecar_path"])
        image_id = row["image_id"]
        if path not in keys:
            if sidecar in sidecars:
                raise DeletionConflict("多张图片共用一个同名 JSON，无法单独删除")
            if image_id in image_ids:
                raise DeletionConflict("标注记录指向了其他图片，请检查标注数据")
            continue
        if sidecar != keys[path] or (image_id is not None and image_ids.get(image_id) != path):
            raise DeletionConflict("标注记录与抽帧图片不匹配，请检查标注数据")
        caption_ids.append(row["id"])
        caption_tasks.add(row["task_id"])
        digest.update(json.dumps(tuple(row)).encode())

    for row in db.execute(
        """SELECT status, deletion_pending FROM tasks
           WHERE id IN (SELECT value FROM json_each(?))""", (json.dumps(sorted(caption_tasks)),)
    ):
        if row["status"] in ("pending", "running") or row["deletion_pending"]:
            raise DeletionConflict("关联标注任务正在处理或删除，请稍后重试")

    call_count = 0
    for row in db.execute(
        """SELECT id, item_id, finished_at FROM llm_calls
           WHERE item_id IN (SELECT value FROM json_each(?)) ORDER BY id""", (json.dumps(caption_ids),)
    ):
        call_count += 1
        digest.update(json.dumps(tuple(row)).encode())
    return DeletionPlan(
        task_id, tuple(image_ids), tuple(caption_ids), tuple(sorted(caption_tasks)),
        call_count, digest.hexdigest(),
    )
