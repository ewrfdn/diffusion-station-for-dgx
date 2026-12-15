import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path


class DeletionConflict(Exception):
    pass


def _key(path: str | Path) -> str:
    # Compare absolute paths without following a redirected file.
    return os.path.normcase(os.path.normpath(path))


def ensure_no_caption_references(
    db: sqlite3.Connection, root: Path, *, selected: set[str] | None = None,
) -> None:
    """Check both the live library and its recycle bin in the deletion transaction."""
    root_key = _key(root)
    prefix = root_key + os.sep
    for row in db.execute(
        """SELECT input_dir FROM tasks WHERE task_type = 'image_caption'
           AND (status = 'running' OR (status = 'pending' AND pause_requested = 0))"""
    ):
        # The worker may be scanning a directory before creating any items.
        folder = Path(_key(row["input_dir"]))
        if selected is None:
            overlaps = Path(root_key).is_relative_to(folder) or folder.is_relative_to(root_key)
        else:
            overlaps = any(Path(path).is_relative_to(folder) for path in selected)
        if overlaps:
            raise DeletionConflict("标注任务正在处理此目录，请等待结束后再删除")

    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='caption_items'").fetchone():
        return
    # image_id can link to a matching hash at a different location. Only the
    # actual source file is protected, including legacy paths with '..'.
    query = "SELECT path FROM caption_items"
    params = ()
    if os.name != "nt":
        # Windows needs Unicode case folding and mixed-separator normalization.
        if selected is None:
            query += " WHERE substr(path, 1, length(?)) = ?"
            params = (prefix, prefix)
        else:
            query += " WHERE path IN (SELECT value FROM json_each(?))"
            params = (json.dumps(sorted(selected)),)
        query += " OR instr(path, '/../') OR instr(path, '/./') OR instr(path, '//')"
    for row in db.execute(query, params):
        path = _key(row["path"])
        if (path in selected if selected is not None else path.startswith(prefix)):
            raise DeletionConflict("图片仍被标注引用（含回收站），无法删除原图")


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    task_id: str
    image_ids: tuple[int, ...]
    fingerprint: str

    def apply(self, db: sqlite3.Connection, summary: dict) -> None:
        """Run on the same write transaction that produced this plan."""
        db.execute(
            "DELETE FROM extracted_images WHERE task_id = ? AND id IN (SELECT value FROM json_each(?))",
            (self.task_id, json.dumps(self.image_ids)),
        )
        db.execute(
            "UPDATE tasks SET summary_json = ? WHERE id = ?",
            (json.dumps(summary, ensure_ascii=False), self.task_id),
        )


def plan_deletion(db: sqlite3.Connection, task_id: str, root: Path, images: dict[str, Path]) -> DeletionPlan:
    keys = {_key(image) for image in images.values()}
    if not keys or len(keys) != len(images):
        raise DeletionConflict("请选择有效且不重复的抽帧图片")
    ensure_no_caption_references(db, root, selected=keys)

    digest = hashlib.sha256(json.dumps([task_id, sorted(keys)]).encode())
    image_ids = []
    for row in db.execute(
        """SELECT id, rel_path, path, file_sha256 FROM extracted_images
           WHERE task_id = ? AND rel_path IN (SELECT value FROM json_each(?)) ORDER BY id""",
        (task_id, json.dumps(list(images))),
    ):
        if _key(row["path"]) != _key(images[row["rel_path"]]):
            raise DeletionConflict("图片记录与任务索引不一致，请检查抽帧结果")
        image_ids.append(row["id"])
        digest.update(json.dumps(tuple(row)).encode())
    return DeletionPlan(task_id, tuple(image_ids), digest.hexdigest())
