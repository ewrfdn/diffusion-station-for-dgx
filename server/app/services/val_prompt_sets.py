from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from ..schemas.val_prompts import MAX_VAL_PROMPTS, ValPromptChanges
from ..utils.errors import ServiceError, ValPromptSetConflict
from ..utils.ids import make_id
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService
from .image_gc_queue import release_candidates
from .images import stage_inputs
from .val_prompt_item_images import attach_inputs, inputs_for_set, replace_inputs
from .val_prompt_items import insert_items, list_items


def val_prompt_revision(record: dict[str, Any]) -> str:
    # Include the set ID and ordered items even when two writes share a timestamp.
    text_only = record.get("kind") == "text"
    if text_only:
        record = {k: v for k, v in record.items() if k != "kind"}
    # The literal default must preserve revisions issued before trigger support.
    rows = [row.copy() for row in record["items"]]
    for row in rows:
        if text_only:
            row.pop("mode", None)
        if row.get("aspect_ratio") == "auto":
            row.pop("aspect_ratio")
        if not row.get("use_trigger"):
            row.pop("use_trigger", None)
    record = {**record, "items": rows}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _keep_prompt_options(items: list[dict], previous: list[dict]) -> list[dict]:
    """Older full-set clients send no IDs. Match unchanged rows before in-place edits."""
    fields = [key for key, default in (("use_trigger", False), ("aspect_ratio", "auto"))
              if any(key not in item for item in items) and any(row[key] != default for row in previous)]
    if not fields:
        return items
    rows = [item.copy() for item in items]
    remaining = dict(enumerate(previous))
    for index, item in enumerate(rows):
        matches = [i for i, row in remaining.items() if row["prompt_text"] == item["prompt_text"]]
        if matches:
            match = min(matches, key=lambda i: (
                remaining[i]["seed"] != item.get("seed", 42),
                remaining[i]["label"] != item.get("label", ""), abs(i - index),
            ))
            source = remaining.pop(match)
            for key in fields:
                item.setdefault(key, source[key])
    if len(rows) == len(previous):
        for index, row in remaining.items():
            for key in fields:
                rows[index].setdefault(key, row[key])
    return rows


class ValPromptSetService(TrainingTableService):
    def create(self, name: str, description: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        now = utc_now_iso()
        set_id = make_id("vps")
        with self.training._connect() as conn, conn:
            conn.execute(
                "INSERT INTO val_prompt_sets (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (set_id, name, description, now, now),
            )
            insert_items(conn, set_id, items, now)
            created = self.read_in_transaction(conn, set_id)
            assert created is not None
            return created

    def update(
        self, set_id: str, name: str | None, description: str | None, items: list[dict[str, Any]] | None,
        *, expected_revision: str | None = None,
    ) -> dict[str, Any] | None:
        with self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self.read_in_transaction(conn, set_id)
            if current is None:
                return None
            if expected_revision is not None and val_prompt_revision(current) != expected_revision:
                raise ValPromptSetConflict
            now = utc_now_iso()
            conn.execute(
                """UPDATE val_prompt_sets SET name = COALESCE(?, name),
                   description = COALESCE(?, description), updated_at = ? WHERE id = ?""",
                (name, description, now, set_id),
            )
            if items is not None:
                if current["kind"] == "image" or any(item.get("images") for item in current["items"]):
                    raise ServiceError(409, "含图片的验证集合不能通过纯文本接口整组覆盖")
                conn.execute("DELETE FROM val_prompt_items WHERE set_id = ?", (set_id,))
                insert_items(conn, set_id, _keep_prompt_options(items, current["items"]), now)
            return self.read_in_transaction(conn, set_id)

    def upsert_items(
        self, set_id: str, items: ValPromptChanges, *, expected_revision: str | None = None,
    ) -> dict[str, Any]:
        with self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self.read_in_transaction(conn, set_id)
            if current is None:
                raise ServiceError.not_found("验证词集合")
            if expected_revision is not None and val_prompt_revision(current) != expected_revision:
                raise ValPromptSetConflict

            existing = {row["id"]: row for row in current["items"]}
            updates = {}
            additions = []
            next_order = max((row["sort_order"] for row in current["items"]), default=-1) + 1
            for change in items:
                values = change.model_dump(exclude_none=True, exclude={"id"})
                if current["kind"] == "image" and values.get("aspect_ratio", "auto") != "auto":
                    raise ServiceError(422, "图像验证尺寸由缓存决定，不能单独指定画面比例")
                if change.id is None:
                    additions.append({**values, "sort_order": next_order + len(additions)})
                elif change.id not in existing:
                    raise ServiceError(404, "当前集合中不存在指定的验证词条目")
                elif change.id in updates:
                    raise ServiceError(422, "同一批不能重复修改同一条验证词")
                else:
                    updates[change.id] = {**existing[change.id], **values}
            if len(current["items"]) + len(additions) > MAX_VAL_PROMPTS:
                raise ServiceError(422, f"每个集合最多 {MAX_VAL_PROMPTS} 条验证词")
            if current["kind"] == "image" and additions:
                raise ServiceError(422, "图像集合新增条目必须提供图片，请使用图像集合编辑器")

            now = utc_now_iso()
            conn.executemany(
                """UPDATE val_prompt_items SET label=?, prompt_text=?, use_trigger=?, seed=?, aspect_ratio=?, updated_at=?
                   WHERE set_id=? AND id=?""",
                [(row["label"], row["prompt_text"], row["use_trigger"], row["seed"], row["aspect_ratio"], now, set_id, key)
                 for key, row in updates.items()],
            )
            insert_items(conn, set_id, additions, now)
            conn.execute("UPDATE val_prompt_sets SET updated_at=? WHERE id=?", (now, set_id))
            saved = self.read_in_transaction(conn, set_id)
            assert saved is not None
            return saved

    def set_item_images(self, set_id: str, item_id: str, files: list[tuple[str, bytes]], *, revision: str):
        """Internal storage API for authorized validation files, in model input order."""
        with stage_inputs(self.training.db_path, files) as publish, self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self.read_in_transaction(conn, set_id)
            if current is None or not any(item["id"] == item_id for item in current["items"]):
                raise ServiceError.not_found("验证条目")
            if val_prompt_revision(current) != revision:
                raise ValPromptSetConflict
            replace_inputs(conn, item_id, publish(conn))
            now = utc_now_iso()
            conn.execute("UPDATE val_prompt_items SET updated_at=? WHERE id=?", (now, item_id))
            conn.execute("UPDATE val_prompt_sets SET updated_at=? WHERE id=?", (now, set_id))
            release_candidates(conn)
            return self.read_in_transaction(conn, set_id)

    def delete(self, set_id: str) -> bool:
        with self.training._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM feature_caches WHERE val_prompt_set_id=?", (set_id,)).fetchone():
                raise ServiceError(409, "验证集合仍有关联缓存，请先清理缓存或保留集合继续编辑")
            cur = conn.execute("DELETE FROM val_prompt_sets WHERE id = ?", (set_id,))
            release_candidates(conn)
            conn.commit()
            return cur.rowcount > 0

    def list(self) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            sets = conn.execute("SELECT * FROM val_prompt_sets ORDER BY created_at DESC").fetchall()
            items_rows = attach_inputs(list_items(conn), inputs_for_set(conn))
        by_set: dict[str, list[dict[str, Any]]] = {}
        for row in items_rows:
            by_set.setdefault(row["set_id"], []).append(row)
        result: list[dict[str, Any]] = []
        for s in sets:
            d = dict(s)
            d["items"] = by_set.get(s["id"], [])
            result.append(d)
        return result

    def list_summaries(self, *, offset: int, limit: int) -> dict[str, Any]:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            total = conn.execute("SELECT COUNT(*) FROM val_prompt_sets").fetchone()[0]
            rows = conn.execute(
                """SELECT s.id, s.name, s.description, s.kind, s.created_at, s.updated_at,
                          (SELECT COUNT(*) FROM val_prompt_items i WHERE i.set_id = s.id) AS item_count
                   FROM val_prompt_sets s ORDER BY s.created_at DESC, s.id DESC LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
            return {"items": [dict(row) for row in rows], "total": total}

    @staticmethod
    def read_in_transaction(conn: sqlite3.Connection, set_id: str) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM val_prompt_sets WHERE id = ?", (set_id,)).fetchone()
        if row is None:
            return None
        return {**dict(row), "items": attach_inputs(list_items(conn, set_id), inputs_for_set(conn, set_id))}

    def get(self, set_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            return self.read_in_transaction(conn, set_id)
