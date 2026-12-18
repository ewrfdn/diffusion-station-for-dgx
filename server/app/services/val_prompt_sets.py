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
from .val_prompt_items import insert_items, list_items


def val_prompt_revision(record: dict[str, Any]) -> str:
    # Include the set ID and ordered items even when two writes share a timestamp.
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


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
                conn.execute("DELETE FROM val_prompt_items WHERE set_id = ?", (set_id,))
                insert_items(conn, set_id, items, now)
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

            now = utc_now_iso()
            conn.executemany(
                """UPDATE val_prompt_items SET label=?, prompt_text=?, seed=?, updated_at=?
                   WHERE set_id=? AND id=?""",
                [(row["label"], row["prompt_text"], row["seed"], now, set_id, key) for key, row in updates.items()],
            )
            insert_items(conn, set_id, additions, now)
            conn.execute("UPDATE val_prompt_sets SET updated_at=? WHERE id=?", (now, set_id))
            saved = self.read_in_transaction(conn, set_id)
            assert saved is not None
            return saved

    def delete(self, set_id: str) -> bool:
        with self.training._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM feature_caches WHERE val_prompt_set_id=?", (set_id,)).fetchone():
                raise ServiceError(409, "验证集合仍有关联缓存，请先清理缓存或保留集合继续编辑")
            cur = conn.execute("DELETE FROM val_prompt_sets WHERE id = ?", (set_id,))
            conn.commit()
            return cur.rowcount > 0

    def list(self) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            sets = conn.execute("SELECT * FROM val_prompt_sets ORDER BY created_at DESC").fetchall()
            items_rows = conn.execute("SELECT * FROM val_prompt_items ORDER BY sort_order ASC").fetchall()
        by_set: dict[str, list[dict[str, Any]]] = {}
        for row in items_rows:
            by_set.setdefault(row["set_id"], []).append(dict(row))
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
                """SELECT s.id, s.name, s.description, s.created_at, s.updated_at,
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
        return {**dict(row), "items": list_items(conn, set_id)}

    def get(self, set_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            return self.read_in_transaction(conn, set_id)
