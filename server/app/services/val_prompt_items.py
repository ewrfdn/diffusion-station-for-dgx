import sqlite3
from typing import Any

from ..utils.ids import make_id


def insert_items(
    conn: sqlite3.Connection, set_id: str, items: list[dict[str, Any]], now: str
) -> None:
    conn.executemany(
        """INSERT INTO val_prompt_items (
               id, set_id, sort_order, label, prompt_text, seed, created_at, updated_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (make_id("vpi"), set_id, int(item.get("sort_order", idx)), str(item.get("label", "")),
             str(item["prompt_text"]), int(item.get("seed", 42)), now, now)
            for idx, item in enumerate(items)
        ],
    )


def list_items(conn: sqlite3.Connection, set_id: str) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM val_prompt_items WHERE set_id = ? ORDER BY sort_order", (set_id,))
    return [dict(row) for row in rows]
