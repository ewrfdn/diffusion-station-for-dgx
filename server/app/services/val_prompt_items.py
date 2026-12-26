import sqlite3
from typing import Any

from ..utils.ids import make_id


def insert_items(
    conn: sqlite3.Connection, set_id: str, items: list[dict[str, Any]], now: str
) -> None:
    conn.executemany(
        """INSERT INTO val_prompt_items (
               id, set_id, sort_order, label, prompt_text, use_trigger, seed, created_at, updated_at, mode
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (make_id("vpi"), set_id, int(item.get("sort_order", idx)), str(item.get("label", "")),
             str(item["prompt_text"]), item.get("use_trigger", False), int(item.get("seed", 42)),
             now, now, item.get("mode", "t2i"))
            for idx, item in enumerate(items)
        ],
    )


def list_items(conn: sqlite3.Connection, set_id: str | None = None) -> list[dict[str, Any]]:
    where = "WHERE set_id = ?" if set_id is not None else ""
    rows = conn.execute(
        f"SELECT * FROM val_prompt_items {where} ORDER BY sort_order", (set_id,) if set_id is not None else (),
    )
    return [{**row, "use_trigger": bool(row["use_trigger"])} for row in rows]
