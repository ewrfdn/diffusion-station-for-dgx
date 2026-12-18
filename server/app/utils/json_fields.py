import json
import sqlite3
from typing import Any


def decode_json_fields(row: sqlite3.Row | dict[str, Any], json_cols: tuple[str, ...] = ()) -> dict[str, Any]:
    out = dict(row)
    for col in json_cols:
        if col in out and isinstance(out[col], str):
            key = col.removesuffix("_json")
            try:
                out[key] = json.loads(out[col])
            except ValueError:
                out[key] = None
    return out
