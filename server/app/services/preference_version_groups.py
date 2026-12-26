"""Track all source groups while retaining the v1 primary group on each version."""

import sqlite3


def link_sources(db: sqlite3.Connection, version_id: str, group_ids: tuple[str, ...]) -> None:
    db.executemany(
        "INSERT INTO preference_version_groups(version_id,group_id) VALUES (?,?)",
        [(version_id, gid) for gid in group_ids[1:]],
    )


def bound_dataset(db: sqlite3.Connection, group_id: str) -> str | None:
    row = db.execute(
        """SELECT dataset_id FROM preference_versions WHERE group_id=?1
           UNION ALL SELECT v.dataset_id FROM preference_version_groups s
           JOIN preference_versions v ON v.id=s.version_id WHERE s.group_id=?1 LIMIT 1""", (group_id,)
    ).fetchone()
    return row[0] if row else None
