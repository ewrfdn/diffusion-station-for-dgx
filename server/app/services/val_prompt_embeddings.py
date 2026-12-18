"""Verify shared embedding receipts and track evictions."""

import json
import re
import sqlite3
from pathlib import Path

from ..utils.errors import ServiceError


def apply_embedding_result(db: sqlite3.Connection, cache_id, job_id, result, status, now):
    if not result:
        if status == "succeeded":
            raise ServiceError(409, "缺少单条编码回执")
        if status in ("failed", "cancelled"):
            db.execute(
                """UPDATE val_prompt_embeddings SET status='failed',build_token=NULL,lease_until=NULL,
                   updated_at=?,error_detail=? WHERE build_token=?""",
                (now, status, job_id),
            )
        return
    manifest = db.execute("SELECT cache_key,mount_dir FROM feature_caches WHERE id=?", (cache_id,)).fetchone()
    items = db.execute(
        """SELECT i.encoding_key,e.file_sha256,e.build_token
           FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING (encoding_key)
           WHERE feature_cache_id=?""",
        (cache_id,),
    ).fetchall()
    keys = {i["encoding_key"]: i for i in items}
    receipts = result.get("embeddings") or []
    if (
        not manifest
        or result.get("feature_cache_id") != cache_id
        or result.get("cache_key") != manifest["cache_key"]
        or result.get("item_count") != len(items)
        or len(receipts) != len(keys)
        or {r.get("encoding_key") for r in receipts} != keys.keys()
    ):
        raise ServiceError(409, "单条编码回执与验证清单不一致")
    for r in receipts:
        if not re.fullmatch("[a-f0-9]{64}", r.get("file_sha256") or "") or not (
            isinstance(r.get("file_bytes"), int) and r["file_bytes"] > 0
        ):
            raise ServiceError(409, "单条编码缺少校验信息")
        key = r["encoding_key"]
        row = keys[key]
        # Another set can finish first, or an older callback can arrive after
        # a repair. Only accept conflicting receipts backed by the current file.
        if row["build_token"] not in (None, job_id) or row["file_sha256"] not in (None, r["file_sha256"]):
            marker = Path(manifest["mount_dir"]).parent / "_entries" / key[:2] / key / ".verified"
            try:
                verified = not marker.is_symlink() and json.loads(marker.read_text(encoding="utf-8")) == r
            except (OSError, ValueError):
                verified = False
            if not verified:
                raise ServiceError(409, "共享编码已更新，拒绝过期回执")
        db.execute(
            """UPDATE val_prompt_embeddings SET status='ready',file_sha256=?,file_bytes=?,
               updated_at=?,last_used_at=?,build_token=NULL,lease_until=NULL,error_detail=NULL
               WHERE encoding_key=?""",
            (r["file_sha256"], r["file_bytes"], now, now, r["encoding_key"]),
        )


def record_evictions(training, evicted, now):
    with training._connect() as db, db:
        db.executemany(
            """UPDATE val_prompt_embeddings SET status='evicted',updated_at=?,file_bytes=0,
               build_token=NULL,lease_until=NULL WHERE encoding_key=? AND NOT EXISTS (
                   SELECT 1 FROM val_prompt_cache_items i JOIN feature_caches c ON c.id=i.feature_cache_id
                   WHERE i.encoding_key=val_prompt_embeddings.encoding_key AND c.status IN ('building','ready')
               )""",
            [(now, key) for key in evicted],
        )
