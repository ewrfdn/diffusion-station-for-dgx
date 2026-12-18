"""Shared generation records. All mutations join the originating business transaction."""

import json
from uuid import uuid4

from ..migrations import generated_v1 as v1
from ..services.errors import ServiceError


def history(
    repo, *, offset, limit, origin=None, status=None, model_id=None, checkpoint_id=None, file_sha256=None
):
    """Page first, then resolve live preview links. Retired rows never alias a newer picture."""
    filters = {
        "origin": origin,
        "status": status,
        "model_id": model_id,
        "checkpoint_id": checkpoint_id,
        "file_sha256": file_sha256,
    }
    conditions = ["origin IN ('train_sample','eval_sample')"]
    values = []
    for column, value in filters.items():
        if value is not None:
            conditions.append(f"{column}=?")
            values.append(value)
    where = " AND ".join(conditions)
    with repo._connect() as db:
        db.execute("BEGIN")
        total = db.execute(f"SELECT count(*) FROM generated_images WHERE {where}", values).fetchone()[0]
        page = db.execute(
            f"""
            SELECT g.*, coalesce(t.id,e.id) AS sample_id
            FROM (SELECT * FROM generated_images WHERE {where}
                  ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?) g
            LEFT JOIN lora_samples t ON t.generated_image_id=g.id AND g.origin='train_sample'
            LEFT JOIN lora_eval_samples e ON e.generated_image_id=g.id AND g.origin='eval_sample'
            ORDER BY g.created_at DESC, g.id DESC
        """,
            (*values, limit, offset),
        )
        items = []
        for row in page:
            item = dict(row)
            item["params"] = json.loads(item.pop("params_json"))
            items.append(item)
        return {"items": items, "total": total}


def _new_id():
    return "gi_" + uuid4().hex


def link_training(db, job_id, step, sample_ids, manifest):
    """Preserve published results when a training slot is rendered again."""
    for sample, image in list(v1.training_rows(db, job_id=job_id, step=step, manifest=manifest)):
        if sample["id"] not in sample_ids:
            continue
        previous = db.execute(
            "SELECT * FROM generated_images WHERE id=?", (sample["generated_image_id"],)
        ).fetchone()
        if previous:
            # A resumed Agent scans old manifests again, sometimes with a new run token.
            params = json.loads(previous["params_json"])
            source = params["source"]
            before = source.get("manifest_created_at")
            if before and manifest and before > manifest:
                raise ServiceError(409, "拒绝过期的采样清单")
            same_input = (
                params["positive_prompt"] == sample["prompt_text"]
                and params["seed"] == str(sample["seed"])
                and params["steps"] == sample["steps"]
                and params["cfg_scale"] == sample["cfg_scale"]
                and previous["checkpoint_id"] == image["checkpoint_id"]
                and previous["file_relpath"] == image["file_relpath"]
                and previous["file_width"] == image["file_width"]
                and previous["file_height"] == image["file_height"]
            )
            same_file = (previous["file_sha256"], previous["file_size_bytes"]) == (
                sample["file_sha256"],
                sample["file_size_bytes"],
            )
            if (
                same_input
                and (not before or not manifest or before == manifest)
                and (same_file or (manifest and (not previous["file_sha256"] or not sample["file_sha256"])))
            ):
                # Old callbacks and the first read may have provided different subsets
                # of the file identity. Keep both copies in sync during a manifest replay.
                if not same_file:
                    db.execute(
                        """UPDATE generated_images
                                  SET file_sha256=coalesce(file_sha256,?),file_size_bytes=coalesce(file_size_bytes,?)
                                  WHERE id=?""",
                        (sample["file_sha256"], sample["file_size_bytes"], previous["id"]),
                    )
                db.execute(
                    """UPDATE lora_samples SET created_at=?,file_sha256=coalesce(file_sha256,?),
                              file_size_bytes=coalesce(file_size_bytes,?) WHERE id=?""",
                    (
                        previous["created_at"],
                        previous["file_sha256"],
                        previous["file_size_bytes"],
                        sample["id"],
                    ),
                )
                continue
            if (
                before
                and before == manifest
                and (not same_input or (previous["file_sha256"] and sample["file_sha256"] and not same_file))
            ):
                raise ServiceError(409, "同一采样清单返回了不同结果")
            db.execute(
                """UPDATE generated_images SET file_state='purged',file_relpath=NULL
                          WHERE id=? AND (file_relpath IS NULL OR file_relpath NOT LIKE 'generated/%')""",
                (previous["id"],),
            )
        gid = _new_id()
        image["finished_at"] = image["created_at"]
        v1.insert_image(db, sample, image, "train_sample", gid)
        db.execute("UPDATE lora_samples SET generated_image_id=? WHERE id=?", (gid, sample["id"]))


def link_evaluation(db, run_id):
    for sample, image in list(v1.evaluation_rows(db, run_id=run_id)):
        gid = _new_id()
        v1.insert_image(db, sample, image, "eval_sample", gid)
        db.execute("UPDATE lora_eval_samples SET generated_image_id=? WHERE id=?", (gid, sample["id"]))


def sync_evaluation(db, run_id, attempt, running, now):
    # Older successful items in a retried batch keep their original paths and metadata.
    prefix = f"lora-evals/{run_id}/" + (f"retry_{attempt}/" if attempt else "")
    db.execute(
        """
        UPDATE generated_images AS g SET
            status=CASE WHEN s.status='pending' AND ? THEN 'running' ELSE s.status END,
            started_at=coalesce(g.started_at, CASE WHEN ? THEN ? END),
            finished_at=s.finished_at, error_detail=s.error_detail,
            file_state=CASE WHEN s.status='succeeded' THEN 'unverified' ELSE 'none' END,
            file_relpath=? || s.image_relpath, file_sha256=s.file_sha256, file_size_bytes=s.file_size_bytes
        FROM lora_eval_samples s
        WHERE s.run_id=? AND s.generated_image_id=g.id AND g.retry_count=?
          AND g.status IN ('pending','running')""",
        (running, running, now, prefix, run_id, attempt),
    )


def retry_evaluation(db, run_id, attempt):
    changed = db.execute(
        """
        UPDATE generated_images SET status='pending', retry_count=retry_count+1,
            started_at=NULL,finished_at=NULL,elapsed_ms=NULL,error_detail=NULL,file_width=NULL,file_height=NULL
        WHERE retry_count=? AND status IN ('failed','cancelled') AND id IN (
            SELECT generated_image_id FROM lora_eval_samples
            WHERE run_id=? AND status IN ('failed','cancelled')
        )""",
        (attempt, run_id),
    )
    slots = db.execute(
        """UPDATE lora_eval_samples SET status='pending',error_detail=NULL,finished_at=NULL
                          WHERE run_id=? AND status IN ('failed','cancelled')""",
        (run_id,),
    )
    if not slots.rowcount or slots.rowcount != changed.rowcount:
        raise ServiceError(409, "该评测没有可重试的图片")
