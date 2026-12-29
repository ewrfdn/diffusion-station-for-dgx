"""Shared generation records. All mutations join the originating business transaction."""

import hashlib
import json
from uuid import uuid4

from ..schemas.image_cache import ImageInfo, ImageSource, ImageType
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import generated_sources_v1 as v1
from .generated_image_inputs import snapshot_inputs
from .images import register_image


def snapshot_digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def history(
    training, *, offset, limit, origin=None, status=None, model_id=None, checkpoint_id=None, file_sha256=None
):
    """Page first, then resolve live preview links. Retired rows never alias a newer picture."""
    filters = {
        "origin": origin,
        "status": status,
        "model_id": model_id,
        "checkpoint_id": checkpoint_id,
        "file_sha256": file_sha256,
    }
    conditions = ["origin IN ('train_sample','eval_sample','preference_candidate')"]
    values = []
    for column, value in filters.items():
        if value is not None:
            conditions.append(f"{column}=?")
            values.append(value)
    where = " AND ".join(conditions)
    with training._connect() as db:
        db.execute("BEGIN")
        total = db.execute(f"SELECT count(*) FROM generated_images WHERE {where}", values).fetchone()[0]
        page = db.execute(
            f"""
            SELECT g.*, coalesce(t.id,e.id,c.id) AS sample_id
            FROM (SELECT * FROM generated_images WHERE {where}
                  ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?) g
            LEFT JOIN lora_samples t ON t.generated_image_id=g.id AND g.origin='train_sample'
            LEFT JOIN lora_eval_samples e ON e.generated_image_id=g.id AND g.origin='eval_sample'
            LEFT JOIN preference_candidates c ON c.generated_image_id=g.id AND g.origin='preference_candidate'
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


def create_validation_image(
    db, model_id, prompt_cache_id, encoding_key, checkpoint_id, params, *, origin="train_sample", created_at=None,
):
    """Preallocate one immutable image in the owner's transaction."""
    gid = _new_id()
    db.execute(
        """
        INSERT INTO generated_images(id,origin,created_at,model_id,prompt_cache_id,encoding_key,checkpoint_id,params_json)
        VALUES (?,?,?,?,?,?,?,?)""",
        (
            gid,
            origin,
            created_at or utc_now_iso(),
            model_id,
            prompt_cache_id,
            encoding_key,
            checkpoint_id,
            json.dumps(params, ensure_ascii=False, allow_nan=False),
        ),
    )
    snapshot_inputs(db, gid, prompt_cache_id, params["source"]["prompt_index"])
    return gid


def record_result(db, result, relpath, now):
    content_id = None
    if relpath:
        content_id = register_image(db, ImageInfo(
            result.file_sha256, result.file_size_bytes, result.width, result.height, "image/png",
        ))
    changed = db.execute(
        """
        UPDATE generated_images SET status=?,started_at=coalesce(started_at,?),finished_at=?,elapsed_ms=?,
            file_state=?,file_relpath=?,file_width=?,file_height=?,file_sha256=?,file_size_bytes=?,error_detail=?,
            content_image_id=?
        WHERE id=? AND retry_count=? AND status IN ('pending','running')""",
        (
            result.status,
            now,
            now,
            result.elapsed_ms,
            "available" if relpath else "none",
            relpath,
            result.width,
            result.height,
            result.file_sha256,
            result.file_size_bytes,
            result.error_detail,
            content_id,
            result.generated_image_id,
            result.retry_count,
        ),
    )
    if changed.rowcount != 1:
        raise ServiceError(409, "图片已结束或已开始新的重试")


def link_training(db, job_id, step, sample_ids, manifest):
    """Preserve published results when a training slot is rendered again."""
    sizes = db.execute(
        "SELECT json_extract(spec_json, '$.validation.prompt_sizes') FROM train_jobs WHERE id=?", (job_id,)
    ).fetchone()
    prompt_sizes = json.loads(sizes[0]) if sizes and sizes[0] else {}
    written = []
    for sample, image in list(v1.training_rows(db, job_id=job_id, step=step, manifest=manifest)):
        if sample["id"] not in sample_ids:
            continue
        size = prompt_sizes.get(str(sample["prompt_index"]))
        if size:
            params = json.loads(image["params_json"])
            params["width"], params["height"] = size
            image["params_json"] = json.dumps(params, ensure_ascii=False, separators=(",", ":"))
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
                if previous["content_image_id"] is None:
                    written.append(previous["id"])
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
        snapshot_inputs(db, gid, image["prompt_cache_id"], sample["prompt_index"])
        db.execute("UPDATE lora_samples SET generated_image_id=? WHERE id=?", (gid, sample["id"]))
        written.append(gid)
    return written


def link_evaluation(db, run_id, *, cache_seeds=None, checkpoint_id=None, image_prompts=None, prompt_sizes=None):
    for sample, image in list(v1.evaluation_rows(db, run_id=run_id)):
        size = (prompt_sizes or {}).get(str(sample["prompt_index"]))
        if cache_seeds is not None or checkpoint_id is not None or image_prompts or size:
            params = json.loads(image["params_json"])
            if size:
                params["width"], params["height"] = size
            if image_prompts:
                params.update(image_prompts[sample["prompt_index"]], image_conditioning_version=1)
            if cache_seeds is not None:
                params["cache_seed"] = str(cache_seeds[sample["prompt_index"]])
            if checkpoint_id is not None:
                params["source"].update(lora_asset_id=None, source_checkpoint_id=checkpoint_id)
            image["params_json"] = json.dumps(params, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        gid = _new_id()
        v1.insert_image(db, sample, image, "eval_sample", gid)
        snapshot_inputs(db, gid, image["prompt_cache_id"], sample["prompt_index"])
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


def mark_unavailable(training, source: ImageSource, *, invalid=False):
    if not source.generated_image_id:
        return
    with training._connect() as db, db:
        if source.manual_repair:
            db.execute(
                """UPDATE preference_repairs SET file_state=?
                   WHERE generated_image_id=? AND group_id=? AND file_state IN ('available','missing')
                     AND file_sha256=? AND file_size_bytes=?""",
                ("invalid" if invalid else "missing", source.generated_image_id, source.owner_id,
                 source.digest, source.size),
            )
            return
        db.execute(
            """UPDATE generated_images SET file_state=?,
                         file_relpath=CASE WHEN ? THEN NULL ELSE file_relpath END
                      WHERE id=? AND file_state IN ('unverified','available','missing')
                        AND file_sha256 IS ? AND file_size_bytes IS ?""",
            (
                "invalid" if invalid else "missing",
                invalid,
                source.generated_image_id,
                source.digest,
                source.size,
            ),
        )


def update_sample_identity(
    training,
    kind: ImageType,
    item_id: str,
    source: ImageSource,
    digest: str,
    size: int,
    dimensions: tuple[int, int],
    *,
    mime: str = "image/png",
) -> bool:
    """Do not overwrite a newer Agent result with a stale first-read backfill."""
    if source.catalog_digest not in (None, digest) or (source.digest is not None and source.digest != digest) or (
        source.size is not None and source.size != size
    ):
        mark_unavailable(training, source, invalid=True)
        return False
    values = (
        digest,
        size,
        item_id,
        source.owner_id,
        str(source.path),
        source.digest,
        source.size,
        source.generated_image_id,
    )
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        info = ImageInfo(digest, size, *dimensions, mime)
        if source.manual_repair:
            restored = db.execute(
                """UPDATE preference_repairs SET file_state='available',content_image_id=?
                   WHERE id=? AND group_id=? AND generated_image_id=? AND file_state IN ('missing','available')
                     AND file_sha256=? AND file_size_bytes=?""",
                (register_image(db, info), item_id, source.owner_id, source.generated_image_id, digest, size),
            ).rowcount
            if not restored:
                db.rollback()
            return bool(restored)
        if kind == "train_sample":
            result = db.execute(
                """UPDATE lora_samples SET file_sha256=?,file_size_bytes=?
                   WHERE id=? AND job_id=? AND image_path=? AND file_sha256 IS ? AND file_size_bytes IS ?
                   AND generated_image_id=?""",
                values,
            )
        elif kind == "eval_sample":
            result = db.execute(
                """UPDATE lora_eval_samples SET file_sha256=?,file_size_bytes=?
                   WHERE id=? AND run_id=? AND image_relpath=? AND file_sha256 IS ? AND file_size_bytes IS ?
                   AND generated_image_id=? AND status='succeeded'""",
                values,
            )
        elif kind == "preference_candidate":
            if not db.execute(
                "SELECT 1 FROM preference_candidates WHERE id=? AND group_id=? AND generated_image_id=?",
                (item_id, source.owner_id, source.generated_image_id),
            ).fetchone():
                return False
        else:
            raise ValueError("Only generated samples have mutable image metadata")
        if kind in ("train_sample", "eval_sample") and not result.rowcount:
            return False
        updated = db.execute(
            """UPDATE generated_images SET file_state='available',content_image_id=?,
                file_sha256=?,file_size_bytes=?,file_width=?,file_height=?
            WHERE id=? AND file_state IN ('unverified','available','missing')
              AND file_sha256 IS ? AND file_size_bytes IS ?
              AND (content_image_id IS NULL OR content_image_id IN (SELECT id FROM images WHERE file_sha256=?))""",
            (register_image(db, info), digest, size, *dimensions, source.generated_image_id, source.digest, source.size,
             digest),
        )
        if not updated.rowcount:
            db.rollback()
            return False
        return True
