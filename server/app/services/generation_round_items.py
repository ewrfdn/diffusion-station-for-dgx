"""Bind images to generation attempts and verify each result against its assignment."""

import json

from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import generated_images, train_validation_items


def pending_evaluation(db, run_id, attempt):
    items = db.execute(
        """
        SELECT g.id,g.retry_count,s.prompt_index FROM lora_eval_samples s
        JOIN generated_images g ON g.id=s.generated_image_id
        WHERE s.run_id=? AND s.status='pending' AND g.status='pending' AND g.retry_count=?
        UNION ALL
        SELECT g.id,g.retry_count,json_extract(g.params_json,'$.source.prompt_index')
            * json_extract(r.runtime_json,'$.images_per_prompt') + c.ordinal AS prompt_index
        FROM preference_groups p JOIN lora_eval_runs r ON r.id=p.run_id
        JOIN preference_candidates c ON c.group_id=p.id
        JOIN generated_images g ON g.id=c.generated_image_id
        WHERE p.run_id=? AND g.status='pending' AND g.retry_count=?
        ORDER BY prompt_index""",
        (run_id, attempt, run_id, attempt),
    ).fetchall()
    if not items:
        raise ServiceError(409, "没有可执行的评测图片")
    return items


def assign_evaluation(db, round_id, items):
    db.executemany(
        """
        INSERT INTO generation_round_items(round_id,generated_image_id,retry_count,prompt_index)
        VALUES (?,?,?,?)""",
        [(round_id, *i) for i in items],
    )


def assign_training(db, round_id, request, version):
    db.execute(
        """
        INSERT INTO generation_round_items(round_id,generated_image_id,retry_count,prompt_index)
        SELECT ?,g.id,g.retry_count,i.prompt_index FROM train_validation_items i
        JOIN generated_images g ON g.id=i.generated_image_id
        WHERE i.job_id=? AND i.step=? AND i.validation_version=? AND g.status='pending'
    """,
        (round_id, request.job_id, request.step, version),
    )


def cancel_pending(db, round_id):
    db.execute(
        """
        UPDATE generated_images SET status='cancelled',finished_at=?,error_detail='验证决策等待超时'
        WHERE status='pending' AND id IN (SELECT generated_image_id FROM generation_round_items WHERE round_id=?)
    """,
        (utc_now_iso(), round_id),
    )


def plan(db, round_id):
    rows = db.execute(
        """
        SELECT i.generated_image_id,i.retry_count,i.prompt_index,g.params_json
        FROM generation_round_items i JOIN generated_images g ON g.id=i.generated_image_id
        WHERE i.round_id=? ORDER BY i.prompt_index""",
        (round_id,),
    )
    images = [
        {
            "generated_image_id": r["generated_image_id"],
            "retry_count": r["retry_count"],
            "prompt_index": r["prompt_index"],
            "params": json.loads(r["params_json"]),
        }
        for r in rows
    ]
    if not images:
        raise ServiceError(409, "生成清单为空")
    return {"round_id": round_id, "images": images}


def result_target(db, result):
    """Validate both the dispatched attempt and the still-current business relationship."""
    row = db.execute(
        """
        SELECT g.*, r.step,r.train_job_id,r.eval_run_id,r.validation_version,
               CASE WHEN e.stage='paused' THEN 'paused' ELSE coalesce(j.status,e.status) END AS owner_status,
               coalesce(j.retry_count,e.retry_count) AS owner_attempt
        FROM generation_rounds r JOIN generation_round_items i ON i.round_id=r.id
        JOIN generated_images g ON g.id=i.generated_image_id AND g.retry_count=i.retry_count
        LEFT JOIN train_jobs j ON j.id=r.train_job_id
        LEFT JOIN lora_eval_runs e ON e.id=r.eval_run_id
        WHERE r.id=? AND r.action='generate' AND r.run_token=? AND coalesce(j.id,e.id)=?
          AND i.generated_image_id=? AND i.retry_count=? AND i.prompt_index=?
          AND ((g.origin='eval_sample' AND EXISTS (
            SELECT 1 FROM lora_eval_samples s WHERE s.run_id=e.id AND s.prompt_index=i.prompt_index
              AND s.generated_image_id=g.id))
           OR (g.origin='preference_candidate' AND e.type='batch' AND EXISTS (
            SELECT 1 FROM preference_candidates c JOIN preference_groups p ON p.id=c.group_id
            WHERE p.run_id=e.id AND c.generated_image_id=g.id
              AND i.prompt_index=json_extract(g.params_json,'$.source.prompt_index')
                  * json_extract(e.runtime_json,'$.images_per_prompt') + c.ordinal))
           OR (g.origin='train_sample' AND EXISTS (
            SELECT 1 FROM train_validation_items t WHERE t.job_id=j.id AND t.step=r.step
              AND t.validation_version=r.validation_version AND t.prompt_index=i.prompt_index
              AND t.generated_image_id=g.id)))
        """,
        (
            result.round_id,
            result.run_token,
            result.job_id,
            result.generated_image_id,
            result.retry_count,
            result.prompt_index,
        ),
    ).fetchone()
    if not row or result.run_token != f"{result.job_id}:r{row['owner_attempt']}":
        raise ServiceError(409, "生成轮次、任务或图片关联不匹配")
    if row["status"] in ("succeeded", "failed"):
        if (
            row["status"] != result.status
            or row["file_sha256"] != result.file_sha256
            or row["file_size_bytes"] != result.file_size_bytes
            or row["file_width"] != result.width
            or row["file_height"] != result.height
        ):
            raise ServiceError(409, "生成结果与已保存的记录冲突")
        return row, True
    if row["owner_status"] not in ("running", "queued") or row["status"] not in (
        "running",
        "pending",
    ):
        raise ServiceError(409, "该生成请求已结束")
    params = json.loads(row["params_json"])
    if result.status == "succeeded" and (params["width"], params["height"]) != (
        result.width,
        result.height,
    ):
        raise ServiceError(409, "生成尺寸与请求不一致")
    return row, False


def save_result(db, row, result, root, relpath):
    now = utc_now_iso()
    generated_images.record_result(db, result, relpath, now)
    db.execute("UPDATE generation_rounds SET confirmed=1 WHERE id=?", (result.round_id,))
    if row["origin"] == "preference_candidate":
        return []
    if row["eval_run_id"]:
        saved = db.execute(
            """
            UPDATE lora_eval_samples SET status=?,image_relpath=?,file_sha256=?,file_size_bytes=?,
                   error_detail=?,finished_at=?
            WHERE generated_image_id=? AND run_id=? AND status IN ('pending','running') RETURNING id""",
            (
                result.status,
                f"prompt_{result.prompt_index:02d}.png" if relpath else None,
                result.file_sha256,
                result.file_size_bytes,
                result.error_detail,
                now,
                result.generated_image_id,
                result.job_id,
            ),
        ).fetchone()
        if not saved:
            raise ServiceError(409, "评测图片不在当前清单")
        return [saved["id"]]
    return train_validation_items.publish_training(db, row, root) if relpath else []
