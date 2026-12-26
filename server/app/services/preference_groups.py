"""Freeze creation inputs once, and read live generation and annotation progress separately."""

import json

from ..utils.errors import ServiceError
from ..utils.ids import make_id
from .preference_scores import effective_scores


def create(db, run, body, prompts):
    group_id = make_id("pg")
    snapshot = {
        "version": 1,
        "request": body.model_dump(mode="json"),
        "run": run,
        "prompts": prompts,
    }
    db.execute(
        """INSERT INTO preference_groups(id,run_id,group_type,item_count,val_prompt_set_id,params_json,created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (
            group_id,
            run["id"],
            body.group_type,
            len(prompts) * body.images_per_prompt,
            run["val_prompt_set_id"],
            json.dumps(
                snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            run["created_at"],
        ),
    )
    return group_id


def progress(db, group_id, prompt_item_id=None, *, scores=None):
    if scores is None:
        scores = effective_scores(db, group_id, prompt_item_id)
    where = "t.group_id=?" + (
        " AND t.prompt_item_id=?" if prompt_item_id is not None else ""
    )
    args = (group_id, prompt_item_id) if prompt_item_id is not None else (group_id,)
    repairs = {}
    for pid, cid in db.execute(
        "SELECT prompt_item_id,id FROM preference_repairs WHERE group_id=?" +
        (" AND prompt_item_id=?" if prompt_item_id is not None else ""), args,
    ):
        repairs.setdefault(pid, set()).add(cid)
    rows = db.execute(
        f"""SELECT t.*,
               (SELECT coalesce(max(revision),0) FROM preference_annotations a
                WHERE a.group_id=t.group_id AND a.prompt_item_id=t.prompt_item_id) AS revision,
               json_extract(d.validate_json,'$.decision') AS decision,
               json_extract(r.validate_json,'$.decision') AS rewards_decision
            FROM preference_group_progress t
            LEFT JOIN preference_current_decisions d ON d.group_id=t.group_id AND d.prompt_item_id=t.prompt_item_id
              AND d.kind='pairwise' AND d.rubric_version='v1'
            LEFT JOIN preference_current_decisions r ON r.group_id=t.group_id AND r.prompt_item_id=t.prompt_item_id
              AND r.kind='rewards' AND r.rubric_version='v1'
            WHERE {where} ORDER BY t.prompt_index""",
        args,
    )
    result = []
    for row in rows:
        pid = row["prompt_item_id"]
        extra = repairs.get(pid, set())
        original_count = len(scores.get(pid, {}).keys() - extra)
        result.append({
            **row,
            "annotated": row["decision"] not in (None, "withdrawn"),
            "score_count": original_count,
            "repair_count": len(extra),
            "rewards_annotated": original_count == row["images_per_prompt"],
        })
    return result


def active_review(db, group_id):
    # The training repository may also be used without the workbench task tables.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks'").fetchone():
        return None
    row = db.execute(
        """SELECT id FROM tasks WHERE task_type='model_review' AND status IN ('pending','running')
           AND json_extract(params_json,'$.batch')=1 AND json_extract(params_json,'$.group_id')=?""",
        (group_id,),
    ).fetchone()
    return row[0] if row else None


def detail(db, group_id):
    from .preference_versions import pair_stats

    row = db.execute(
        "SELECT * FROM preference_groups WHERE id=?", (group_id,)
    ).fetchone()
    if not row:
        raise ServiceError(404, "找不到素材组")
    group = dict(row)
    group["params"] = json.loads(group.pop("params_json"))
    scores = effective_scores(db, group_id)
    group["progress"] = progress(db, group_id, scores=scores)
    group.update(pair_stats(db, group_id, scores))
    group["active_review_task_id"] = active_review(db, group_id)
    group["annotation_count"] = sum(p["revision"] for p in group["progress"])
    return group


def get_group(training, group_id):
    with training._connect() as db:
        db.execute("BEGIN")
        return detail(db, group_id)


def list_groups(training, val_prompt_set_id, offset, limit):
    from .preference_versions import pair_stats

    where = " WHERE p.val_prompt_set_id=?" if val_prompt_set_id else ""
    args = (val_prompt_set_id,) if val_prompt_set_id else ()
    with training._connect() as db:
        db.execute("BEGIN")
        total = db.execute(
            "SELECT count(*) FROM preference_groups p" + where, args
        ).fetchone()[0]
        items = db.execute(
            """SELECT p.id,p.run_id,p.group_type,p.item_count,p.val_prompt_set_id,p.created_at,
                      CASE WHEN r.stage IN ('pausing','paused') THEN r.stage ELSE r.status END AS status,
                      r.set_name,r.lora_weight,r.lora_sha256,
                      json_extract(r.runtime_json,'$.model_id') AS model_id,
                      json_extract(r.runtime_json,'$.model_revision_sha256') AS model_revision_sha256,
                      json_extract(r.asset_snapshot_json,'$.name') AS lora_name,
                      json_extract(r.runtime_json,'$.images_per_prompt') AS images_per_prompt,
                      json_extract(r.runtime_json,'$.seed_mode') AS seed_mode,
                      json_extract(r.runtime_json,'$.seed') AS seed,
                      (SELECT count(*) FROM preference_annotations WHERE group_id=p.id) AS annotation_count
               FROM preference_groups p JOIN lora_eval_runs r ON r.id=p.run_id"""
            + where
            + " ORDER BY p.created_at DESC,p.id DESC LIMIT ? OFFSET ?",
            (*args, limit, offset),
        )
        return {"items": [{**i, **pair_stats(db, i["id"])} for i in items], "total": total}
