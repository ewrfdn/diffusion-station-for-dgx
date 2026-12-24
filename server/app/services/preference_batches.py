"""One durable model_review task per batch, with immutable inputs and a mutable per-prompt summary."""

import hashlib
import json
import secrets
from collections import Counter
from uuid import uuid4

from ..llm.prompts.preference_review import build_prompt
from ..schemas.captions import caption_task_status
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import preference_annotations as annotations
from . import preference_groups as groups

BATCH = "task_type='model_review' AND json_extract(params_json,'$.batch')=1"
IN_GROUP = BATCH + " AND json_extract(params_json,'$.group_id')=?"
ACTIVE_ERROR = "该素材组已有批量评审任务，请等待结束或取消任务"
ITEM_STATES = ("pending", "running", "succeeded", "failed", "skipped", "unknown")


def dump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def model_identity(model):
    # A key rotation is fine, silently sending the rest of a batch to a different endpoint is not.
    return digest([model.protocol, model.base_url, model.endpoint, model.model_key])


def _reviewed(db, group_id, body, prompt):
    human, model, unknown = set(), set(), set()
    prefix = prompt.template_sha256
    for row in db.execute(
        """SELECT prompt_item_id,actor_type,validate_json FROM preference_annotations
           WHERE group_id=? AND kind=? AND rubric_version='v1' AND role='vote'""",
        (group_id, body.kind),
    ):
        if row["actor_type"] == "human":
            human.add(row["prompt_item_id"])
        elif row["actor_type"] == "model" and body.skip_annotated:
            context = json.loads(row["validate_json"]).get("judge_context", {})
            if (
                context.get("model_id") == body.model_id
                and context.get("template_id") == body.template_id
                and context.get("template_sha256") == prefix
            ):
                model.add(row["prompt_item_id"])
    if body.skip_annotated:
        # Starting a fresh batch after an interruption should not bypass the
        # explicit acknowledgement required by the retry action.
        for row in db.execute(
            f"""SELECT params_json,summary_json FROM tasks WHERE {IN_GROUP}
                AND json_extract(summary_json,'$.unknown')>0
                AND json_extract(params_json,'$.model_id')=?
                AND json_extract(params_json,'$.template_id') IS ?
                AND json_extract(params_json,'$.kind')=?
                AND json_extract(params_json,'$.snapshot.template_sha256')=?""",
            (group_id, body.model_id, body.template_id, body.kind, prefix),
        ):
            items, states = (
                json.loads(row["params_json"])["items"],
                json.loads(row["summary_json"])["items"],
            )
            unknown.update(
                item["prompt_item_id"]
                for item, state in zip(items, states, strict=True)
                if state["status"] == "unknown"
            )
    return human, model, unknown


def _plan(db, group_id, body, model):
    if groups.active_review(db, group_id):
        raise ServiceError(409, ACTIVE_ERROR)
    states = groups.progress(db, group_id)
    if not states:
        raise ServiceError(404, "找不到素材组")
    all_ids = {s["prompt_item_id"] for s in states}
    selection = (
        set(body.prompt_item_ids) if body.prompt_item_ids is not None else all_ids
    )
    drafts = set(body.exclude_prompt_item_ids)
    if (
        (selection | drafts) - all_ids
        or (body.prompt_item_ids and len(selection) != len(body.prompt_item_ids))
        or len(drafts) != len(body.exclude_prompt_item_ids)
    ):
        raise ServiceError(422, "提示词条目重复或不属于该素材组")
    template = annotations.load_template(db, body.template_id)
    prompt = build_prompt(
        body.kind, count=states[0]["images_per_prompt"], prompt="", template=template,
    )
    human, reviewed, unknown = _reviewed(db, group_id, body, prompt)
    candidates = {}
    for row in db.execute(
        """SELECT prompt_item_id,id FROM preference_candidates WHERE group_id=? ORDER BY prompt_item_id,ordinal""",
        (group_id,),
    ):
        candidates.setdefault(row["prompt_item_id"], []).append(row["id"])
    items, results = [], []
    image_count = 0
    decision = "annotated" if body.kind == "pairwise" else "rewards_annotated"
    for state in states:
        pid = state["prompt_item_id"]
        if pid not in selection:
            continue
        reason = None
        if pid in drafts:
            reason = "draft"
        elif state[decision] or pid in human:
            reason = "human"
        elif pid in reviewed:
            reason = "model"
        elif pid in unknown:
            reason = "unknown"
        elif state["available_count"] != state["images_per_prompt"]:
            reason = "unavailable"
        elif (
            body.kind == "pairwise"
            and state["distinct_count"] != state["images_per_prompt"]
        ):
            reason = "duplicate"
        order = [] if reason else candidates[pid]
        image_count += len(order)
        items.append(
            {
                "prompt_item_id": pid,
                "prompt_index": state["prompt_index"],
                "expected_revision": state["revision"],
                "display_order": order,
            }
        )
        results.append(
            {
                "status": "skipped" if reason else "pending",
                "reason": reason,
                "attempts": 0,
                "call_ids": [],
            }
        )

    label = db.execute(
        """SELECT p.name, m.name FROM llm_models m JOIN llm_providers p ON p.id=m.provider_id WHERE m.id=?""",
        (body.model_id,),
    ).fetchone()
    model_name = (
        f"{label[0]} · {label[1] or model.model_key}" if label else model.model_key
    )
    params = dict(
        batch=True,
        group_id=group_id,
        rubric_version="v1",
        model_name=model_name,
        model_key=model.model_key,
        model_identity=model_identity(model),
        snapshot={**prompt.metadata(), "instructions": prompt.instructions},
        items=items,
        **body.model_dump(
            include={"model_id", "template_id", "kind", "concurrency", "skip_annotated"}
        ),
    )
    summary = {"items": results}
    summarize(summary)
    # Invalidate a second submission even if every provider call failed without producing a vote.
    previous = db.execute(
        f"SELECT id FROM tasks WHERE {IN_GROUP} ORDER BY rowid DESC LIMIT 1",
        (group_id,),
    ).fetchone()
    preview = {
        "preview_token": digest([params, summary, previous[0] if previous else None]),
        "total": len(items),
        "eligible": summary["pending"],
        "skipped": summary["skipped"],
        "image_count": image_count,
        "skip_reasons": summary["skip_reasons"],
        "model_name": model_name,
        "template_name": prompt.template_name,
    }
    return preview, params, summary


def summarize(summary):
    counts = Counter(item["status"] for item in summary["items"])
    summary.update({key: counts[key] for key in ITEM_STATES})
    summary["total"] = len(summary["items"])
    summary["skip_reasons"] = dict(
        Counter(
            item["reason"] for item in summary["items"] if item["status"] == "skipped"
        )
    )


def preview(training, group_id, body, providers):
    model = providers.resolve(body.model_id)
    with training._connect() as db:
        db.execute("BEGIN")
        return _plan(db, group_id, body, model)[0]


def _public(db, row):
    params, summary = json.loads(row["params_json"]), json.loads(row["summary_json"])
    status = caption_task_status(row["status"], row["pause_requested"])
    calls = db.execute(
        """SELECT count(*) AS call_count,
                  CASE WHEN count(*)=count(coalesce(total_tokens,input_tokens+output_tokens))
                       THEN sum(coalesce(total_tokens,input_tokens+output_tokens)) END AS total_tokens
           FROM llm_calls WHERE task_id=?""",
        (row["id"],),
    ).fetchone()
    return {
        **{k: row[k] for k in ("id", "created_at", "started_at", "finished_at")},
        **{
            k: params[k]
            for k in (
                "group_id",
                "model_id",
                "model_name",
                "template_id",
                "kind",
                "concurrency",
                "skip_annotated",
            )
        },
        "template_name": params["snapshot"]["template_name"],
        **summary,
        **dict(calls),
        "status": "cancelled" if summary.get("cancelled") else status,
        "items": [
            dict(
                progress,
                prompt_item_id=item["prompt_item_id"],
                prompt_index=item["prompt_index"],
            )
            for item, progress in zip(params["items"], summary["items"], strict=True)
        ],
    }


def list_tasks(training, group_id):
    with training._connect() as db:
        db.execute("BEGIN")
        if not db.execute(
            "SELECT 1 FROM preference_groups WHERE id=?", (group_id,)
        ).fetchone():
            raise ServiceError(404, "找不到素材组")
        rows = db.execute(
            f"SELECT * FROM tasks WHERE {IN_GROUP} ORDER BY rowid DESC", (group_id,)
        )
        return {"items": [_public(db, row) for row in rows]}


def get_row(db, task_id, group_id=None):
    row = db.execute(
        f"SELECT * FROM tasks WHERE id=? AND {BATCH}", (task_id,)
    ).fetchone()
    if not row or (
        group_id is not None and json.loads(row["params_json"])["group_id"] != group_id
    ):
        raise ServiceError(404, "找不到批量评审任务")
    return row


def create(training, group_id, body, providers):
    model = providers.resolve(body.model_id)
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        plan, params, summary = _plan(db, group_id, body, model)
        if plan["preview_token"] != body.preview_token:
            raise ServiceError(409, "评审范围、模型或模板已变化，请重新预览")
        if not plan["eligible"]:
            raise ServiceError(409, "没有可评审的提示词")
        random = secrets.SystemRandom()
        for item in params["items"]:
            random.shuffle(item["display_order"])
        task_id = str(uuid4())
        source = f"preference://{group_id}/batch"
        db.execute(
            """INSERT INTO tasks(id,task_type,status,input_dir,output_dir,params_json,summary_json,created_at,created_by)
               VALUES (?,'model_review','pending',?,?,?,?,?,'admin')""",
            (task_id, source, source, dump(params), dump(summary), utc_now_iso()),
        )
        return _public(db, get_row(db, task_id))


def settle(db, task_id, summary, *, pause):
    """Only transition out of running once all concurrent calls have committed."""
    summarize(summary)
    if summary["running"]:
        status = "running"
    elif summary["pending"]:
        status = "pending" if pause else "running"
    else:
        status = "failed" if summary["failed"] or summary["unknown"] else "succeeded"
        pause = False
    db.execute(
        "UPDATE tasks SET summary_json=?,status=?,pause_requested=?,finished_at=? WHERE id=?",
        (
            dump(summary),
            status,
            int(pause),
            utc_now_iso() if status in ("succeeded", "failed") else None,
            task_id,
        ),
    )


def control(training, group_id, task_id, action, *, retry_unknown=False):
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = get_row(db, task_id, group_id)
        summary = json.loads(row["summary_json"])
        status = caption_task_status(row["status"], row["pause_requested"])
        if action == "pause" and status in ("running", "pending"):
            settle(db, task_id, summary, pause=True)
        elif action == "resume" and status == "paused":
            db.execute("UPDATE tasks SET pause_requested=0 WHERE id=?", (task_id,))
        elif action == "cancel" and status in ("paused", "pending"):
            summary["cancelled"] = True
            db.execute(
                "UPDATE tasks SET status='failed',pause_requested=0,summary_json=?,finished_at=? WHERE id=?",
                (dump(summary), utc_now_iso(), task_id),
            )
        elif action == "retry" and status == "failed" and not summary.get("cancelled"):
            if groups.active_review(db, group_id):
                raise ServiceError(409, ACTIVE_ERROR)
            for item in summary["items"]:
                if item["status"] == "failed" or (
                    retry_unknown and item["status"] == "unknown"
                ):
                    item.update(status="pending", error=None)
            if not any(item["status"] == "pending" for item in summary["items"]):
                raise ServiceError(409, "没有可重试的失败项，请先确认结果未知的请求")
            summarize(summary)
            db.execute(
                "UPDATE tasks SET status='pending',finished_at=NULL,summary_json=? WHERE id=?",
                (dump(summary), task_id),
            )
        else:
            raise ServiceError(409, "批量评审任务状态已变化，请刷新后重试")
        return _public(db, get_row(db, task_id))


def recover(training):
    """Never automatically replay an interrupted request that may already have incurred a charge."""
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        for row in db.execute(
            f"SELECT * FROM tasks WHERE status='running' AND {BATCH}"
        ).fetchall():
            summary = json.loads(row["summary_json"])
            for item in summary["items"]:
                if item["status"] == "running":
                    item.update(
                        status="unknown",
                        error="服务曾中断，无法确认供应商是否已完成请求",
                    )
            settle(db, row["id"], summary, pause=True)
