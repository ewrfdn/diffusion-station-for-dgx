"""Append-only votes and decisions. Writers serialize per-prompt revision checks in SQLite."""

import hmac
import json
from dataclasses import asdict
from uuid import uuid4

from ..llm.prompts.preference_review import TEMPLATE_VERSION
from ..schemas.preferences import ModelReviewRequest
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from .llm_calls import insert_call
from .preference_candidates import annotation, presentation_id
from .preference_groups import progress


def _replay(db, args, body):
    if isinstance(body, ModelReviewRequest):
        # Each commit consumes exactly one revision. A lost response can be
        # replayed without having to know the call ID before contacting the model.
        row = db.execute(
            """SELECT * FROM preference_annotations WHERE group_id=? AND prompt_item_id=?
               AND revision=? + 1 AND actor_type='model' AND role='vote'
               AND kind=? AND rubric_version=?
               AND json_type(validate_json,'$.judge_context.llm_call_id')='integer'""",
            (*args, body.expected_revision, body.kind, body.rubric_version),
        ).fetchone()
        if row:
            saved = annotation(row)
            context = saved["validate_json"]["judge_context"]
            if context.get("model_id") == body.model_id and context.get("template_version") == TEMPLATE_VERSION:
                return saved
        return None
    row = db.execute(
        "SELECT * FROM preference_annotations WHERE group_id=? AND prompt_item_id=? AND request_id=?",
        (*args, body.request_id),
    ).fetchone()
    if row:
        saved = annotation(row)
        if (
            saved["actor_type"] != "human"
            or saved["role"] != body.role
            or saved["validate_json"] != body.validate_json.model_dump(exclude_none=True)
            or saved["revision"] != body.expected_revision + 1
            or saved["kind"] != body.kind
            or saved["rubric_version"] != body.rubric_version
        ):
            raise ServiceError(409, "同一个请求 ID 已用于其他标注")
        return saved


def check_request(db, group_id, body):
    """Check a committed replay before testing freshness or calling an external judge."""
    args = (group_id, body.prompt_item_id)
    saved = _replay(db, args, body)
    if saved:
        return saved
    states = progress(db, *args)
    if not states:
        raise ServiceError(404, "找不到素材组或提示词")
    state = states[0]
    if state["revision"] != body.expected_revision:
        raise ServiceError(409, "这条提示词的标注已更新，请刷新后再提交")
    if (
        not isinstance(body, ModelReviewRequest)
        and body.validate_json.decision == "withdrawn"
    ):
        current = db.execute(
            """SELECT json_extract(validate_json,'$.decision') FROM preference_current_decisions
               WHERE group_id=? AND prompt_item_id=? AND kind=? AND rubric_version=?""",
            (*args, body.kind, body.rubric_version),
        ).fetchone()
        if not current or current[0] == "withdrawn":
            raise ServiceError(409, "没有可撤回的裁决")
    elif state["available_count"] != state["images_per_prompt"]:
        raise ServiceError(409, "该提示词尚有图片未生成或不可用")
    elif (
        body.kind == "pairwise"
        and state["distinct_count"] != state["images_per_prompt"]
    ):
        raise ServiceError(409, "该提示词存在重复图片，无法比较胜负")
    return None


def prepare(training, group_id, body):
    with training._connect() as db:
        db.execute("BEGIN")
        saved = check_request(db, group_id, body)
        if saved:
            return saved, None, []
        args = (group_id, body.prompt_item_id)
        prompt = db.execute(
            "SELECT prompt_text FROM preference_group_prompts WHERE group_id=? AND prompt_item_id=?",
            args,
        ).fetchone()[0]
        ids = [
            row[0]
            for row in db.execute(
                "SELECT id FROM preference_candidates WHERE group_id=? AND prompt_item_id=? ORDER BY ordinal",
                args,
            )
        ]
        return None, prompt, ids


def _check_input(db, group_id, body, ids):
    value = body.validate_json
    if value.decision == "pair" and (
        value.chosen_id not in ids or value.rejected_id not in ids
    ):
        raise ServiceError(422, "胜负图片必须属于该组的同一条提示词")
    if value.scores and sorted(s.candidate_id for s in value.scores) != sorted(ids):
        raise ServiceError(422, "每张候选图必须有且只有一个分数")
    if value.display_order:
        if sorted(value.display_order) != sorted(ids):
            raise ServiceError(422, "展示顺序与候选图不符")
        expected = presentation_id(
            group_id, body.prompt_item_id, body.expected_revision, value.display_order
        )
        if not value.presentation_id or not hmac.compare_digest(
            expected, value.presentation_id
        ):
            raise ServiceError(409, "盲评凭证或展示顺序已失效，请重新加载")
    if value.based_on_ids:
        count = db.execute(
            """SELECT count(*) FROM preference_annotations WHERE group_id=? AND prompt_item_id=?
               AND kind=? AND rubric_version=? AND role='vote' AND id IN (SELECT value FROM json_each(?))""",
            (
                group_id,
                body.prompt_item_id,
                body.kind,
                body.rubric_version,
                json.dumps(value.based_on_ids),
            ),
        ).fetchone()[0]
        if count != len(value.based_on_ids):
            raise ServiceError(422, "仅可引用该组同词、同规则且不重复的原票")


def _insert(db, group_id, body, *, actor, ref, role, value, request_id=None):
    row = db.execute(
        """INSERT INTO preference_annotations
           (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,rubric_version,
            validate_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) RETURNING *""",
        (
            "pa_" + uuid4().hex, group_id, body.prompt_item_id, request_id, body.expected_revision + 1,
            body.kind, role, actor, ref, body.rubric_version,
            json.dumps(value, ensure_ascii=False, allow_nan=False), utc_now_iso(),
        ),
    ).fetchone()
    return annotation(row)


def append(training, group_id, body):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        saved = check_request(db, group_id, body)
        if saved:
            return saved
        ids = [
            row[0]
            for row in db.execute(
                "SELECT id FROM preference_candidates WHERE group_id=? AND prompt_item_id=?",
                (group_id, body.prompt_item_id),
            )
        ]
        _check_input(db, group_id, body, ids)
        return _insert(
            db, group_id, body, actor="human", ref="operator", role=body.role,
            value=body.validate_json.model_dump(exclude_none=True), request_id=body.request_id,
        )


def record_model_review(training, group_id, body, model_key, result, vote):
    """Commit the completed synchronous task, call receipt and optional vote together."""
    task_id = str(uuid4())
    source = f"preference://{group_id}/{body.prompt_item_id}"
    params = {
        **body.model_dump(), "group_id": group_id,
        "snapshot": {"template_name": f"DPO · {TEMPLATE_VERSION}", "template_sha256": result.prefix_hash},
    }
    conflict = saved = None
    with training._database() as database, database.atomic("IMMEDIATE"):
        db = database.connection()
        if not db.execute("SELECT 1 FROM preference_groups WHERE id=?", (group_id,)).fetchone():
            raise ServiceError(404, "找不到素材组")
        if vote is not None:
            try:
                saved = check_request(db, group_id, body)
            except ServiceError as exc:
                # Keep usage for the actual call, even if a human reviewed the prompt in the meantime.
                conflict = exc
        db.execute(
            """INSERT INTO tasks (id,task_type,status,input_dir,output_dir,params_json,
               created_at,started_at,finished_at,created_by)
               VALUES (?,'model_review',?,?,?,?,?,?,?,'admin')""",
            (task_id, "failed" if conflict else result.status, source, source,
             json.dumps(params, ensure_ascii=False), result.started_at, result.started_at, result.finished_at),
        )
        call_id = insert_call(
            database, task_id=task_id, item_id=None, template_id=None, model_id=body.model_id,
            model_key=model_key, attempt=result.attempt, status=result.status,
            http_status=result.http_status, error=result.error, prefix_hash=result.prefix_hash,
            caption=None, **asdict(result.usage), usage_json=result.raw_usage, latency_ms=result.latency_ms,
            started_at=result.started_at, finished_at=result.finished_at,
        )
        if vote is not None and not conflict:
            if saved:
                return saved
            vote["judge_context"].update(task_id=task_id, llm_call_id=call_id)
            return _insert(db, group_id, body, actor="model", ref=model_key, role="vote", value=vote)
    if conflict:
        raise conflict
