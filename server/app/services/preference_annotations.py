"""Append-only votes and decisions. Writers serialize per-prompt revision checks in SQLite."""

import hmac
import json
from uuid import uuid4

from ..schemas.preferences import ModelReviewRequest
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from .preference_candidates import annotation, presentation_id
from .preference_groups import progress


def check_request(db, group_id, body):
    """Check a committed replay before testing freshness or calling an external judge."""
    args = (group_id, body.prompt_item_id)
    row = db.execute(
        "SELECT * FROM preference_annotations WHERE group_id=? AND prompt_item_id=? AND request_id=?",
        (*args, body.request_id),
    ).fetchone()
    if row:
        saved = annotation(row)
        content = saved["validate_json"]
        if isinstance(body, ModelReviewRequest):
            same = (
                saved["actor_type"] == "model"
                and saved["role"] == "vote"
                and content.get("judge_context", {}).get("model_id") == body.model_id
            )
        else:
            same = (
                saved["actor_type"] == "human"
                and saved["role"] == body.role
                and content == body.validate_json.model_dump(exclude_none=True)
            )
        if (
            not same
            or saved["revision"] != body.expected_revision + 1
            or saved["kind"] != body.kind
            or saved["rubric_version"] != body.rubric_version
        ):
            raise ServiceError(409, "同一个请求 ID 已用于其他标注")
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


def append(training, group_id, body, *, model_vote=None, model_key=None):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        saved = check_request(db, group_id, body)
        if saved:
            return saved
        if isinstance(body, ModelReviewRequest):
            actor, ref, role, value = "model", model_key, "vote", model_vote
        else:
            ids = [
                row[0]
                for row in db.execute(
                    "SELECT id FROM preference_candidates WHERE group_id=? AND prompt_item_id=?",
                    (group_id, body.prompt_item_id),
                )
            ]
            _check_input(db, group_id, body, ids)
            actor, ref, role = "human", "operator", body.role
            value = body.validate_json.model_dump(exclude_none=True)
        row = db.execute(
            """INSERT INTO preference_annotations
               (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,rubric_version,
                validate_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) RETURNING *""",
            (
                "pa_" + uuid4().hex,
                group_id,
                body.prompt_item_id,
                body.request_id,
                body.expected_revision + 1,
                body.kind,
                role,
                actor,
                ref,
                body.rubric_version,
                json.dumps(value, ensure_ascii=False, allow_nan=False),
                utc_now_iso(),
            ),
        ).fetchone()
        return annotation(row)
