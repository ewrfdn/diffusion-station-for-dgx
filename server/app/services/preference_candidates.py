"""Candidate listing and presentation order for a single blind review."""

import hashlib
import hmac
import json
import secrets
from pathlib import Path

from ..schemas.image_cache import ImageSource
from ..utils.errors import ServiceError
from .preference_groups import progress
from .preference_scores import effective_scores

_PRESENTATION_KEY = secrets.token_bytes(32)


def candidate_source(training, item_id: str) -> ImageSource | None:
    with training._connect() as db:
        row = db.execute(
            """SELECT c.group_id,c.generated_image_id,g.file_state,g.file_size_bytes,g.file_sha256
               FROM preference_candidates c JOIN generated_images g ON g.id=c.generated_image_id
               WHERE c.id=? AND g.status='succeeded' AND g.file_state IN ('available','missing')
                 AND g.file_relpath='generated/'||g.id||'/image.png'""",
            (item_id,),
        ).fetchone()
    if row is None:
        return None
    return ImageSource(
        Path("image.png"),
        row["file_sha256"],
        row["group_id"],
        row["file_size_bytes"],
        generated_image_id=row["generated_image_id"],
        archived=True,
        available=row["file_state"] == "available",
    )


def presentation_id(group_id, item_id, revision, order):
    data = json.dumps(
        [group_id, item_id, revision, order], separators=(",", ":")
    ).encode()
    return hmac.new(_PRESENTATION_KEY, data, hashlib.sha256).hexdigest()


def annotation(row):
    value = json.loads(row["validate_json"])
    record = {**row, "validate_json": value}
    if row["actor_type"] == "model":
        # Historical model votes predate call logging. Never infer a call ID
        # from their old client-supplied request IDs.
        record.pop("request_id", None)
        record["llm_call_id"] = value.get("judge_context", {}).get("llm_call_id")
    return record


def list_candidates(training, group_id, prompt_item_id=None, blind=False):
    if blind and not prompt_item_id:
        raise ServiceError(422, "盲评需要指定一条提示词")
    args = (group_id,) if prompt_item_id is None else (group_id, prompt_item_id)
    where = "group_id=?" + (
        " AND prompt_item_id=?" if prompt_item_id is not None else ""
    )
    with training._connect() as db:
        db.execute("BEGIN")
        scores = {} if blind else effective_scores(db, group_id, prompt_item_id)
        states = progress(db, group_id, prompt_item_id, scores=scores)
        if not states:
            raise ServiceError(404, "找不到素材组或提示词")
        items = [
            dict(row)
            for row in db.execute(
                f"""SELECT c.*,g.status,g.file_state,g.file_sha256,g.error_detail,g.file_width AS width,
                       g.file_height AS height,json_extract(g.params_json,'$.seed') AS seed_text
                FROM preference_candidates c JOIN generated_images g ON g.id=c.generated_image_id
                WHERE {where} ORDER BY json_extract(g.params_json,'$.source.prompt_index'),c.ordinal""",
                args,
            )
        ]
        revision = states[0]["revision"] if prompt_item_id is not None else None
        token = None
        history = []
        if blind:
            secrets.SystemRandom().shuffle(items)
            token = presentation_id(
                group_id, prompt_item_id, revision, [i["id"] for i in items]
            )
            for item in items:
                for key in (
                    "seed_text",
                    "ordinal",
                    "file_sha256",
                    "generated_image_id",
                    "error_detail",
                ):
                    item.pop(key)
            states[0].pop("score_count")
            states[0].pop("decision")
            states[0].pop("annotated")
            states[0].pop("rewards_annotated")
            states[0].pop("rewards_decision")
        else:
            for item in items:
                value = scores.get(item["prompt_item_id"], {}).get(item["id"], {})
                item.update(
                    score=value.get("score"), score_source=value.get("source"),
                    score_evidence=value.get("evidence"), score_components=value.get("components", {}),
                )
            history = [
                annotation(row)
                for row in db.execute(
                    f"SELECT * FROM preference_annotations WHERE {where} ORDER BY prompt_item_id,revision DESC",
                    args,
                )
            ]
    return {
        "items": items,
        "annotations": history,
        "revision": revision,
        "progress": states,
        "presentation_id": token,
    }
