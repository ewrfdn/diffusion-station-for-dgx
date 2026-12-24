"""Resolve absolute scores without writing a ranking or changing the annotation log."""

import json


def _valid(value, maximum=100):
    return type(value) in (int, float) and 0 <= value <= maximum


def _scores(value):
    # Historical detail-first votes already have per-image totals, including
    # those made before absolute scores became the only model output.
    details = value.get("judge_context", {}).get("breakdown", [])
    by_id = {item["candidate_id"]: item for item in details}
    entries = value.get("scores", details)
    for item in entries:
        cid = item["candidate_id"]
        detail = by_id.get(cid, {})
        score = detail.get("score", detail.get("total", item.get("score")))
        if score is None and _valid(item.get("reward"), 1):
            score = round(item["reward"] * 100, 12)
        if not _valid(score):
            continue
        components = detail.get("components") or item.get("components") or {}
        if "detail" in detail:
            components = {"细节": detail["detail"], "提示词遵循": detail.get("adherence")}
        yield cid, {
            "score": score, "components": components,
            "evidence": detail.get("evidence", value.get("evidence")),
        }


def effective_scores(db, group_id, prompt_item_id=None):
    """Latest usable model score per candidate, overlaid with explicit human edits."""
    where = "" if prompt_item_id is None else " AND prompt_item_id=?"
    args = (group_id,) if prompt_item_id is None else (group_id, prompt_item_id)
    rows = db.execute(
        """SELECT id,prompt_item_id,revision,actor_type,kind,validate_json FROM preference_annotations
           WHERE group_id=? AND rubric_version='v1' AND actor_type IN ('human','model')
             AND (kind='rewards' OR actor_type='model')""" + where + " ORDER BY prompt_item_id,revision",
        args,
    )
    scores, overrides = {}, {}
    for aid, pid, revision, source, kind, raw in rows:
        value = json.loads(raw)
        if source == "human" and value["decision"] == "withdrawn":
            overrides.pop(pid, None)
            continue
        if kind == "rewards" and value["decision"] != "scored":
            continue
        target = overrides if source == "human" else scores
        for cid, info in _scores(value):
            target.setdefault(pid, {})[cid] = {
                **info, "source": source, "annotation_id": aid, "revision": revision,
            }
    for pid, edits in overrides.items():
        scores.setdefault(pid, {}).update(edits)
    return scores
