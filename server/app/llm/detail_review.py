"""Validate online detail-first DPO observations and enforce the score gates on the server."""

import json

from ..utils.errors import ServiceError

PROFILE = "detail-first-v1"
WEIGHTS = (20, 15, 15, 10)


def _text(value, limit=200):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Expected a short, nonempty string")
    value.encode("utf-8")
    return value.strip()


def _integer(value, high):
    if type(value) is not int or not 0 <= value <= high:
        raise ValueError(f"Expected an integer in [0, {high}]")
    return value


def _score(item, index, count):
    if not isinstance(item, dict) or set(item) - {"i", "fatal", "errors", "match", "evidence"}:
        raise ValueError("Unexpected candidate fields")
    if _integer(item.get("i"), 32) != index or type(item.get("fatal")) is not bool:
        raise ValueError("Expected ordered candidate numbers and a fatal flag")
    row = {
        "i": index, "fatal": item["fatal"], "detail": 0, "adherence": None, "total": 0,
        "evidence": _text(item.get("evidence")),
    }
    if row["fatal"]:
        return row

    errors = item.get("errors")
    if not isinstance(errors, list) or len(errors) != len(WEIGHTS):
        raise ValueError("Expected four loss percentages")
    possible = retained = 0
    for weight, loss in zip(WEIGHTS, errors):
        if loss is not None:
            possible += weight
            retained += weight * (100 - _integer(loss, 100))
    if not possible:
        raise ValueError("All components are unobservable, use skip")
    detail = 60 * retained // (100 * possible)
    row.update(errors=errors, detail=detail, total=detail)
    if detail < 30:
        return row

    match = item.get("match")
    if not count or not isinstance(match, list) or len(match) != count:
        raise ValueError("Missing one match per shared requirement for a qualifying image")
    points = sum(_integer(value, 2) for value in match)
    adherence = (40 * points + count) // (2 * count)
    row.update(match=match, adherence=adherence, total=detail + adherence)
    return row


def evaluate(data, count, kind):
    """All returned indices are one-based and relative to the supplied images."""
    if not isinstance(data, dict) or kind not in ("pairwise", "rewards") or not 2 <= count <= 32:
        raise ValueError("Invalid group or review kind")
    if data.get("decision") == "skip" and set(data) == {"decision", "evidence"}:
        return {"decision": "skip", "evidence": _text(data["evidence"])}
    if set(data) != {"requirements", "items"}:
        raise ValueError("Expected requirements and items")
    requirements, items = data["requirements"], data["items"]
    if not isinstance(requirements, list) or len(requirements) > 12:
        raise ValueError("Expected up to twelve shared prompt requirements")
    criteria = [_text(value) for value in requirements]
    if len(set(criteria)) != len(criteria):
        raise ValueError("Duplicate prompt requirement")
    if not isinstance(items, list) or len(items) != count:
        raise ValueError("Candidate count mismatch")
    rows = [_score(item, i, len(criteria)) for i, item in enumerate(items, 1)]
    result = {"requirements": criteria, "breakdown": rows}
    if kind == "rewards":
        return dict(result, decision="scored", scores=[row["total"] / 100 for row in rows])

    ranks = [(row["total"], row["detail"]) for row in rows]
    best, worst = max(ranks), min(ranks)
    if best[1] < 30:
        return dict(result, decision="both_bad", evidence="全部候选的细节分均低于 30。")
    if best == worst:
        return dict(result, decision="tie", evidence="候选图的总分和细节分均相同。")
    if ranks.count(best) > 1 or ranks.count(worst) > 1:
        return dict(result, decision="unsure", evidence="优选或劣选仍有并列，请人工复核。")
    high, low = rows[ranks.index(best)], rows[ranks.index(worst)]
    evidence = f"优选 {high['total']} 分，{high['evidence']}。劣选 {low['total']} 分，{low['evidence']}。"
    return dict(result, decision="pair", chosen=high["i"], rejected=low["i"], evidence=evidence)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def parse(text, count, kind):
    return evaluate(json.loads(text, object_pairs_hook=_unique), count, kind)


def parse_vote(text, ids, kind):
    try:
        result = parse(text, len(ids), kind)
    except (ValueError, TypeError, RecursionError):
        raise ServiceError(502, "模型未返回有效的细节分项，请核对模型或重试") from None
    vote = {"version": 1, "decision": result["decision"]}
    if "evidence" in result:
        vote["evidence"] = result["evidence"]
    if result["decision"] == "skip":
        return vote, {}
    if result["decision"] == "pair":
        vote.update(chosen_id=ids[result["chosen"] - 1], rejected_id=ids[result["rejected"] - 1])
    elif result["decision"] == "scored":
        vote["scores"] = [
            {"candidate_id": cid, "reward": reward}
            for cid, reward in zip(ids, result["scores"], strict=True)
        ]
    for row in result["breakdown"]:
        row["candidate_id"] = ids[row.pop("i") - 1]
    return vote, {"breakdown": result["breakdown"], "requirements": result["requirements"]}
