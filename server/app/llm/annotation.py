"""Validate one model annotation before counting or storing a successful call."""

import json
import math
from typing import Any

from jsonschema import Draft202012Validator

from ..schemas.captions import GRADE_RANGES
from ..schemas.llm import CaptionAnnotation
from ..utils.errors import ServiceError


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ServiceError(502, "标注 JSON 包含重复字段")
    return result


def _finite_number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _check_scores(row: dict[str, Any]) -> None:
    """Apply the cross-field rules from annotate-anime-style/scripts/check.py."""
    scores = row["scores"]
    fatal = row["fatal_defect"]
    if all(value is None for value in scores.values()):
        if any(row[key] is not None for key in ("caption", "fatal_defect", "total_score", "grade")):
            raise ServiceError(502, "无法读图时正文、硬伤判定、总分和等级必须为 null")
        if row["decision"] != "复核":
            raise ServiceError(502, "无法读图时标注去向必须为复核")
        return

    if any(type(value) is not int for value in scores.values()) or fatal is None:
        raise ServiceError(502, "可读图片必须有六项整数评分和明确的硬伤判定")
    if row["caption"] is None and not fatal:
        raise ServiceError(502, "可读图片的 caption 为 null 时 fatal_defect 必须为 true")

    weighted = 15 * (scores["clarity"] + scores["structure"] + scores["composition"] + scores["information"])
    weighted += 20 * (scores["cleanliness"] + scores["style"])
    total = 0 if fatal else (weighted + 2) // 4
    if type(row["total_score"]) is not int or row["total_score"] != total:
        raise ServiceError(502, f"标注总分与硬伤判定或六项评分不符，total_score 应为 {total}")
    if total not in GRADE_RANGES.get(row["grade"], ()):
        raise ServiceError(502, "标注等级 grade 与总分不符")
    decision = "保留" if total >= 80 else "复核" if total >= 50 else "排除"
    if row["decision"] != decision:
        raise ServiceError(502, f"标注去向与总分不符，decision 应为{decision}")


def load_annotation(text: str) -> dict[str, Any]:
    try:
        row = json.loads(text, object_pairs_hook=_unique_keys, parse_float=_finite_number, parse_constant=_finite_number)
    except (ValueError, RecursionError):
        raise ServiceError(502, "标注结果必须是单个合法 JSON 对象") from None
    if not isinstance(row, dict):
        raise ServiceError(502, "标注结果必须是单个合法 JSON 对象")
    return row


def validate_annotation(row: dict[str, Any], schema: dict[str, Any]) -> None:
    error = next(Draft202012Validator(schema).iter_errors(row), None)
    if error is not None:
        if error.validator == "required":
            missing = ", ".join(f"{error.json_path}.{key}" for key in error.validator_value if key not in error.instance)
            raise ServiceError(502, f"标注缺少必填字段 {missing}")
        raise ServiceError(502, f"标注结果不符合 JSON Schema，{error.json_path} 未通过 {error.validator} 校验")

    for key in ("caption", "reason"):
        value = row[key]
        if value is None:
            continue
        if not value.strip():
            raise ServiceError(502, f"标注字段 {key} 不能为空白")
        # json.loads accepts escaped, unpaired surrogates that SQLite cannot store.
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ServiceError(502, f"标注字段 {key} 包含无效 Unicode 字符") from None
    _check_scores(row)


def parse_annotation(text: str, schema: dict[str, Any]) -> CaptionAnnotation:
    row = load_annotation(text)
    validate_annotation(row, schema)
    caption = row.pop("caption")
    return CaptionAnnotation(caption=caption, attribute=row)
