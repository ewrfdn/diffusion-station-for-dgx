import json
from pathlib import Path

from ..schemas.evaluations import ReviewRequest
from ..schemas.image_cache import ImageSource
from ..utils.errors import ServiceError
from .generated_images import snapshot_digest
from .image_lru import is_archived


def eval_source(row: dict) -> ImageSource:
    # Never let the stored relative path select an arbitrary file in the run directory.
    name = f"prompt_{row['prompt_index']:02d}.png"
    if (row["status"] != "succeeded" or row["image_relpath"] != name
            or row.get("file_state") in ("invalid", "purged")):
        raise FileNotFoundError("Evaluation image is unavailable")
    return ImageSource(
        Path(name),
        row.get("file_sha256"),
        row["run_id"],
        row.get("file_size_bytes"),
        generated_image_id=row.get("generated_image_id"),
        retry_count=row.get("retry_count", 0),
        archived=is_archived(row),
        available=row.get("file_state") == "available",
        catalog_digest=row.get("catalog_digest"),
    )


_SOURCE = """
    FROM lora_eval_samples s
    JOIN lora_eval_runs r ON r.id=s.run_id AND r.type='evaluation'
    JOIN generated_images g ON g.id=s.generated_image_id AND g.origin='eval_sample'
    LEFT JOIN images i ON i.id=g.content_image_id
"""
_SAMPLE = """
    SELECT s.*, g.retry_count, g.file_state, g.file_relpath, i.file_sha256 AS catalog_digest,
           json_extract(g.params_json, '$.cache_seed') AS cache_seed,
           json_extract(g.params_json, '$.width') AS width,
           json_extract(g.params_json, '$.height') AS height,
           json_extract(g.params_json, '$.mode') AS image_mode,
           json_extract(g.params_json, '$.image_sha256s') AS image_digests
""" + _SOURCE


def _sample(row):
    if row is None:
        raise ServiceError(404, "找不到评测图片记录")
    data = dict(row)
    source = data.pop("prompt_source_json")
    if source:
        data.update(json.loads(source))
    mode, digests = data.pop("image_mode"), data.pop("image_digests")
    if mode:
        data.update(mode=mode, image_sha256s=json.loads(digests))
    validation = json.loads(data.pop("validate_json") or "{}")
    data["quality_score"] = validation.get("quality_score")
    data["seed_text"] = str(row["seed"])
    # Thumbnail reads can backfill file metadata without changing the review.
    data["revision"] = snapshot_digest(
        [row["id"], row["generated_image_id"], row["verdict"], row["review_note"], validation]
    )
    return data


def create(db, run_id, prompts, seeds):
    def frozen_source(prompt):
        if "source_text" not in prompt:
            return None
        return json.dumps(
            {key: prompt[key] for key in ("source_text", "use_trigger", "comparison_key", "aspect_ratio") if key in prompt},
            ensure_ascii=False,
        )

    db.executemany(
        """INSERT INTO lora_eval_samples(id,run_id,encoding_key,prompt_index,label,prompt_text,seed,prompt_source_json)
           VALUES (?,?,?,?,?,?,?,?)""",
        [
            (f"{run_id}_p{p['index']}", run_id, p["encoding_key"], p["index"], p["label"],
             p["text"], seeds[p["index"]], frozen_source(p))
            for p in prompts
        ],
    )


def _run_filter(run_id, min_score, max_score):
    where = " WHERE s.run_id=?"
    if min_score is None and max_score is None:
        return where, (run_id,)
    low = 0 if min_score is None else min_score
    high = 100 if max_score is None else max_score
    if low > high:
        raise ServiceError(422, "最低分不能高于最高分")
    # SQL NULL (including legacy samples) never matches a numeric range.
    return where + " AND json_extract(s.validate_json,'$.quality_score') BETWEEN ? AND ?", (run_id, low, high)


def list_for_run(db, run_id, *, min_score=None, max_score=None):
    where, params = _run_filter(run_id, min_score, max_score)
    rows = db.execute(_SAMPLE + where + " ORDER BY s.prompt_index", params)
    return [_sample(row) for row in rows]


def review_page(training, run_id, *, min_score, max_score, offset, limit):
    where, params = _run_filter(run_id, min_score, max_score)
    where += " AND s.status='succeeded'"
    with training._connect() as db:
        db.execute("BEGIN")
        run = db.execute("SELECT type FROM lora_eval_runs WHERE id=?", (run_id,)).fetchone()
        if not run:
            raise ServiceError(404, "找不到评测批次")
        if run["type"] != "evaluation":
            raise ServiceError(422, "仅普通 LoRA 验证支持质量评分")
        total = db.execute("SELECT count(*)" + _SOURCE + where, params).fetchone()[0]
        rows = db.execute(_SAMPLE + where + " ORDER BY s.prompt_index LIMIT ? OFFSET ?", (*params, limit, offset))
        return {"items": [_sample(row) for row in rows], "total": total}


def sample(training, sample_id):
    with training._connect() as db:
        return _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())


def _save_review(db, sample_id, change: ReviewRequest):
    row = db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone()
    current = _sample(row)
    if current["status"] != "succeeded":
        raise ServiceError(409, "仅可评价已成功生成的图片")
    if change.revision is not None and change.revision != current["revision"]:
        raise ServiceError(409, "评价已变更，请重新打开图片核对后再保存")

    fields = change.model_fields_set
    validation = row["validate_json"]
    if "quality_score" in fields:
        content = json.loads(validation) if validation else {"version": 1}
        if change.quality_score is None:
            content.pop("quality_score", None)
        else:
            content["quality_score"] = change.quality_score
        validation = None if content == {"version": 1} else json.dumps(content, ensure_ascii=False)

    db.execute(
        "UPDATE lora_eval_samples SET verdict=?,review_note=?,validate_json=? WHERE id=?",
        (
            change.verdict if "verdict" in fields else row["verdict"],
            change.review_note if "review_note" in fields else row["review_note"],
            validation,
            sample_id,
        ),
    )
    return _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())


def review_many(training, changes: list[tuple[str, ReviewRequest]]):
    if len({sample_id for sample_id, _ in changes}) != len(changes):
        raise ServiceError(422, "同一批次不能重复提交同一张图片")
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        saved = []
        for index, (sample_id, change) in enumerate(changes, start=1):
            try:
                saved.append(_save_review(db, sample_id, change))
            except ServiceError as exc:
                if len(changes) == 1:
                    raise
                raise ServiceError(exc.status_code, f"第 {index} 项评价失败，整批未保存。{exc}") from exc
        return saved
