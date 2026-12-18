from pathlib import Path

from ..schemas.image_cache import ImageSource
from ..utils.errors import ServiceError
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
    )


_SAMPLE = """
    SELECT s.*, g.retry_count, g.file_state, g.file_relpath,
           json_extract(g.params_json, '$.cache_seed') AS cache_seed
    FROM lora_eval_samples s
    JOIN generated_images g ON g.id=s.generated_image_id
"""


def _sample(row):
    if row is None:
        raise ServiceError(404, "找不到评测图片记录")
    return {**row, "seed_text": str(row["seed"])}


def create(db, run_id, prompts, seeds):
    db.executemany(
        """INSERT INTO lora_eval_samples(id,run_id,encoding_key,prompt_index,label,prompt_text,seed)
           VALUES (?,?,?,?,?,?,?)""",
        [
            (f"{run_id}_p{p['index']}", run_id, p["encoding_key"], p["index"], p["label"],
             p["text"], seeds[p["index"]])
            for p in prompts
        ],
    )


def list_for_run(db, run_id):
    rows = db.execute(_SAMPLE + " WHERE s.run_id=? ORDER BY s.prompt_index", (run_id,))
    return [_sample(row) for row in rows]


def sample(training, sample_id):
    with training._connect() as db:
        return _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())


def review(training, sample_id, verdict, note):
    with training._connect() as db, db:
        changed = db.execute(
            """UPDATE lora_eval_samples SET verdict=?,review_note=?
                              WHERE id=? AND status='succeeded'""",
            (verdict, note, sample_id),
        )
        row = _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())
        if not changed.rowcount:
            raise ServiceError(409, "仅可评价已成功生成的图片")
        return row
