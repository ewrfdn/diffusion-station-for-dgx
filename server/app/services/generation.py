"""Publish only verified per-ID PNGs. The Master owns incoming files until commit is acknowledged."""

import hashlib
import logging
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path

from PIL import Image

from ..utils.errors import DeletionConflict, ServiceError
from ..utils.paths import is_link
from .extracted_images import ensure_no_caption_references
from .generation_round_items import result_target, save_result
from .image_gc_queue import release_candidates

logger = logging.getLogger("uvicorn.error")


def _checked_path(root, relpath):
    path = root / relpath
    if path.resolve() != path or not path.is_relative_to(root):
        raise ServiceError(409, "生成文件路径不安全")
    for part in (path, *path.parents):
        if part == root:
            break
        if is_link(part):
            raise ServiceError(409, "生成文件路径不可包含链接")
    return path


def _read_image(path, result):
    if not path.is_file() or path.stat().st_size != result.file_size_bytes:
        raise ServiceError(409, "生成文件不存在或字节数不匹配")
    with path.open("rb") as handle:
        data = handle.read(result.file_size_bytes + 1)
    if len(data) != result.file_size_bytes or hashlib.sha256(data).hexdigest() != result.file_sha256:
        raise ServiceError(409, "生成图片的内容摘要不匹配")
    return data


def _prepare(root, result, relpath):
    from io import BytesIO

    target = _checked_path(root, relpath)
    # A crash after the no-clobber link and before SQLite commit can leave the final file.
    source = (
        target
        if target.exists()
        else _checked_path(
            root,
            f"generation/incoming/{result.round_id}/{result.generated_image_id}/image.png",
        )
    )
    data = _read_image(source, result)
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != (result.width, result.height) or image.is_animated:
                raise ServiceError(409, "生成图片的格式或尺寸不匹配")
            image.verify()
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            image.load()
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise ServiceError(409, "生成文件无法解码为 PNG") from exc
    if source == target:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".publishing-", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    return tmp


def _ack(result):
    return {
        "committed": True,
        **result.model_dump(
            include={
                "round_id",
                "generated_image_id",
                "retry_count",
                "status",
                "file_sha256",
            },
            exclude_none=True,
        ),
    }


def commit_result(training, root, result):
    root = root.resolve()
    relpath = f"generated/{result.generated_image_id}/image.png" if result.status == "succeeded" else None
    with training._connect() as db:
        _, duplicate = result_target(db, result)
        if duplicate:
            return _ack(result)

    # Decode and fsync off the writer lock. Repeat all ownership checks after file I/O.
    tmp = None
    try:
        if relpath:
            tmp = _prepare(root, result, relpath)
        with training.resource_lock:
            with training._connect() as db, db:
                db.execute("BEGIN IMMEDIATE")
                row, duplicate = result_target(db, result)
                if duplicate:
                    return _ack(result)
                if relpath:
                    target = _checked_path(root, relpath)
                    if tmp is not None:
                        try:
                            os.link(tmp, target)
                        except FileExistsError:
                            _read_image(target, result)
                    else:
                        _read_image(target, result)
                sample_ids = save_result(db, row, result, root, relpath)
            cache = training.train_sources if row["train_job_id"] else training.eval_sources
            for sample_id in sample_ids:
                cache.forget(sample_id)
        return _ack(result)
    except OSError as exc:
        raise ServiceError(503, "原图暂时无法落盘，请保留待传文件并重试") from exc
    finally:
        if tmp:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)


def owned_images(training, *, job_id=None, run_id=None):
    """Capture candidates before their business rows cascade away, including old training versions."""
    with training._connect() as db:
        if job_id:
            rows = db.execute(
                "SELECT generated_image_id FROM train_validation_items WHERE job_id=?",
                (job_id,),
            )
        else:
            rows = db.execute(
                """SELECT generated_image_id FROM lora_eval_samples WHERE run_id=?
                   UNION ALL
                   SELECT c.generated_image_id FROM preference_candidates c
                   JOIN preference_groups p ON p.id=c.group_id WHERE p.run_id=?""",
                (run_id,run_id),
            )
        return [row[0] for row in rows if row[0]]


def protect_caption_sources(training, root: Path, directory: Path, archive_ids: list[str]) -> None:
    """Protect exact caption paths before asking an Agent to remove an output tree."""
    with training._connect() as db:
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='tasks'").fetchone():
            return
        try:
            ensure_no_caption_references(db, directory)
            files = {str(root / "generated" / gid / "image.png") for gid in archive_ids}
            if files:
                ensure_no_caption_references(db, root, selected=files)
        except DeletionConflict as exc:
            raise ServiceError(409, str(exc)) from exc


def purge_unreferenced(training, root, image_ids):
    """Never follow a DB-supplied path or delete a live candidate, training version or evaluation."""
    freed = 0
    with training.resource_lock, training._connect() as db:
        tables = [
            "train_validation_items",
            "lora_samples",
            "lora_eval_samples",
            "generation_round_items",
        ]
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='preference_candidates'"
        ).fetchone():
            tables.append("preference_candidates")
        for gid in image_ids:
            if not re.fullmatch(r"gi_[0-9a-f]{32}([0-9a-f]{32})?", gid):
                continue
            relpath = f"generated/{gid}/image.png"
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT file_size_bytes FROM generated_images WHERE id=? AND file_relpath=?",
                    (gid, relpath),
                ).fetchone()
                if not row or any(
                    db.execute(
                        f"SELECT 1 FROM {table} WHERE generated_image_id=? LIMIT 1",
                        (gid,),
                    ).fetchone()
                    for table in tables
                ):
                    continue
                try:
                    path = _checked_path(root.resolve(), relpath)
                    if path.exists():
                        path.unlink()
                        freed += row["file_size_bytes"] or 0
                    with suppress(OSError):
                        path.parent.rmdir()
                except (OSError, ServiceError):
                    logger.warning("Could not remove unreferenced generation %s", gid)
                    continue
                db.execute(
                    "UPDATE generated_images SET file_state='purged',file_relpath=NULL WHERE id=?",
                    (gid,),
                )
                release_candidates(db)
    return freed
