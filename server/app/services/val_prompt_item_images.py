"""Ordered, immutable image inputs for validation cases."""

from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.paths import IMAGE_EXTENSIONS
from .directories import PREVIEW_IMAGE_MIME


def inputs_for_set(db, set_id: str | None = None):
    where = "WHERE p.set_id=?" if set_id is not None else ""
    return db.execute(
        f"""SELECT v.item_id,v.position,v.image_id,v.original_name,i.file_sha256
           FROM val_prompt_items p JOIN val_prompt_item_images v ON v.item_id=p.id
           JOIN images i ON i.id=v.image_id {where} ORDER BY p.sort_order,v.position""",
        (set_id,) if set_id is not None else (),
    ).fetchall()


def attach_inputs(items, rows):
    # Leave the text-only payload and revision byte-for-byte compatible.
    if rows:
        by_item = {item["id"]: item for item in items}
        for row in rows:
            link = dict(row)
            by_item[link.pop("item_id")].setdefault("images", []).append(link)
    return items


def replace_inputs(db, item_id: str, inputs: list[tuple[int, str]]) -> None:
    """Use only previously authorized and pinned inputs, even for a one-image edit."""
    if not db.in_transaction:
        raise RuntimeError("Validation input changes require a transaction")
    for image_id, name in inputs:
        if (not name or Path(name).name != name or any(c in name for c in ("/", "\\", ":", "\x00"))
                or Path(name).suffix.lower() not in IMAGE_EXTENSIONS):
            raise ServiceError(422, "验证图片文件名无效")
        if not db.execute(
            "SELECT 1 FROM images WHERE id=? AND managed_relpath IS NOT NULL AND media_type=?",
            (image_id, PREVIEW_IMAGE_MIME[Path(name).suffix.lower()]),
        ).fetchone():
            raise ServiceError(409, "请先保存验证图片快照")
    db.execute("DELETE FROM val_prompt_item_images WHERE item_id=?", (item_id,))
    db.executemany(
        "INSERT INTO val_prompt_item_images(item_id,position,image_id,original_name) VALUES(?,?,?,?)",
        [(item_id, pos, image_id, name) for pos, (image_id, name) in enumerate(inputs)],
    )
