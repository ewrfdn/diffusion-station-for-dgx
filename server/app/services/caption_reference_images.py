"""Register the saved reference bytes, never fetch a source URL during migration."""

from pathlib import Path

from ..schemas.tasks import CaptionReferenceSnapshot
from .images import ImageConflict, ImageInfo, inspect_image, register_image


def inspect_reference(root: Path, task_id: str, snap: CaptionReferenceSnapshot) -> ImageInfo:
    path = root / task_id / snap.file
    if (not task_id or task_id in (".", "..") or Path(task_id).name != task_id
            or Path(snap.file).name != snap.file or path.parent != root / task_id):
        raise ImageConflict("标注参考图路径无效")
    info = inspect_image(path, expected=snap.sha256)
    if info.size != snap.bytes or info.mime != snap.mime:
        raise ImageConflict("标注参考图快照与记录不一致")
    return info


def bind_reference(db, task_id: str, position: int, info: ImageInfo) -> None:
    db.execute(
        "INSERT INTO caption_reference_images(task_id,position,image_id) VALUES(?,?,?)",
        (task_id, position, register_image(db, info)),
    )
