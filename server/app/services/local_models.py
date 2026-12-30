from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Settings
from ..models import LocalModel
from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from . import moss_image_base, qwen_image_21
from .base_service import TrainingTableService

if TYPE_CHECKING:
    from .training import TrainingService

IGNORED_DIRS = frozenset({".cache", ".git", "examples", "__pycache__"})
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class LocalModelService:
    """Binds local base model bundles into /srv/model/<model_id>/files via Scheme 1B hard links."""

    def __init__(self, settings: Settings, training: TrainingService) -> None:
        self.settings = settings
        self.training = training

    def register_model(
        self,
        *,
        display_name: str,
        model_profile_id: str,
        bind_mode: str,
        source_paths: dict[str, str],
        compute_file_hashes: bool = True,
    ) -> dict[str, Any]:
        if bind_mode not in ("bundle_dir", "component_assembly"):
            raise ServiceError(400, f"不支持的绑定模式：{bind_mode}")

        model_id = make_id("mdl")
        mount_dir = self.settings.train_model_root / model_id
        staging_dir = self.settings.train_model_root / ".staging" / model_id
        staging_files = staging_dir / "files"
        staging_files.mkdir(parents=True, exist_ok=True)

        manifest_files: list[dict[str, Any]] = []
        total_bytes = 0

        try:
            bundle = {
                qwen_image_21.PROFILE_ID: qwen_image_21, moss_image_base.PROFILE_ID: moss_image_base,
            }.get(model_profile_id)
            if bundle:
                try:
                    for rel, src in bundle.sources(bind_mode, source_paths):
                        _link_or_copy(src, staging_files / rel)
                    bundle.validate_bundle(staging_files)
                    for path in sorted(staging_files.rglob("*")):
                        if path.is_file():
                            size = path.stat().st_size
                            checksum = file_hash(path) if compute_file_hashes else ""
                            if bundle is qwen_image_21 and checksum in qwen_image_21.TURBO_SHARDS:
                                raise ServiceError(400, "请选择 Qwen-Image-2.1 标准版，当前不支持 Turbo")
                            total_bytes += size
                            manifest_files.append({
                                "rel_path": path.relative_to(staging_dir).as_posix(),
                                "size": size, "sha256": checksum,
                            })
                except (OSError, RuntimeError) as exc:
                    raise ServiceError(400, f"无法读取 {model_profile_id} 组件，请检查路径和软链接：{exc}") from exc
            elif bind_mode == "bundle_dir":
                raw_root = (source_paths.get("root") or "").strip()
                if not raw_root:
                    raise ServiceError(400, "整包模式必须提供 source_paths.root 目录路径")
                src_root = Path(raw_root).expanduser().resolve()
                if not src_root.is_dir():
                    raise ServiceError(404, f"源模型目录不存在：{src_root}")

                for current_root, subdirs, filenames in os.walk(src_root):
                    subdirs[:] = sorted(d for d in subdirs if d not in IGNORED_DIRS)
                    cur_path = Path(current_root)
                    for fname in sorted(filenames):
                        if fname in IGNORED_FILES:
                            continue
                        src_file = cur_path / fname
                        if src_file.is_symlink() or not src_file.is_file():
                            continue
                        rel = src_file.relative_to(src_root)
                        dst_file = staging_files / rel
                        _link_or_copy(src_file, dst_file)
                        size = dst_file.stat().st_size
                        total_bytes += size
                        manifest_files.append(
                            {
                                "rel_path": f"files/{rel.as_posix()}",
                                "size": size,
                                "sha256": file_hash(dst_file) if compute_file_hashes else "",
                            }
                        )
            else:
                if not source_paths:
                    raise ServiceError(400, "组件拼装模式必须提供至少一个组件路径")
                for comp_name, raw_path in sorted(source_paths.items()):
                    if not raw_path or not str(raw_path).strip():
                        continue
                    src = Path(str(raw_path)).expanduser().resolve()
                    if not src.exists():
                        raise ServiceError(404, f"组件 {comp_name} 路径不存在：{src}")
                    if src.is_file():
                        dst_file = staging_files / comp_name / src.name
                        _link_or_copy(src, dst_file)
                        size = dst_file.stat().st_size
                        total_bytes += size
                        manifest_files.append(
                            {
                                "rel_path": f"files/{comp_name}/{src.name}",
                                "size": size,
                                "sha256": file_hash(dst_file) if compute_file_hashes else "",
                            }
                        )
                    elif src.is_dir():
                        for current_root, subdirs, filenames in os.walk(src):
                            subdirs[:] = sorted(d for d in subdirs if d not in IGNORED_DIRS)
                            cur_path = Path(current_root)
                            for fname in sorted(filenames):
                                if fname in IGNORED_FILES:
                                    continue
                                src_file = cur_path / fname
                                if src_file.is_symlink() or not src_file.is_file():
                                    continue
                                rel = src_file.relative_to(src)
                                dst_file = staging_files / comp_name / rel
                                _link_or_copy(src_file, dst_file)
                                size = dst_file.stat().st_size
                                total_bytes += size
                                manifest_files.append(
                                    {
                                        "rel_path": f"files/{comp_name}/{rel.as_posix()}",
                                        "size": size,
                                        "sha256": file_hash(dst_file) if compute_file_hashes else "",
                                    }
                                )

            if not manifest_files:
                raise ServiceError(400, "未在源路径下找到任何有效模型文件")

            manifest_files.sort(key=lambda item: item["rel_path"])
            rev_source = json.dumps(
                [(f["rel_path"], f["size"], f["sha256"]) for f in manifest_files],
                separators=(",", ":"),
            ).encode("utf-8")
            if bundle and not compute_file_hashes:
                # Unverified mounts cannot share cache keys on filenames and byte counts alone.
                rev_source += model_id.encode("ascii")
            revision_sha256 = hashlib.sha256(rev_source).hexdigest()

            manifest = {
                "id": model_id,
                "display_name": display_name,
                "model_profile_id": model_profile_id,
                "bind_mode": bind_mode,
                "revision_sha256": revision_sha256,
                "total_bytes": total_bytes,
                "files": manifest_files,
            }
            (staging_dir / "id.txt").write_text(f"{model_id}\n", encoding="utf-8")
            (staging_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (staging_dir / ".verified").write_text(f"{revision_sha256}\n", encoding="utf-8")

            mount_dir.parent.mkdir(parents=True, exist_ok=True)
            staging_dir.rename(mount_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        return self.training.local_models.create(
            {
                "id": model_id,
                "display_name": display_name,
                "model_profile_id": model_profile_id,
                "bind_mode": bind_mode,
                "source_paths": source_paths,
                "mount_dir": str(mount_dir),
                "revision_sha256": revision_sha256,
                "total_bytes": total_bytes,
            }
        )

    def delete_model(self, model_id: str) -> None:
        model = self.training.local_models.get(model_id)
        if not model:
            raise ServiceError.not_found("本地模型")
        try:
            self.training.local_models.delete(model_id)
        except Exception as exc:
            raise ServiceError(409, f"模型仍被 Mask DPO 集合、特征缓存、训练任务或成品 LoRA 引用，无法删除：{exc}") from exc
        shutil.rmtree(Path(model["mount_dir"]), ignore_errors=True)


class LocalModelDataService(TrainingTableService):
    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._database() as db:
            LocalModel.insert(
                id=record["id"],
                display_name=record["display_name"],
                model_profile_id=record["model_profile_id"],
                bind_mode=record["bind_mode"],
                source_paths_json=json.dumps(record["source_paths"], ensure_ascii=False),
                mount_dir=record["mount_dir"],
                revision_sha256=record["revision_sha256"],
                total_bytes=int(record["total_bytes"]),
                created_at=now,
                updated_at=now,
            ).execute(db)
        return self.get(record["id"])  # type: ignore[return-value]

    def list(self) -> list[dict[str, Any]]:
        with self.training._database() as db:
            rows = LocalModel.select().order_by(LocalModel.created_at.desc()).dicts().execute(db)
            return [decode_json_fields(row, ("source_paths_json",)) for row in rows]

    def get(self, model_id: str) -> dict[str, Any] | None:
        with self.training._database() as db:
            row = LocalModel.select().where(LocalModel.id == model_id).dicts().first(db)
            return decode_json_fields(row, ("source_paths_json",)) if row else None

    def rename(self, model_id: str, display_name: str) -> dict[str, Any] | None:
        with self.training._database() as db:
            update = LocalModel.update(display_name=display_name, updated_at=utc_now_iso())
            if not update.where(LocalModel.id == model_id).execute(db):
                return None
        return self.get(model_id)

    def delete(self, model_id: str) -> bool:
        with self.training._database() as db:
            return LocalModel.delete().where(LocalModel.id == model_id).execute(db) > 0
