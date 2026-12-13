from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from ..config import Settings
from ..models.training import TrainingRepository, make_id
from .errors import ServiceError

IGNORED_DIRS = frozenset({".cache", ".git", "examples", "__pycache__"})
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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

    def __init__(self, settings: Settings, repo: TrainingRepository) -> None:
        self.settings = settings
        self.repo = repo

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
        files_dir = mount_dir / "files"
        staging_dir = self.settings.train_model_root / ".staging" / model_id
        staging_files = staging_dir / "files"
        staging_files.mkdir(parents=True, exist_ok=True)

        manifest_files: list[dict[str, Any]] = []
        total_bytes = 0

        try:
            if bind_mode == "bundle_dir":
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
                                "sha256": _sha256_file(dst_file) if compute_file_hashes else "",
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
                                "sha256": _sha256_file(dst_file) if compute_file_hashes else "",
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
                                        "sha256": _sha256_file(dst_file) if compute_file_hashes else "",
                                    }
                                )

            if not manifest_files:
                raise ServiceError(400, "未在源路径下找到任何有效模型文件")

            manifest_files.sort(key=lambda item: item["rel_path"])
            rev_source = json.dumps(
                [(f["rel_path"], f["size"], f["sha256"]) for f in manifest_files],
                separators=(",", ":"),
            ).encode("utf-8")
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

        return self.repo.create_local_model(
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
        model = self.repo.get_local_model(model_id)
        if not model:
            raise ServiceError(404, "本地模型不存在")
        try:
            self.repo.delete_local_model(model_id)
        except Exception as exc:  # noqa: BLE001
            raise ServiceError(409, f"模型仍被特征缓存、训练任务或成品 LoRA 引用，无法删除：{exc}") from exc
        shutil.rmtree(Path(model["mount_dir"]), ignore_errors=True)
