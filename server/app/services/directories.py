import os
from pathlib import Path
from typing import Literal

from ..config import Settings
from .errors import ServiceError


DirectoryKind = Literal["input", "output"]
FileFilter = Literal["image", "safetensors"]
STAGING_PREFIX = ".image-auto-labeling-"
PREVIEW_IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
SAFETENSORS_EXTS = frozenset({".safetensors"})
MAX_PREVIEW_BYTES = 10 * 1024 * 1024


def is_staging_directory(name: str) -> bool:
    return name.casefold().startswith(STAGING_PREFIX)


class DirectoryService:
    def __init__(self, settings: Settings):
        self.input_shortcuts = settings.input_roots
        self.output_roots = settings.output_roots
        self.train_model_root = settings.train_model_root

    def _starting_directories(self, kind: DirectoryKind, *, files: FileFilter | None = None) -> list[Path]:
        configured = list(self.input_shortcuts if kind == "input" else self.output_roots)
        if kind == "input" and files == "safetensors":
            configured = [
                self.train_model_root / "training_adapters",
                self.train_model_root,
                *configured,
            ]
        roots = []
        for directory in configured:
            try:
                if directory.is_dir() and not any(map(is_staging_directory, directory.parts)):
                    roots.append(directory)
            except OSError:
                continue
        if kind == "input":
            # Windows can list disconnected drive letters without probing them.
            if os.name == "nt":
                try:
                    roots.extend(Path(drive) for drive in os.listdrives())
                except OSError:
                    roots.append(Path(Path.cwd().anchor))
            else:
                roots.append(Path("/"))
        return list(dict.fromkeys(roots))

    def resolve(self, kind: DirectoryKind, value: str) -> Path:
        try:
            candidate = Path(value)
            if not candidate.is_absolute():
                raise ServiceError(400, "目录必须是服务器上的绝对路径")
            path = candidate.resolve()
            if any(map(is_staging_directory, path.parts)):
                raise ServiceError(403, "任务的临时目录不可选择")
            if kind == "output" and not any(path.is_relative_to(root) for root in self.output_roots):
                raise ServiceError(403, "目录不在允许访问的范围内")
            if not path.is_dir():
                raise ServiceError(404, "目录不存在")
        except PermissionError as error:
            raise ServiceError(403, "服务没有读取该目录的权限") from error
        except (OSError, RuntimeError, ValueError) as error:
            raise ServiceError(400, "无法访问该目录") from error
        return path

    def resolve_image_file(self, value: str) -> tuple[Path, str]:
        try:
            candidate = Path(value)
            if not candidate.is_absolute():
                raise ServiceError(400, "文件必须是服务器上的绝对路径")
            if candidate.is_symlink() or candidate.is_junction():
                raise ServiceError(403, "不能预览符号链接文件")
            path = candidate.resolve(strict=True)
            if any(map(is_staging_directory, path.parts)):
                raise ServiceError(403, "任务的临时目录不可访问")
            if not path.is_file():
                raise ServiceError(404, "文件不存在")
            mime = PREVIEW_IMAGE_MIME.get(path.suffix.lower())
            if mime is None:
                raise ServiceError(400, "仅支持预览 JPEG、PNG、WEBP 或 GIF 图片")
            if path.stat().st_size > MAX_PREVIEW_BYTES:
                raise ServiceError(400, "图片超过 10MB 预览限制")
        except ServiceError:
            raise
        except FileNotFoundError as error:
            raise ServiceError(404, "文件不存在") from error
        except PermissionError as error:
            raise ServiceError(403, "服务没有读取该文件的权限") from error
        except (OSError, RuntimeError, ValueError) as error:
            raise ServiceError(400, "无法访问该文件") from error
        return path, mime

    def browse(self, kind: DirectoryKind, value: str | None, *, files: FileFilter | None = None) -> dict:
        if value is None:
            return {
                "path": None,
                "parent": None,
                "directories": [
                    {"name": root.name or str(root), "path": str(root)}
                    for root in self._starting_directories(kind, files=files)
                ],
                "files": [],
            }

        path = self.resolve(kind, value)
        directories = []
        listed_files = []
        include_images = files == "image" and kind == "input"
        include_safetensors = files == "safetensors" and kind == "input"
        try:
            for child in path.iterdir():
                if is_staging_directory(child.name):
                    continue
                try:
                    resolved = child.resolve()
                    if kind == "output" and resolved != child:
                        continue
                    if resolved.is_dir() and not any(map(is_staging_directory, resolved.parts)):
                        directories.append({"name": child.name, "path": str(child)})
                    elif (
                        include_images
                        and not child.is_symlink()
                        and not child.is_junction()
                        and resolved.is_file()
                        and child.suffix.lower() in PREVIEW_IMAGE_MIME
                    ):
                        listed_files.append({"name": child.name, "path": str(child)})
                    elif (
                        include_safetensors
                        and resolved.is_file()
                        and child.suffix.lower() in SAFETENSORS_EXTS
                    ):
                        listed_files.append(
                            {
                                "name": child.name,
                                "path": str(child),
                                "size": resolved.stat().st_size,
                            }
                        )
                except (OSError, RuntimeError):
                    continue
        except PermissionError as error:
            raise ServiceError(403, "服务没有读取该目录的权限") from error
        except OSError as error:
            raise ServiceError(404, "目录已无法访问") from error

        has_parent = path != path.parent and (kind == "input" or path not in self.output_roots)
        parent = str(path.parent) if has_parent else None
        directories.sort(key=lambda directory: (directory["name"].casefold(), directory["name"]))
        listed_files.sort(key=lambda item: (item["name"].casefold(), item["name"]))
        return {"path": str(path), "parent": parent, "directories": directories, "files": listed_files}
