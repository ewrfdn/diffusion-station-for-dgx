from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Any
from uuid import uuid4

from PIL import Image

from ..config import Settings
from ..models.captions import CaptionRepository
from ..models.tasks import TaskRepository
from ..models.training import TrainingRepository, make_id
from .captioning import IMAGE_EXTENSIONS
from .directories import STAGING_PREFIX, is_staging_directory
from .errors import ServiceError
from .result_files import is_link


logger = logging.getLogger("uvicorn.error")


DEFAULT_REFUSAL_PHRASES = (
    "i'm sorry",
    "i cannot",
    "as an ai",
    "抱歉，我无法",
    "我无法提供",
    "不能描述",
)


@dataclass(frozen=True)
class ExportFilterRules:
    trigger_word: str = ""
    min_caption_chars: int = 8
    max_caption_chars: int = 4000
    blacklist_words: tuple[str, ...] = ()
    refusal_phrases: tuple[str, ...] = DEFAULT_REFUSAL_PHRASES
    min_width: int = 256
    min_height: int = 256

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_word": self.trigger_word,
            "min_caption_chars": self.min_caption_chars,
            "max_caption_chars": self.max_caption_chars,
            "blacklist_words": list(self.blacklist_words),
            "refusal_phrases": list(self.refusal_phrases),
            "min_width": self.min_width,
            "min_height": self.min_height,
        }


@dataclass
class PreviewSnapshot:
    snapshot_id: str
    created_at: float
    source_task_ids: list[str]
    collection_ids: list[str]
    source_revision: str
    filter_rules: ExportFilterRules
    items: list[dict[str, Any]]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_revision(entries: list[dict[str, Any]]) -> str:
    data = [(entry["rel_path"], entry["size"], entry["sha256"]) for entry in entries]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _checked_entries(folder: Path, directories: set[str]) -> set[str]:
    names = set()
    for child in folder.iterdir():
        info = child.lstat()
        if child.name in directories:
            if not S_ISDIR(info.st_mode) or is_link(child) or child.is_mount():
                raise ValueError("invalid directory")
        elif not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unexpected entry")
        names.add(child.name)
    return names


def _verify_export(folder: Path, dataset: dict[str, Any]) -> None:
    # Only the exporter and the training agent's WebDataset view belong here.
    entries = _checked_entries(folder, {"shards", "unpacked"})
    if entries - {"unpacked"} != {"id.txt", ".verified", "manifest.json", "shards"}:
        raise ValueError("unexpected export layout")
    revision = dataset["manifest_sha256"]
    if ((folder / "id.txt").read_text(encoding="utf-8").strip() != dataset["id"]
            or (folder / ".verified").read_text(encoding="utf-8").strip() != revision):
        raise ValueError("export marker mismatch")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("revision_sha256") != revision
            or any(manifest.get(key) != dataset[key] for key in ("id", "sample_count", "shard_count", "total_bytes"))):
        raise ValueError("manifest mismatch")
    files = manifest.get("files")
    shards = folder / "shards"
    names = _checked_entries(shards, set())
    if (not isinstance(files, list) or not files or len(files) != dataset["shard_count"]
            or len(names) != len(files) or _manifest_revision(files) != revision):
        raise ValueError("shard manifest mismatch")
    for i, entry in enumerate(files):
        name = f"shard_{i:03d}.tar"
        if (name not in names or entry["rel_path"] != f"shards/{name}"
                or (shards / name).stat().st_size != entry["size"]):
            raise ValueError("shard mismatch")
    if "unpacked" not in entries:
        return
    unpacked = folder / "unpacked"
    entries = _checked_entries(unpacked, {"images", "views"})
    if (entries - {"views"} != {"images", ".unpacked_rev", "canonical_manifest.jsonl"}
            or (unpacked / ".unpacked_rev").read_text(encoding="utf-8").strip() != revision):
        raise ValueError("unpacked dataset mismatch")
    images = _checked_entries(unpacked / "images", set())
    with (unpacked / "canonical_manifest.jsonl").open(encoding="utf-8") as stream:
        expected = {json.loads(line)["image"] for line in stream if line.strip()}
    if (len(expected) != dataset["sample_count"] or expected != {f"images/{name}" for name in images}
            or any(not re.fullmatch(r"[0-9]{6,}\.(jpg|jpeg|png|webp)", name) for name in images)):
        raise ValueError("unpacked images mismatch")
    if "views" in entries:
        views = unpacked / "views"
        if _checked_entries(views, {"diffsynth_studio"}) != {"diffsynth_studio"}:
            raise ValueError("unknown training view")
        if any(not re.fullmatch(r"metadata_shard_[0-9]+\.csv", name)
               for name in _checked_entries(views / "diffsynth_studio", set())):
            raise ValueError("unexpected training view file")


def _apply_trigger_word(caption: str, trigger_word: str) -> str:
    cleaned = caption.strip()
    tw = trigger_word.strip()
    if not tw:
        return cleaned
    if cleaned.startswith(tw):
        return cleaned
    return f"{tw}{cleaned}" if tw.endswith(("，", ",", " ")) else f"{tw}，{cleaned}"


class DatasetExportService:
    """Preview registered caption collections and export uncompressed WebDataset shards."""

    def __init__(
        self,
        settings: Settings,
        training_repo: TrainingRepository,
        task_repo: TaskRepository | None = None,
        caption_repo: CaptionRepository | None = None,
    ) -> None:
        self.settings = settings
        self.training_repo = training_repo
        self.task_repo = task_repo
        self.caption_repo = caption_repo
        self._snapshots: dict[str, PreviewSnapshot] = {}

    def delete_dataset(self, dataset_id: str) -> None:
        try:
            self.training_repo.delete_exported_dataset(dataset_id, self._stage_dataset_deletion)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise ServiceError(409, "数据集路径、导出标记或文件清单异常，已取消删除") from exc
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not delete exported dataset %s", dataset_id)
            raise ServiceError(409, "无法删除数据集，请检查导出文件、目录权限或文件占用后重试") from exc

    @contextmanager
    def _stage_dataset_deletion(self, dataset: dict[str, Any]) -> Iterator[None]:
        root = self.settings.train_data_root
        dataset_id = dataset["id"]
        if (not re.fullmatch(r"ds_[0-9]{8}_[0-9a-f]{8}", dataset_id)
                or not root.is_absolute() or root == root.parent or is_link(root) or root.resolve() != root):
            raise ValueError("unsafe dataset root or id")
        folder = root / dataset_id
        if dataset["mount_dir"] != str(folder):
            raise ValueError("dataset mount mismatch")
        try:
            original = folder.lstat()
        except FileNotFoundError:
            # An already removed export needs only the catalogue row cleaned up.
            yield
            return
        if not S_ISDIR(original.st_mode) or is_link(folder) or folder.is_mount() or folder.resolve(strict=True) != folder:
            raise ValueError("unsafe dataset directory")
        _verify_export(folder, dataset)

        # Isolate the exact directory on the same filesystem until the SQL commit succeeds.
        stage = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX + "delete-", dir=root))
        moved = stage / dataset_id
        try:
            folder.rename(moved)
        except OSError:
            stage.rmdir()
            raise
        try:
            if moved.resolve(strict=True) != moved or not os.path.samestat(original, moved.lstat()):
                raise ValueError("dataset changed during deletion")
            yield
        except BaseException:
            try:
                if os.path.lexists(folder):
                    raise FileExistsError(folder)
                moved.rename(folder)
                stage.rmdir()
            except OSError as exc:
                logger.exception("Could not restore dataset %s from %s", dataset_id, stage)
                raise ServiceError(500, "数据集回滚不完整，已保留暂存目录，请检查服务日志") from exc
            raise
        # The catalogue deletion is now committed. A cleanup failure must not
        # trigger a second delete or remove anything newly placed at the old path.
        try:
            if moved.resolve(strict=True) != moved or not os.path.samestat(original, moved.lstat()):
                raise ValueError("staged directory changed")
            _verify_export(moved, dataset)
            shutil.rmtree(moved)
            stage.rmdir()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            logger.exception("Deleted dataset %s left staged files in %s", dataset_id, stage)

    @staticmethod
    def _verify_image_path(path: Path) -> None:
        # A collection can include several directories. Only access the exact
        # absolute image recorded by the scanner, never a redirected path.
        if (not path.is_absolute() or path.suffix.lower() not in IMAGE_EXTENSIONS
                or any(map(is_staging_directory, path.parts)) or is_link(path)
                or path.resolve(strict=True) != path or not path.is_file()):
            raise ValueError("invalid image path")

    def _filter_samples(
        self, rows: list[sqlite3.Row], rules: ExportFilterRules,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        seen_paths: dict[str, str] = {}
        captions_by_hash: dict[str, str] = {}
        valid_items: list[dict[str, Any]] = []
        rejected = {
            "soft_deleted": 0,
            "empty_or_short_caption": 0,
            "too_long_caption": 0,
            "refusal_or_blacklist": 0,
            "unreadable_or_small_image": 0,
            "duplicate_path": 0,
        }
        blocked = tuple(word.lower() for word in (*rules.refusal_phrases, *rules.blacklist_words) if word)
        for row in rows:
            if row["status"] != "active":
                rejected["soft_deleted"] += 1
                continue
            raw_caption = row["caption"]
            if not isinstance(raw_caption, str) or len(raw_caption.strip()) < max(1, rules.min_caption_chars):
                rejected["empty_or_short_caption"] += 1
                continue
            caption = _apply_trigger_word(raw_caption, rules.trigger_word)
            if len(caption) > rules.max_caption_chars:
                rejected["too_long_caption"] += 1
                continue
            lower_cap = caption.lower()
            if any(word in lower_cap for word in blocked):
                rejected["refusal_or_blacklist"] += 1
                continue
            image = Path(row["path"])
            key = os.path.normcase(str(image))
            try:
                self._verify_image_path(image)
                with Image.open(image) as im:
                    width, height = im.size
                if width < rules.min_width or height < rules.min_height:
                    rejected["unreadable_or_small_image"] += 1
                    continue
                size = image.stat().st_size
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
                rejected["unreadable_or_small_image"] += 1
                continue
            sha = row["file_sha256"]
            if sha in captions_by_hash and captions_by_hash[sha] != caption:
                raise ServiceError(409, f"同一图片存在不同标注，请核对标注或分开导出：{image.name}")
            if key in seen_paths:
                if seen_paths[key] != sha:
                    raise ServiceError(409, f"同一路径对应不同图片版本，请核对标注集合：{image.name}")
                rejected["duplicate_path"] += 1
                continue
            captions_by_hash[sha] = caption
            seen_paths[key] = sha
            valid_items.append({
                "collection_id": row["collection_id"],
                "item_id": row["id"],
                "revision": row["revision"],
                "image_path": str(image),
                "ext": image.suffix.lower(),
                "file_size": size,
                "file_sha256": sha,
                "width": width,
                "height": height,
                "caption": caption,
                "tags": json.loads(row["tags_json"]),
                "phash": row["phash"],
            })
        valid_items.sort(key=lambda item: item["image_path"])
        return valid_items, rejected

    @staticmethod
    @contextmanager
    def _publish(staging_dir: Path, mount_dir: Path) -> Iterator[None]:
        staging_dir.rename(mount_dir)
        try:
            yield
        except BaseException:
            mount_dir.rename(staging_dir)
            raise

    def preview_export(
        self,
        *,
        collection_ids: list[str] | None = None,
        source_task_ids: list[str] | None = None,
        source_dirs: list[str] | None = None,
        rules: ExportFilterRules,
    ) -> dict[str, Any]:
        # Evict expired in-memory snapshots older than 1 hour
        cutoff = time.time() - 3600
        for sid in [k for k, v in self._snapshots.items() if v.created_at < cutoff]:
            self._snapshots.pop(sid, None)

        sources, rows, revision = self.training_repo.dataset_export_sources(
            collection_ids or [], source_task_ids or [], source_dirs or [],
        )
        items, rejected = self._filter_samples(rows, rules)
        snapshot_id = f"prev_{uuid4().hex[:12]}"
        self._snapshots[snapshot_id] = PreviewSnapshot(
            snapshot_id=snapshot_id,
            created_at=time.time(),
            source_task_ids=list(dict.fromkeys(source_task_ids or [])),
            collection_ids=sources,
            source_revision=revision,
            filter_rules=rules,
            items=items,
        )
        total_bytes = sum(item["file_size"] for item in items)
        return {
            "preview_snapshot_id": snapshot_id,
            "collection_ids": sources,
            "valid_count": len(items),
            "rejected_counts": rejected,
            "estimated_total_bytes": total_bytes,
            "sample_preview": items[:20],
        }

    def execute_export(
        self,
        *,
        display_name: str,
        preview_snapshot_id: str | None = None,
        collection_ids: list[str] | None = None,
        source_task_ids: list[str] | None = None,
        source_dirs: list[str] | None = None,
        rules: ExportFilterRules | None = None,
        target_shard_bytes: int = 768 * 1024 * 1024,
    ) -> dict[str, Any]:
        snapshot: PreviewSnapshot | None = None
        if preview_snapshot_id:
            snapshot = self._snapshots.get(preview_snapshot_id)
            if snapshot is None or snapshot.created_at < time.time() - 3600:
                raise ServiceError(404, "质检预览快照已过期，请重新点击「质检预览」")
            if collection_ids or source_task_ids or source_dirs:
                requested, _, revision = self.training_repo.dataset_export_sources(
                    collection_ids or [], source_task_ids or [], source_dirs or [],
                )
                if set(requested) != set(snapshot.collection_ids) or revision != snapshot.source_revision:
                    raise ServiceError(409, "选择的集合或标注已变化，请重新进行质检预览")
            else:
                self.training_repo.check_dataset_sources(snapshot.collection_ids, snapshot.source_revision)
        else:
            res = self.preview_export(
                collection_ids=collection_ids,
                source_task_ids=source_task_ids or [],
                source_dirs=source_dirs or [],
                rules=rules or ExportFilterRules(),
            )
            snapshot = self._snapshots[res["preview_snapshot_id"]]

        export_items = snapshot.items
        if not export_items:
            raise ServiceError(400, "清洗后没有符合条件的有效图文样本，无法导出数据集")

        dataset_id = make_id("ds")
        mount_dir = self.settings.train_data_root / dataset_id
        staging_dir = self.settings.train_data_root / ".staging" / dataset_id
        shards_dir = staging_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)

        shard_entries: list[dict[str, Any]] = []
        total_shard_bytes = 0

        try:
            shard_idx = 0
            current_bytes = 0
            tf: tarfile.TarFile | None = None
            current_tar_path: Path | None = None

            def _open_new_shard() -> tuple[tarfile.TarFile, Path]:
                nonlocal shard_idx
                tar_path = shards_dir / f"shard_{shard_idx:03d}.tar"
                shard_idx += 1
                # Uncompressed POSIX tar (zero gzip CPU overhead; preserves original image bytes & format)
                return tarfile.open(tar_path, "w"), tar_path

            def _close_shard() -> None:
                nonlocal tf, current_tar_path, total_shard_bytes
                if tf is not None and current_tar_path is not None:
                    tf.close()
                    size = current_tar_path.stat().st_size
                    total_shard_bytes += size
                    shard_entries.append(
                        {
                            "rel_path": f"shards/{current_tar_path.name}",
                            "size": size,
                            "sha256": _sha256_file(current_tar_path),
                        }
                    )
                    tf = None
                    current_tar_path = None

            for idx, item in enumerate(export_items, start=1):
                if tf is None or current_bytes >= target_shard_bytes:
                    _close_shard()
                    tf, current_tar_path = _open_new_shard()
                    current_bytes = 0

                stem = f"{idx:06d}"
                img_path = Path(item["image_path"])
                try:
                    self._verify_image_path(img_path)
                    img_bytes = img_path.read_bytes()
                except (OSError, ValueError, RuntimeError) as error:
                    raise ServiceError(409, "预览中的图片已删除或不可读取，请重新进行质检预览") from error
                img_sha = hashlib.sha256(img_bytes).hexdigest()
                if img_sha != item["file_sha256"]:
                    raise ServiceError(409, "图片内容与标注集合不一致，请核对原图并重新进行质检预览")

                # 1. Original image bytes preserving original extension (.png / .jpg / .webp)
                img_info = tarfile.TarInfo(name=f"{stem}{item['ext']}")
                img_info.size = len(img_bytes)
                tf.addfile(img_info, io.BytesIO(img_bytes))

                # 2. Clean caption .txt
                txt_bytes = item["caption"].encode("utf-8")
                txt_info = tarfile.TarInfo(name=f"{stem}.txt")
                txt_info.size = len(txt_bytes)
                tf.addfile(txt_info, io.BytesIO(txt_bytes))

                # 3. Structured metadata .json
                meta_bytes = json.dumps(
                    {
                        "id": stem,
                        "caption": item["caption"],
                        "width": item["width"],
                        "height": item["height"],
                        "ext": item["ext"],
                        "sha256": img_sha,
                        "source_path": item["image_path"],
                        "collection_id": item["collection_id"],
                        "item_id": item["item_id"],
                        "revision": item["revision"],
                        "tags": item["tags"],
                        "phash": item["phash"],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                meta_info = tarfile.TarInfo(name=f"{stem}.json")
                meta_info.size = len(meta_bytes)
                tf.addfile(meta_info, io.BytesIO(meta_bytes))

                current_bytes += len(img_bytes) + len(txt_bytes) + len(meta_bytes)

            _close_shard()

            manifest_sha256 = _manifest_revision(shard_entries)

            manifest = {
                "id": dataset_id,
                "display_name": display_name,
                "collection_ids": snapshot.collection_ids,
                "revision_sha256": manifest_sha256,
                "sample_count": len(export_items),
                "shard_count": len(shard_entries),
                "total_bytes": total_shard_bytes,
                "trigger_word": snapshot.filter_rules.trigger_word,
                "filter_rules": snapshot.filter_rules.to_dict(),
                "files": shard_entries,
            }
            (staging_dir / "id.txt").write_text(f"{dataset_id}\n", encoding="utf-8")
            (staging_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (staging_dir / ".verified").write_text(f"{manifest_sha256}\n", encoding="utf-8")

            mount_dir.parent.mkdir(parents=True, exist_ok=True)
            exported = self.training_repo.create_exported_dataset(
                {
                    "id": dataset_id,
                    "display_name": display_name,
                    "source_task_ids": snapshot.source_task_ids,
                    "collection_ids": snapshot.collection_ids,
                    "trigger_word": snapshot.filter_rules.trigger_word,
                    "filter_rules": snapshot.filter_rules.to_dict(),
                    "sample_count": len(export_items),
                    "shard_count": len(shard_entries),
                    "total_bytes": total_shard_bytes,
                    "mount_dir": str(mount_dir),
                    "manifest_sha256": manifest_sha256,
                },
                source_revision=snapshot.source_revision,
                publish=self._publish(staging_dir, mount_dir),
            )
        except Exception:
            if tf is not None:
                tf.close()
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Consume snapshot after successful export
        self._snapshots.pop(snapshot.snapshot_id, None)
        return exported
