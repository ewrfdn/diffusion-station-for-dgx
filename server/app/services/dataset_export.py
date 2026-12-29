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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Any
from uuid import uuid4

from PIL import Image

from ..config import Settings
from ..schemas.dataset_export import ExportFilterRules, PreviewSnapshot
from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.paths import IMAGE_EXTENSIONS, is_link
from .caption_items import CaptionItemService
from .directories import STAGING_PREFIX, is_staging_directory
from .tasks import TaskDataService
from .training import TrainingService

logger = logging.getLogger("uvicorn.error")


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


def _verify_export(folder: Path, dataset: dict[str, Any], *, verify_hashes: bool = False) -> None:
    preference = dataset.get("purpose") == "preference"
    directories = {"shards", "unpacked"}
    required = {"id.txt", ".verified", "manifest.json", "shards"}
    if preference:
        directories.add("versions")
        required.add("versions")
    entries = _checked_entries(folder, directories)
    if entries - {"unpacked"} != required:
        raise ValueError("unexpected export layout")
    if preference:
        versions = {v["id"] + ".tar": v["archive_sha256"] for v in dataset["preference_versions"]}
        versions.update({v["id"] + ".masks.tar": v["masks_sha256"]
                         for v in dataset["preference_versions"] if "masks_sha256" in v})
        if not versions or _checked_entries(folder / "versions", set()) != set(versions):
            raise ValueError("unexpected preference versions")
        for name, digest in versions.items():
            if (not re.fullmatch(r"pv_[0-9]{8}_[0-9a-f]{8}(?:\.masks)?\.tar", name)
                    or file_hash(folder / "versions" / name) != digest):
                raise ValueError("preference version mismatch")
    revision = dataset["manifest_sha256"]
    if ((folder / "id.txt").read_text(encoding="utf-8").strip() != dataset["id"]
            or (folder / ".verified").read_text(encoding="utf-8").strip() != revision):
        raise ValueError("export marker mismatch")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("revision_sha256") != revision
            or manifest.get("purpose", "sft") != dataset.get("purpose", "sft")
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
                or (shards / name).stat().st_size != entry["size"]
                or (verify_hashes and file_hash(shards / name) != entry["sha256"])):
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
        training: TrainingService,
        task_data: TaskDataService | None = None,
        caption_items: CaptionItemService | None = None,
    ) -> None:
        self.settings = settings
        self.training = training
        self.task_data = task_data
        self.caption_items = caption_items
        self._snapshots: dict[str, PreviewSnapshot] = {}

    def delete_dataset(self, dataset_id: str) -> None:
        try:
            self.training.exported_datasets.delete(dataset_id, self._stage_dataset_deletion)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise ServiceError(409, "数据集路径、导出标记或文件清单异常，已取消删除") from exc
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not delete exported dataset %s", dataset_id)
            raise ServiceError(409, "无法删除数据集，请检查导出文件、目录权限或文件占用后重试") from exc

    def verify_preference_pool(self, dataset: dict[str, Any]) -> Path:
        folder = self._dataset_folder(dataset)
        try:
            if is_link(folder) or folder.resolve(strict=True) != folder or folder.is_mount():
                raise ValueError("unsafe preference dataset")
            _verify_export(folder, dataset, verify_hashes=True)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise ServiceError(409, "RL 数据集的分片或配对清单缺失或已变化，请核对导出文件") from exc
        return folder

    def _dataset_folder(self, dataset: dict[str, Any]) -> Path:
        root = self.settings.train_data_root
        dataset_id = dataset["id"]
        if (not re.fullmatch(r"ds_[0-9]{8}_[0-9a-f]{8}", dataset_id)
                or not root.is_absolute() or root == root.parent or is_link(root) or root.resolve() != root):
            raise ServiceError(409, "数据集根目录或编号异常")
        folder = root / dataset_id
        if dataset["mount_dir"] != str(folder):
            raise ServiceError(409, "数据集路径异常")
        return folder

    @contextmanager
    def _stage_dataset_deletion(self, dataset: dict[str, Any]) -> Iterator[None]:
        root = self.settings.train_data_root
        dataset_id = dataset["id"]
        folder = self._dataset_folder(dataset)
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

        sources, rows, revision = self.training.exported_datasets.export_sources(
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
                requested, _, revision = self.training.exported_datasets.export_sources(
                    collection_ids or [], source_task_ids or [], source_dirs or [],
                )
                if set(requested) != set(snapshot.collection_ids) or revision != snapshot.source_revision:
                    raise ServiceError(409, "选择的集合或标注已变化，请重新进行质检预览")
            else:
                self.training.exported_datasets.check_sources(snapshot.collection_ids, snapshot.source_revision)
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

        with self.staging_area() as staging:
            record = self.write_package(
                staging, display_name, export_items,
                collection_ids=snapshot.collection_ids,
                filter_rules=snapshot.filter_rules.to_dict(),
                target_shard_bytes=target_shard_bytes,
            )
            exported = self.training.exported_datasets.create(
                {**record, "source_task_ids": snapshot.source_task_ids},
                source_revision=snapshot.source_revision,
                publish=self._publish(staging, Path(record["mount_dir"])),
            )

        self._snapshots.pop(snapshot.snapshot_id, None)
        return exported

    @contextmanager
    def staging_area(self) -> Iterator[Path]:
        root = self.settings.train_data_root / ".staging"
        root.mkdir(parents=True, exist_ok=True)
        if is_link(root) or root.resolve() != root:
            raise ServiceError(409, "数据集暂存目录不可用")
        with tempfile.TemporaryDirectory(dir=root, prefix=STAGING_PREFIX) as folder:
            # Publish a normal umask-controlled directory, not the private temporary parent.
            staging = Path(folder) / "dataset"
            staging.mkdir()
            yield staging

    @staticmethod
    def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    def _write_sample(self, archive: tarfile.TarFile, stem: str, item: dict[str, Any]) -> int:
        path = Path(item["image_path"])
        try:
            self._verify_image_path(path)
            image = path.read_bytes()
        except (OSError, ValueError, RuntimeError) as exc:
            raise ServiceError(409, f"样本 {stem} 的图片已删除或不可读取，请重新预览") from exc
        digest = hashlib.sha256(image).hexdigest()
        if digest != item["file_sha256"]:
            raise ServiceError(409, f"样本 {stem} 的图片摘要不一致，请核对原图并重新预览")

        if "candidate_id" in item:
            # Both sides have to decode to the size captured at generation time.
            try:
                with Image.open(io.BytesIO(image)) as im:
                    if im.format != "PNG" or im.size != (item["width"], item["height"]):
                        raise ValueError("unexpected format or size")
                    im.load()
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise ServiceError(409, f"候选图 {item['candidate_id']} 解码失败或尺寸不匹配") from exc
            source = {k: item[k] for k in ("group_id", "prompt_item_id", "candidate_id", "pair_id", "prompt_sha256")}
            source["item_id"] = item["candidate_id"]
        else:
            source = {"source_path": item["image_path"]}
            source.update({k: item[k] for k in ("collection_id", "item_id", "revision", "tags", "phash")})

        return self.add_sample(archive, stem, item, image, source)

    def add_sample(self, archive: tarfile.TarFile, stem: str, item: dict, image: bytes, source: dict) -> int:
        caption = item["caption"].encode("utf-8")
        metadata = json.dumps({
            "id": stem, "caption": item["caption"], "width": item["width"], "height": item["height"],
            "ext": item["ext"], "sha256": item["file_sha256"], **source,
        }, ensure_ascii=False).encode("utf-8")
        self.add_bytes(archive, stem + item["ext"], image)
        self.add_bytes(archive, stem + ".txt", caption)
        self.add_bytes(archive, stem + ".json", metadata)
        return len(image) + len(caption) + len(metadata)

    def write_package(
        self, staging: Path, display_name: str, items: list[dict[str, Any]], *,
        collection_ids: list[str], filter_rules: dict[str, Any], target_shard_bytes: int,
        preference: bool = False,
        sample_writer: Callable[[tarfile.TarFile, str, dict], int] | None = None,
    ) -> dict[str, Any]:
        """Write the same uncompressed WebDataset for ordinary captions and frozen DPO pairs."""
        dataset_id = make_id("ds")
        shards = staging / "shards"
        shards.mkdir()
        entries = []
        index = 0
        unit = 2 if preference else 1
        write_sample = sample_writer or self._write_sample
        if not items or len(items) % unit:
            raise ValueError("empty or incomplete dataset")
        while index < len(items):
            path = shards / f"shard_{len(entries):03d}.tar"
            size = 0
            with tarfile.open(path, "w") as archive:
                # Roll over only between pairs, even when the last pair exceeds the soft limit.
                while index < len(items) and (not size or size < target_shard_bytes):
                    for _ in range(unit):
                        item = items[index]
                        index += 1
                        stem = f"{index:06d}"
                        size += write_sample(archive, stem, item)
                        if preference:
                            item["sample_id"] = stem
            entries.append({"rel_path": f"shards/{path.name}", "size": path.stat().st_size, "sha256": file_hash(path)})

        revision = _manifest_revision(entries)
        common = {
            "id": dataset_id, "display_name": display_name, "collection_ids": collection_ids,
            "sample_count": len(items), "shard_count": len(entries),
            "total_bytes": sum(entry["size"] for entry in entries),
            "trigger_word": filter_rules.get("trigger_word", ""), "filter_rules": filter_rules,
        }
        manifest = {**common, "revision_sha256": revision, "files": entries}
        if preference:
            manifest["purpose"] = "preference"
        (staging / "id.txt").write_text(f"{dataset_id}\n", encoding="utf-8")
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (staging / ".verified").write_text(f"{revision}\n", encoding="utf-8")
        return {
            **common, "mount_dir": str(self.settings.train_data_root / dataset_id), "manifest_sha256": revision,
        }
