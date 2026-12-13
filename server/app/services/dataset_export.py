from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from ..config import Settings
from ..models.captions import CaptionRepository, normalize_path_key
from ..models.tasks import TaskRepository
from ..models.training import TrainingRepository, make_id
from .captioning import IMAGE_EXTENSIONS, _read_sidecar_object
from .directories import is_staging_directory
from .errors import ServiceError
from .result_files import is_link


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


@dataclass(frozen=True)
class _ExportSource:
    root: Path
    soft_deleted_paths: frozenset[str]


@dataclass
class PreviewSnapshot:
    snapshot_id: str
    created_at: float
    source_task_ids: list[str]
    source_dirs: list[str]
    extra_source_dirs: list[str]
    filter_rules: ExportFilterRules
    items: list[dict[str, Any]]
    rejected_counts: dict[str, int]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _apply_trigger_word(caption: str, trigger_word: str) -> str:
    cleaned = caption.strip()
    tw = trigger_word.strip()
    if not tw:
        return cleaned
    if cleaned.startswith(tw):
        return cleaned
    return f"{tw}{cleaned}" if tw.endswith(("，", ",", " ")) else f"{tw}，{cleaned}"


class DatasetExportService:
    """Disk-truth dataset QA preview and uncompressed WebDataset .tar sharding exporter."""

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

    def _resolve_sources(
        self, source_task_ids: list[str], source_dirs: list[str]
    ) -> tuple[list[_ExportSource], list[str]]:
        task_dirs_order: list[str] = []
        task_dir_paths: dict[str, Path] = {}
        task_dir_ids: dict[str, list[str]] = {}

        if source_task_ids and self.task_repo is not None:
            for tid in source_task_ids:
                task = self.task_repo.get(tid)
                if task is None:
                    raise ServiceError(404, f"标注任务不存在：{tid}")
                if task.deletion_pending:
                    raise ServiceError(409, f"标注任务正在删除，无法导出：{tid}")
                raw = task.result_dir or task.input_dir
                p = Path(raw).expanduser().resolve()
                if not p.is_dir():
                    raise ServiceError(404, f"标注任务目录不存在：{p}")
                dir_key = normalize_path_key(p)
                if dir_key not in task_dir_paths:
                    task_dirs_order.append(dir_key)
                    task_dir_paths[dir_key] = p
                    task_dir_ids[dir_key] = []
                task_dir_ids[dir_key].append(tid)

        sources: list[_ExportSource] = []
        seen_dir_keys: set[str] = set()
        for dir_key in task_dirs_order:
            seen_dir_keys.add(dir_key)
            soft_deleted = (
                frozenset(self.caption_repo.get_soft_deleted_paths_for_tasks(task_dir_ids[dir_key]))
                if self.caption_repo is not None
                else frozenset()
            )
            sources.append(_ExportSource(root=task_dir_paths[dir_key], soft_deleted_paths=soft_deleted))

        extra_dirs: list[Path] = []
        for raw_dir in source_dirs:
            if not raw_dir.strip():
                continue
            p = Path(raw_dir).expanduser().resolve()
            if not p.is_dir():
                raise ServiceError(404, f"导出源目录不存在：{p}")
            dir_key = normalize_path_key(p)
            if dir_key not in seen_dir_keys:
                seen_dir_keys.add(dir_key)
                extra_dirs.append(p)

        if extra_dirs:
            extra_soft_deleted = (
                frozenset(self.caption_repo.get_soft_deleted_paths_for_dirs(extra_dirs))
                if self.caption_repo is not None
                else frozenset()
            )
            for p in extra_dirs:
                sources.append(_ExportSource(root=p, soft_deleted_paths=extra_soft_deleted))

        if not sources:
            raise ServiceError(400, "请至少选择一个已完成标注的任务或目录")
        return sources, [str(p) for p in extra_dirs]

    def _scan_disk_truth(
        self,
        sources: list[_ExportSource],
        rules: ExportFilterRules,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Scan disk images + sidecar .json and combine with DB soft-delete filtering."""
        seen_paths: set[str] = set()
        valid_items: list[dict[str, Any]] = []
        rejected: dict[str, int] = {
            "soft_deleted": 0,
            "missing_sidecar": 0,
            "invalid_sidecar": 0,
            "empty_or_short_caption": 0,
            "too_long_caption": 0,
            "refusal_or_blacklist": 0,
            "unreadable_or_small_image": 0,
            "duplicate_path": 0,
        }

        for source in sources:
            root = source.root
            soft_deleted_paths = source.soft_deleted_paths
            for current_root, subdirs, filenames in os.walk(root):
                subdirs[:] = sorted(
                    d for d in subdirs if not is_staging_directory(d) and not is_link(Path(current_root) / d)
                )
                cur = Path(current_root)
                for fname in sorted(filenames):
                    img_path = cur / fname
                    if img_path.suffix.lower() not in IMAGE_EXTENSIONS or is_link(img_path) or not img_path.is_file():
                        continue
                    resolved_str = str(img_path.resolve())
                    norm_key = normalize_path_key(resolved_str)
                    if norm_key in seen_paths:
                        rejected["duplicate_path"] += 1
                        continue
                    seen_paths.add(norm_key)

                    if norm_key in soft_deleted_paths:
                        rejected["soft_deleted"] += 1
                        continue

                    sidecar = img_path.with_suffix(".json")
                    try:
                        parsed = _read_sidecar_object(sidecar)
                    except ValueError:
                        rejected["invalid_sidecar"] += 1
                        continue
                    if parsed is None:
                        rejected["missing_sidecar"] += 1
                        continue

                    raw_caption = parsed.get("caption")
                    if not isinstance(raw_caption, str) or len(raw_caption.strip()) < rules.min_caption_chars:
                        rejected["empty_or_short_caption"] += 1
                        continue
                    caption = _apply_trigger_word(raw_caption, rules.trigger_word)
                    if len(caption) > rules.max_caption_chars:
                        rejected["too_long_caption"] += 1
                        continue

                    lower_cap = caption.lower()
                    if any(phrase.lower() in lower_cap for phrase in rules.refusal_phrases if phrase) or any(
                        word.lower() in lower_cap for word in rules.blacklist_words if word
                    ):
                        rejected["refusal_or_blacklist"] += 1
                        continue

                    try:
                        with Image.open(img_path) as im:
                            width, height = im.size
                    except OSError:
                        rejected["unreadable_or_small_image"] += 1
                        continue
                    if width < rules.min_width or height < rules.min_height:
                        rejected["unreadable_or_small_image"] += 1
                        continue

                    valid_items.append(
                        {
                            "image_path": resolved_str,
                            "ext": img_path.suffix.lower(),
                            "caption": caption,
                            "width": width,
                            "height": height,
                            "file_size": img_path.stat().st_size,
                        }
                    )

        valid_items.sort(key=lambda item: item["image_path"])
        return valid_items, rejected

    def preview_export(
        self,
        *,
        source_task_ids: list[str],
        source_dirs: list[str],
        rules: ExportFilterRules,
    ) -> dict[str, Any]:
        # Evict expired in-memory snapshots older than 1 hour
        cutoff = time.time() - 3600
        for sid in [k for k, v in self._snapshots.items() if v.created_at < cutoff]:
            self._snapshots.pop(sid, None)

        sources, extra_source_dirs = self._resolve_sources(source_task_ids, source_dirs)
        items, rejected = self._scan_disk_truth(sources, rules)
        snapshot_id = f"prev_{uuid4().hex[:12]}"
        self._snapshots[snapshot_id] = PreviewSnapshot(
            snapshot_id=snapshot_id,
            created_at=time.time(),
            source_task_ids=list(source_task_ids),
            source_dirs=[str(s.root) for s in sources],
            extra_source_dirs=extra_source_dirs,
            filter_rules=rules,
            items=items,
            rejected_counts=rejected,
        )
        total_bytes = sum(item["file_size"] for item in items)
        return {
            "preview_snapshot_id": snapshot_id,
            "valid_count": len(items),
            "rejected_counts": rejected,
            "estimated_total_bytes": total_bytes,
            "sample_preview": items[:20],
        }

    def _current_soft_deleted_for_snapshot(self, snapshot: PreviewSnapshot) -> set[str]:
        if self.caption_repo is None:
            return set()
        deleted: set[str] = set()
        if snapshot.source_task_ids:
            deleted.update(self.caption_repo.get_soft_deleted_paths_for_tasks(snapshot.source_task_ids))
        if snapshot.extra_source_dirs:
            extra_paths = [Path(d) for d in snapshot.extra_source_dirs]
            deleted.update(self.caption_repo.get_soft_deleted_paths_for_dirs(extra_paths))
        return deleted

    def execute_export(
        self,
        *,
        display_name: str,
        preview_snapshot_id: str | None = None,
        source_task_ids: list[str] | None = None,
        source_dirs: list[str] | None = None,
        rules: ExportFilterRules | None = None,
        target_shard_bytes: int = 768 * 1024 * 1024,
    ) -> dict[str, Any]:
        snapshot: PreviewSnapshot | None = None
        if preview_snapshot_id:
            snapshot = self._snapshots.get(preview_snapshot_id)
            if snapshot is None:
                raise ServiceError(404, "质检预览快照已过期，请重新点击「质检预览」")
        else:
            res = self.preview_export(
                source_task_ids=source_task_ids or [],
                source_dirs=source_dirs or [],
                rules=rules or ExportFilterRules(),
            )
            snapshot = self._snapshots[res["preview_snapshot_id"]]

        # Re-check DB soft-delete state right before packing so items soft-deleted after preview never leak.
        latest_soft_deleted = self._current_soft_deleted_for_snapshot(snapshot)
        export_items = [
            item
            for item in snapshot.items
            if normalize_path_key(item["image_path"]) not in latest_soft_deleted
        ]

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
                img_bytes = img_path.read_bytes()
                img_sha = hashlib.sha256(img_bytes).hexdigest()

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
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                meta_info = tarfile.TarInfo(name=f"{stem}.json")
                meta_info.size = len(meta_bytes)
                tf.addfile(meta_info, io.BytesIO(meta_bytes))

                current_bytes += len(img_bytes) + len(txt_bytes) + len(meta_bytes)

            _close_shard()

            rev_source = json.dumps(
                [(e["rel_path"], e["size"], e["sha256"]) for e in shard_entries],
                separators=(",", ":"),
            ).encode("utf-8")
            manifest_sha256 = hashlib.sha256(rev_source).hexdigest()

            manifest = {
                "id": dataset_id,
                "display_name": display_name,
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
            staging_dir.rename(mount_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Consume snapshot after successful export
        self._snapshots.pop(snapshot.snapshot_id, None)

        return self.training_repo.create_exported_dataset(
            {
                "id": dataset_id,
                "display_name": display_name,
                "source_task_ids": snapshot.source_task_ids,
                "trigger_word": snapshot.filter_rules.trigger_word,
                "filter_rules": snapshot.filter_rules.to_dict(),
                "sample_count": len(export_items),
                "shard_count": len(shard_entries),
                "total_bytes": total_shard_bytes,
                "mount_dir": str(mount_dir),
                "manifest_sha256": manifest_sha256,
            }
        )
