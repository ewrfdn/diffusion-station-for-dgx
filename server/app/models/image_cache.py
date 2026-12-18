"""Per-source metadata caches. Shared derivatives live on disk, never in these LRUs."""

from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal

ImageType = Literal["frame", "caption", "train_sample", "eval_sample"]
Variant = Literal["original", "thumbnail"]


@dataclass(frozen=True, slots=True)
class ThumbnailIdentity:
    digest: str
    signature: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ImageSource:
    path: Path
    digest: str | None
    owner_id: str
    size: int | None = None
    frame_root: Path | None = None
    verified: tuple[int, ...] | None = None
    thumbnail: ThumbnailIdentity | None = None
    generated_image_id: str | None = None
    retry_count: int = 0
    available: bool = False
    archived: bool = False


def _archived(row: dict) -> bool:
    gid = row.get("generated_image_id")
    return bool(gid and row.get("file_relpath") == f"generated/{gid}/image.png")


def train_source(row: dict) -> ImageSource:
    return ImageSource(
        Path(row["image_path"]),
        row.get("file_sha256"),
        row["job_id"],
        row.get("file_size_bytes"),
        generated_image_id=row.get("generated_image_id"),
        archived=_archived(row),
        available=row.get("file_state") == "available",
    )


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
        archived=_archived(row),
        available=row.get("file_state") == "available",
    )


def mark_unavailable(repo, source: ImageSource, *, invalid=False):
    if not source.generated_image_id:
        return
    with repo._connect() as db, db:
        db.execute(
            """UPDATE generated_images SET file_state=?,
                         file_relpath=CASE WHEN ? THEN NULL ELSE file_relpath END
                      WHERE id=? AND file_state IN ('unverified','available','missing')
                        AND file_sha256 IS ? AND file_size_bytes IS ?""",
            (
                "invalid" if invalid else "missing",
                invalid,
                source.generated_image_id,
                source.digest,
                source.size,
            ),
        )


def update_sample_identity(
    repo,
    kind: ImageType,
    item_id: str,
    source: ImageSource,
    digest: str,
    size: int,
    dimensions: tuple[int, int],
) -> bool:
    """Do not overwrite a newer Agent result with a stale first-read backfill."""
    if (source.digest is not None and source.digest != digest) or (
        source.size is not None and source.size != size
    ):
        mark_unavailable(repo, source, invalid=True)
        return False
    values = (
        digest,
        size,
        item_id,
        source.owner_id,
        str(source.path),
        source.digest,
        source.size,
        source.generated_image_id,
    )
    with repo._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if kind == "train_sample":
            result = db.execute(
                """UPDATE lora_samples SET file_sha256=?,file_size_bytes=?
                   WHERE id=? AND job_id=? AND image_path=? AND file_sha256 IS ? AND file_size_bytes IS ?
                   AND generated_image_id=?""",
                values,
            )
        elif kind == "eval_sample":
            result = db.execute(
                """UPDATE lora_eval_samples SET file_sha256=?,file_size_bytes=?
                   WHERE id=? AND run_id=? AND image_relpath=? AND file_sha256 IS ? AND file_size_bytes IS ?
                   AND generated_image_id=? AND status='succeeded'""",
                values,
            )
        else:
            raise ValueError("Only generated samples have mutable image metadata")
        if not result.rowcount:
            return False
        updated = db.execute(
            """UPDATE generated_images SET file_state='available',
                file_sha256=?,file_size_bytes=?,file_width=?,file_height=?
            WHERE id=? AND file_state IN ('unverified','available','missing')
              AND file_sha256 IS ? AND file_size_bytes IS ?""",
            (digest, size, *dimensions, source.generated_image_id, source.digest, source.size),
        )
        if not updated.rowcount:
            db.rollback()
            return False
        return True


class ImageLRU:
    """One repository-owned cache per image type. Fence readers racing a committed change."""

    def __init__(self, capacity: int = 200):
        if capacity < 1:
            raise ValueError("Image cache capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[str, ImageSource] = OrderedDict()
        self._generation = 0
        self._lock = Lock()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def get(self, item_id: str | int) -> ImageSource | None:
        key = str(item_id)
        with self._lock:
            source = self._items.get(key)
            if source is not None:
                self._items.move_to_end(key)
            return source

    def remember(self, item_id: str | int, source: ImageSource, generation: int) -> ImageSource | None:
        key = str(item_id)
        with self._lock:
            if self._generation != generation:
                return None
            previous = self._items.get(key)
            if (
                previous
                and previous.verified
                and source.verified is None
                and previous.path == source.path
                and previous.owner_id == source.owner_id
                and previous.generated_image_id == source.generated_image_id
                and previous.archived == source.archived
                and previous.frame_root == source.frame_root
                and previous.digest == source.digest
                and source.size in (None, previous.size)
            ):
                source = previous
            self._items[key] = source
            self._items.move_to_end(key)
            if len(self._items) > self.capacity:
                self._items.popitem(last=False)
            return source

    def forget(self, item_id: str | int) -> None:
        with self._lock:
            self._generation += 1
            self._items.pop(str(item_id), None)

    def _remove(self, matches: Callable[[ImageSource], bool]) -> None:
        with self._lock:
            self._generation += 1
            for key in [key for key, source in self._items.items() if matches(source)]:
                del self._items[key]

    def forget_owner(self, owner_id: str) -> None:
        self._remove(lambda source: source.owner_id == owner_id)

    def forget_paths(self, paths: Iterable[Path]) -> None:
        changed = set(paths)
        self._remove(lambda source: source.path in changed)

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._items.clear()
