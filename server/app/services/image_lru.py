"""Per-source metadata caches. Shared derivatives live on disk, never in these LRUs."""

from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Lock

from ..schemas.image_cache import ImageSource


class ImageLRU:
    """One service-owned cache per image type. Fence readers racing a committed change."""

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
                and previous.catalog_digest == source.catalog_digest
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


def is_archived(row: dict) -> bool:
    gid = row.get("generated_image_id")
    return bool(gid and row.get("file_relpath") == f"generated/{gid}/image.png")
