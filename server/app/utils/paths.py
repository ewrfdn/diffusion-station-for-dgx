"""Shared checks for filesystem traversal."""

from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def raise_walk_error(error: OSError) -> None:
    raise error
