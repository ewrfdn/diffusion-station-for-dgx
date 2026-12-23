"""Read-only inspection of local DiffSynth feature shards on either node."""
from __future__ import annotations

import os
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path

from .models import PrecacheShardRequest, PrecacheShardStatus
from .plugins.backends.precache_runner import feature_receipt

_INDEX = re.compile(r"(0|[1-9][0-9]*)\.pth")


def _valid_torch_archive(path: Path, cache_key: str | None = None) -> bool:
    """Check the uncompressed torch.save container and all CRCs without unpickling."""
    try:
        if cache_key:
            marker = path.with_name(path.name + ".sha256")
            if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 256:
                return False
            return marker.read_bytes() == feature_receipt(path, cache_key)
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if not entries:
                return False
            prefix = entries[0].filename.partition("/")[0] + "/"
            sizes = {}
            for entry in entries:
                if not entry.filename.startswith(prefix) or entry.compress_type != zipfile.ZIP_STORED:
                    return False
                sizes[entry.filename[len(prefix):]] = entry.file_size
            if len(sizes) != len(entries) or not sizes.get("data.pkl") or not sizes.get("version"):
                return False
            if not any(size and re.fullmatch(r"data/[0-9]+", name) for name, size in sizes.items()):
                return False
            return archive.testzip() is None
    except (FileNotFoundError, zipfile.BadZipFile, EOFError, RuntimeError, ValueError):
        # An interrupted torch.save can leave a truncated file or missing central directory.
        return False


def _features(directory: Path) -> Iterator[tuple[Path, os.DirEntry[str]]]:
    try:
        entries = os.scandir(directory)
    except FileNotFoundError:
        return
    with entries:
        for entry in entries:
            if entry.is_symlink():
                raise ValueError(f"Unexpected symlink in precache shard: {entry.name}")
            if entry.is_dir(follow_symlinks=False):
                yield from _features(Path(entry.path))
            elif entry.name.endswith(".pth") and entry.is_file(follow_symlinks=False):
                yield directory, entry


def inspect_precache_shard(cache_root: Path, req: PrecacheShardRequest) -> PrecacheShardStatus:
    """Count filenames during encoding, and only read tensor data when verifying a shard."""
    cache_dir = cache_root / req.feature_cache_id
    shard_dir = cache_dir / f"shard_{req.rank}"
    feature_dir = shard_dir / "0"
    prompt = cache_dir / "empty_prompt_embed.pt"
    if cache_dir.is_symlink() or shard_dir.is_symlink() or prompt.is_symlink():
        raise ValueError("Refusing to inspect a symlinked cache path")

    valid: list[int] = []
    invalid: list[int] = []
    completed = unexpected = 0
    for directory, entry in _features(shard_dir):
        match = _INDEX.fullmatch(entry.name)
        if directory != feature_dir or not match or int(match[1]) >= req.expected_count:
            # Training recursively loads every .pth in a shard, including stale extras.
            unexpected += 1
            continue
        if req.verify:
            index = int(match[1])
            if not _valid_torch_archive(Path(entry.path), req.cache_key):
                invalid.append(index)
                continue
            valid.append(index)
        completed += 1

    return PrecacheShardStatus(
        completed=completed,
        valid_indices=sorted(valid) if req.verify else None,
        invalid_indices=sorted(invalid),
        unexpected_count=unexpected,
        empty_prompt_ready=(req.rank == 0 and prompt.is_file()
                            and (not req.verify or _valid_torch_archive(prompt, req.cache_key))),
    )
