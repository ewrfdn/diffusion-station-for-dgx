"""Read-only WebDataset index shared by the agent and the staged container runner.

Keep this file standalone. The runner extracts only pending images into its own
temporary directory, while both processes hash the same complete logical CSV.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tarfile
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import TextIO

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


@dataclass(frozen=True)
class TarSample:
    image: str
    prompt: str
    sample_id: str
    tar_path: Path
    offset_data: int
    size: int
    sha256: str


@dataclass(frozen=True)
class DatasetViewResult:
    sample_count: int
    csv_sha256: list[str]
    shards: list[list[TarSample]]


def _check_archive(path: Path) -> None:
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular tar archive: {path}")


def _check_filename(name: str) -> None:
    # The exporter only emits flat names. Never flatten two paths onto one sample.
    if not name or name in {".", ".."} or any(c in name for c in ("/", "\\", ":")):
        raise ValueError(f"Unsafe tar member path: {name!r}")


def _read_samples(dataset_dir: Path) -> list[TarSample]:
    shards_dir = dataset_dir / "shards"
    if dataset_dir.is_symlink() or shards_dir.is_symlink():
        raise ValueError(f"Unexpected link in dataset path: {shards_dir}")
    tar_paths = sorted(shards_dir.glob("*.tar"))
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found under {shards_dir}")

    images: dict[str, tuple[str, Path, int, int]] = {}
    captions: dict[str, str] = {}
    metadata: dict[str, tuple[str, str]] = {}
    for path in tar_paths:
        _check_archive(path)
        # Byte offsets are usable only for uncompressed, non-sparse members.
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                _check_filename(member.name)
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse() or member.size < 0:
                    raise ValueError(f"Expected a regular tar member: {member.name!r}")
                name = Path(member.name)
                stem, ext = name.stem, name.suffix.lower()
                if ext in IMAGE_EXTS:
                    if stem in images:
                        raise ValueError(f"Duplicate image for sample {stem}")
                    images[stem] = (f"images/{member.name}", path, member.offset_data, member.size)
                    continue
                if ext not in (".txt", ".json"):
                    continue
                if stem in (captions if ext == ".txt" else metadata):
                    raise ValueError(f"Duplicate {ext} for sample {stem}")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read tar member: {member.name!r}")
                with stream:
                    text = stream.read().decode("utf-8")
                if ext == ".txt":
                    captions[stem] = text.strip()
                else:
                    meta = json.loads(text)
                    if not isinstance(meta, dict):
                        raise ValueError(f"Invalid metadata for sample {stem}")
                    prompt = meta.get("caption")
                    digest = meta.get("sha256", "")
                    if not isinstance(digest, str) or (digest and not re.fullmatch(r"[0-9a-fA-F]{64}", digest)):
                        raise ValueError(f"Invalid image SHA-256 for sample {stem}")
                    metadata[stem] = (prompt.strip() if isinstance(prompt, str) else "", digest.lower())

    samples = []
    for stem in sorted(images):
        fallback, sha256 = metadata.get(stem, ("", ""))
        prompt = captions.get(stem, fallback)
        if prompt:
            image, path, offset, size = images[stem]
            samples.append(TarSample(image, prompt, stem, path, offset, size, sha256))
    return samples


def write_csv(samples: list[TarSample], stream: TextIO) -> None:
    """Write the v1 CSV including its header. Open the stream with newline=""."""
    writer = csv.writer(stream)
    writer.writerow(["image", "prompt", "sample_id"])
    writer.writerows((s.image, s.prompt, s.sample_id) for s in samples)


def _csv_sha256(samples: list[TarSample]) -> str:
    with io.StringIO(newline="") as stream:
        write_csv(samples, stream)
        return hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()


def build_diffsynth_sharded_csv_view(dataset_dir: Path, num_shards: int) -> DatasetViewResult:
    """Reconstruct the original shard order and CSV identities without writing any files."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    samples = _read_samples(dataset_dir)
    shards = [samples[rank::num_shards] for rank in range(num_shards)]
    return DatasetViewResult(len(samples), [_csv_sha256(shard) for shard in shards], shards)


def extract_images(samples: list[TarSample], destination: Path) -> None:
    """Copy selected image byte ranges once per archive, verifying available image hashes."""
    images_dir = destination / "images"
    if destination.is_symlink() or images_dir.is_symlink():
        raise ValueError("Unexpected link in image destination")
    images_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(samples, key=lambda s: (s.tar_path, s.offset_data))
    for path, group in groupby(ordered, key=lambda s: s.tar_path):
        _check_archive(path)
        with path.open("rb") as archive:
            for sample in group:
                name = Path(sample.image).name
                _check_filename(name)
                if sample.image != f"images/{name}" or Path(name).suffix.lower() not in IMAGE_EXTS:
                    raise ValueError(f"Unsafe image path: {sample.image!r}")
                if sample.offset_data < 0 or sample.size <= 0:
                    raise ValueError(f"Invalid byte range for {name}")
                archive.seek(sample.offset_data)
                remaining = sample.size
                digest = hashlib.sha256() if sample.sha256 else None
                target = images_dir / name
                output = target.open("xb")
                try:
                    with output:
                        while remaining:
                            chunk = archive.read(min(remaining, 1024 * 1024))
                            if not chunk:
                                raise ValueError(f"Truncated image data for {name}")
                            if digest is not None:
                                digest.update(chunk)
                            output.write(chunk)
                            remaining -= len(chunk)
                    if digest is not None and digest.hexdigest() != sample.sha256:
                        raise ValueError(f"Image SHA-256 mismatch for {name}")
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
