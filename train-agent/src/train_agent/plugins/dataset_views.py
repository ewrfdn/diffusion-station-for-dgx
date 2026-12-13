from __future__ import annotations

import csv
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

from .backend_base import DatasetViewResult


IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _safe_extract_member(tf: tarfile.TarFile, member: tarfile.TarInfo, dest: Path) -> None:
    if not member.isfile():
        return
    name = Path(member.name).name
    if not name or name in (".", ".."):
        return
    out_path = dest / name
    src = tf.extractfile(member)
    if src is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with src, out_path.open("wb") as handle:
        while chunk := src.read(1024 * 1024):
            handle.write(chunk)


def unpack_webdataset_shards(dataset_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Deterministically unpack WebDataset .tar shards into dataset_dir/unpacked without transcoding."""
    shards_dir = dataset_dir / "shards"
    tar_files = sorted(shards_dir.glob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar shards found under {shards_dir}")

    unpacked_dir = dataset_dir / "unpacked"
    images_dir = unpacked_dir / "images"
    manifest_jsonl = unpacked_dir / "canonical_manifest.jsonl"
    marker = unpacked_dir / ".unpacked_rev"

    manifest_path = dataset_dir / "manifest.json"
    expected_rev = ""
    if manifest_path.is_file():
        expected_rev = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("revision_sha256") or "")

    if marker.is_file() and manifest_jsonl.is_file() and marker.read_text(encoding="utf-8").strip() == expected_rev:
        records = [
            json.loads(line)
            for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return unpacked_dir, records

    images_dir.mkdir(parents=True, exist_ok=True)
    staged_by_stem: dict[str, dict[str, Any]] = {}

    for tar_path in tar_files:
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                stem = Path(fname).stem
                ext = Path(fname).suffix.lower()
                bucket = staged_by_stem.setdefault(stem, {"id": stem})
                if ext in IMAGE_EXTS:
                    _safe_extract_member(tf, member, images_dir)
                    bucket["image"] = f"images/{fname}"
                elif ext == ".txt":
                    raw_f = tf.extractfile(member)
                    if raw_f is not None:
                        bucket["caption"] = raw_f.read().decode("utf-8").strip()
                elif ext == ".json":
                    raw_f = tf.extractfile(member)
                    if raw_f is not None:
                        meta = json.loads(raw_f.read().decode("utf-8"))
                        if isinstance(meta, dict):
                            bucket.setdefault("w", meta.get("width"))
                            bucket.setdefault("h", meta.get("height"))
                            bucket.setdefault("sha256", meta.get("sha256", ""))
                            if "caption" not in bucket and isinstance(meta.get("caption"), str):
                                bucket["caption"] = meta["caption"].strip()

    records: list[dict[str, Any]] = []
    for stem in sorted(staged_by_stem.keys()):
        item = staged_by_stem[stem]
        if "image" not in item or not item.get("caption"):
            continue
        if not item.get("sha256"):
            img_path = unpacked_dir / item["image"]
            item["sha256"] = hashlib.sha256(img_path.read_bytes()).hexdigest()
        records.append(
            {
                "id": item["id"],
                "image": item["image"],
                "caption": item["caption"],
                "w": item.get("w"),
                "h": item.get("h"),
                "sha256": item["sha256"],
            }
        )

    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    manifest_jsonl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    marker.write_text(expected_rev, encoding="utf-8")
    return unpacked_dir, records


def build_diffsynth_sharded_csv_view(dataset_dir: Path, num_shards: int) -> DatasetViewResult:
    """Generate deterministic sharded metadata_shard_{rank}.csv files for DiffSynth-Studio."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    unpacked_dir, records = unpack_webdataset_shards(dataset_dir)
    view_dir = unpacked_dir / "views" / "diffsynth_studio"
    view_dir.mkdir(parents=True, exist_ok=True)

    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for idx, rec in enumerate(records):
        buckets[idx % num_shards].append(rec)

    shard_files: list[Path] = []
    for shard_idx, shard_records in enumerate(buckets):
        csv_path = view_dir / f"metadata_shard_{shard_idx}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "prompt", "sample_id"])
            for rec in shard_records:
                writer.writerow([rec["image"], rec["caption"], rec["id"]])
        shard_files.append(csv_path)

    return DatasetViewResult(
        unpacked_dir=unpacked_dir,
        view_dir=view_dir,
        shard_files=shard_files,
        sample_count=len(records),
    )
