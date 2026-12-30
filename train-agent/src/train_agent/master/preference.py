"""Freeze the selected direction and original cache partitioning for every training rank."""
from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import tempfile
from pathlib import Path

from ..config import PathsConfig
from ..models import TrainJobSpec
from ..plugins.dataset_views import build_diffsynth_sharded_csv_view
from ..sync import sha256_file, verify_directory_manifest, verify_preference_csvs


def _version_pairs(dataset: Path, spec: TrainJobSpec) -> tuple[bytes, dict[str, bool]]:
    pref = spec.preference
    assert pref is not None
    path = dataset / "versions" / f"{pref.version_id}.tar"
    if (path.parent.is_symlink() or path.is_symlink() or not path.is_file()
            or path.stat().st_size > 32 * 1024 * 1024):
        raise ValueError("Invalid preference archive")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pref.archive_sha256:
        raise ValueError("Preference archive digest mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        def read(name: str) -> bytes:
            member = archive.getmember(name)
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                raise ValueError(f"Invalid preference member {name}")
            with archive.extractfile(member) as stream:
                return stream.read()

        manifest = json.loads(read("manifest.json"))
        pairs = read("pairs.jsonl")
        origins = {}
        digest = manifest.get("files", {}).get("export_items.jsonl")
        if digest:
            mapping = read("export_items.jsonl")
            if hashlib.sha256(mapping).hexdigest() != digest:
                raise ValueError("Preference export mapping digest mismatch")
            for item in map(json.loads, mapping.splitlines()):
                sid = item["sample_id"]
                if sid in origins:
                    raise ValueError("Duplicate sample in preference export mapping")
                origins[sid] = bool(item.get("source_candidate_id"))
            if len(origins) != 2 * pref.pair_count:
                raise ValueError("Incomplete preference export mapping")
    expected = {
        "schema_version": 1, "version_id": pref.version_id, "group_id": pref.group_id,
        "dataset_id": spec.dataset_id, "dataset_manifest_sha256": pref.dataset_manifest_sha256,
        "pair_count": pref.pair_count, "pairs_sha256": pref.pairs_sha256,
        "mask_count": pref.mask_count, "masks_sha256": pref.masks_sha256,
    }
    if (any(manifest.get(k) != v for k, v in expected.items())
            or len(pairs.splitlines()) != pref.pair_count
            or hashlib.sha256(pairs).hexdigest() != pref.pairs_sha256):
        raise ValueError("Preference version does not match the training job")
    return pairs, origins


def _mask_index(path: Path, pairs: bytes, count: int, digest: str) -> dict:
    """Bind each masked pair to one verified byte range in the uncompressed archive."""
    if (path.parent.is_symlink() or path.is_symlink() or not path.is_file()
            or sha256_file(path) != digest):
        raise ValueError("Missing or mismatched Mask DPO archive")
    expected, seen = {}, set()
    for pair in map(json.loads, pairs.splitlines()):
        pid = pair.get("pair_id")
        width, height = pair.get("width"), pair.get("height")
        if (not isinstance(pid, str) or not re.fullmatch("p[0-9]{6}", pid) or pid in seen
                or type(width) is not int or type(height) is not int
                or not 1 <= width <= 8192 or not 1 <= height <= 8192 or width * height > 4096 ** 2):
            raise ValueError(f"Invalid Mask DPO pair ID or dimensions: {pid}")
        seen.add(pid)
        if "mask_sha256" in pair:
            expected[f"{pid}.png"] = pair
    if len(expected) != count:
        raise ValueError("Mask DPO count disagrees with pairs")
    index = {}
    try:
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                pair = expected.pop(member.name, None)
                if (pair is None or member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                        or member.issparse() or not 0 < member.size <= 16 * 1024 * 1024):
                    raise ValueError(f"Unexpected Mask DPO member: {member.name}")
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                if hashlib.sha256(payload).hexdigest() != pair["mask_sha256"]:
                    raise ValueError(f"Mask DPO digest mismatch: {member.name}")
                index[pair["pair_id"]] = {"offset": member.offset_data, "size": member.size}
    except tarfile.TarError as exc:
        raise ValueError("Invalid Mask DPO tar archive") from exc
    if expected:
        raise ValueError("Missing Mask DPO images")
    return index


def _feature_index(paths: PathsConfig, spec: TrainJobSpec) -> dict:
    pref = spec.preference
    assert pref is not None
    cache = paths.cache_root / spec.train_cache_id
    dataset = paths.dataset_root / spec.dataset_id
    marker = json.loads((cache / ".precache.json").read_text(encoding="utf-8"))
    if (cache.is_symlink() or dataset.is_symlink() or marker.get("dataset_purpose") not in (None, "preference")
            or marker.get("cache_key") != pref.cache_key or len(marker["nodes"]) not in (1, 2)
            or (cache / ".verified").read_text(encoding="utf-8").strip() != pref.cache_key):
        raise ValueError("Flow-DPO requires the selected verified preference cache")
    verify_preference_csvs(cache, pref.cache_key)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("id") != spec.dataset_id or manifest.get("purpose") != "preference"
            or manifest.get("revision_sha256") != pref.dataset_manifest_sha256
            or manifest.get("sample_count") != 2 * pref.pair_count):
        raise ValueError("Wrong Flow-DPO dataset or sample count")

    # Regenerate the full CSV view in memory and check it against the archived CSVs.
    # The number of *encoding* workers may differ from the number of training ranks.
    view = build_diffsynth_sharded_csv_view(dataset, len(marker["nodes"]))
    if view.csv_sha256 != marker["csv_sha256"] or view.sample_count != 2 * pref.pair_count:
        raise ValueError("Cached CSV order or prompts differ from the preference dataset")
    samples = {}
    for shard, rows in enumerate(view.shards):
        for row, sample in enumerate(rows):
            path = cache / f"shard_{shard}" / "0" / f"{row}.pth"
            if not path.is_file() or path.resolve() != path.absolute():
                raise ValueError(f"Missing or unsafe cached sample {sample.sample_id}")
            samples[sample.sample_id] = {
                "shard": shard, "row": row, "sha256": sha256_file(path),
                "prompt_sha256": hashlib.sha256(sample.prompt.encode()).hexdigest(),
            }
    return {
        "schema_version": 1, "dataset_id": spec.dataset_id, "train_cache_id": spec.train_cache_id,
        "cache_key": pref.cache_key, "csv_sha256": view.csv_sha256, "samples": samples,
        "archived_csvs": marker.get("dataset_purpose") == "preference",
    }


def prepare_preference(paths: PathsConfig, spec: TrainJobSpec, stage) -> str:
    """Return the exact feature index digest to pass separately to each container."""
    pref = spec.preference
    assert pref is not None
    init = paths.jobs_root / spec.job_id / "init"
    features = _feature_index(paths, spec)
    pairs, origins = _version_pairs(paths.dataset_root / spec.dataset_id, spec)
    masks = paths.dataset_root / spec.dataset_id / "versions" / f"{pref.version_id}.masks.tar"
    if pref.mask_count:
        features["masks"] = _mask_index(masks, pairs, pref.mask_count, pref.masks_sha256)
    elif any("mask_sha256" in pair for pair in map(json.loads, pairs.splitlines())):
        raise ValueError("Mask DPO pairs require a mask archive")
    if spec.resume_mode != "none":
        verify_directory_manifest(init)
        # Legacy snapshots must keep the original index bytes and fingerprint.
        saved = json.loads((init / "pair_index.json").read_bytes())
        if not pref.mask_count and all("is_repair" not in s for s in saved["samples"].values()):
            origins = {}
    if origins:
        if origins.keys() != features["samples"].keys():
            raise ValueError("Preference export and feature sample IDs differ")
        # Imported collections have no candidate provenance. Report them as unknown.
        if not pref.mask_count:
            for sid, origin in origins.items():
                features["samples"][sid]["is_repair"] = origin
    index = json.dumps(features, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(index).hexdigest()
    if spec.resume_mode != "none":
        # Resume against the frozen copies, never a re-export or the resumed Policy.
        frozen = {"pairs.jsonl": pref.pairs_sha256, "pair_index.json": digest,
                  "reference_lora.safetensors": pref.reference_sha256}
        if pref.mask_count:
            frozen["masks.tar"] = pref.masks_sha256
        for name, expected in frozen.items():
            path = init / name
            if path.is_symlink() or sha256_file(path) != expected:
                raise ValueError(f"Changed Flow-DPO input on resume: {name}")
        return digest

    stage(job_id=spec.job_id, source_path=Path(pref.reference_source_path),
          dest_filename="reference_lora.safetensors", label="Frozen reference",
          expected_sha256=pref.reference_sha256)
    if pref.mask_count:
        # Dataset archives must retain a single link. Freeze a separate job-owned copy.
        stage(job_id=spec.job_id, source_path=masks, dest_filename="masks.tar", label="Mask DPO masks",
              expected_sha256=pref.masks_sha256, copy_only=True)
    with tempfile.TemporaryDirectory(dir=init) as temp:
        for name, payload, expected in (("pairs.jsonl", pairs, pref.pairs_sha256),
                                        ("pair_index.json", index, digest)):
            path = Path(temp) / name
            path.write_bytes(payload)
            stage(job_id=spec.job_id, source_path=path, dest_filename=name, label=name,
                  expected_sha256=expected, extra_meta={"preference_version_id": pref.version_id})
    return digest


def verify_preference_snapshot(directory: Path, latest: dict) -> None:
    """Reject a partially copied snapshot before trimming any post-snapshot artifacts."""
    files = latest.get("files") or []
    required = {"trainer_meta.json", "lora_model_0.safetensors"}
    required.update(f"random_states_{rank}.pkl" for rank in latest["complete_ranks"])
    for item in files:
        name = item["rel_path"]
        path = directory / name
        if (path.resolve().parent != directory.resolve() or path.name != name or path.is_symlink()
                or not path.is_file() or path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]):
            raise ValueError(f"Invalid Flow-DPO snapshot file: {name}")
        required.discard(name)
    if required:
        raise ValueError(f"Incomplete Flow-DPO snapshot: {sorted(required)}")
