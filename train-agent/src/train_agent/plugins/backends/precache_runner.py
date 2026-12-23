"""Standalone container supervisor for the pinned DiffSynth v1 entrypoint.

DiffSynth enumerates its unshuffled CSV from zero. Publish its compact outputs
one by one under the *original* row numbers. Never write into a good .pth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

if __package__:
    from .. import dataset_views
else:  # Both scripts are staged next to each other in the pinned image.
    import dataset_views

ENTRYPOINT = "/opt/h3_runner/entrypoint.py"
EMPTY_ENCODER = "/opt/h3_runner/val_precache.py"
DATASET_TMP_ROOT = "/tmp"


def prepare_rows(spec: dict, plan: dict, pending: list[int], base: Path) -> None:
    """Check the full shard before filtering. Only pending images touch the container layer."""
    rank = spec["node_rank"]
    view = dataset_views.build_diffsynth_sharded_csv_view(Path(spec["dataset_dir"]), spec["world_size"])
    if view.csv_sha256[rank] != plan["csv_sha256"] or len(view.shards[rank]) != plan["expected_count"]:
        raise ValueError("Shard CSV differs from the master's sample order")
    samples = [view.shards[rank][i] for i in pending]
    required = sum(s.size for s in samples)
    free = shutil.disk_usage(base).free
    if required > free:
        raise OSError(f"Insufficient container space in {base}: need {required} bytes for images, {free} free")
    dataset_views.extract_images(samples, base)
    csv_out = base / "pending.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as stream:
        dataset_views.write_csv(samples, stream)
    spec.update(dataset_base_path=str(base), dataset_metadata_path=str(csv_out))


def feature_receipt(path: Path, cache_key: str) -> bytes:
    """Bind a validated tensor archive to this cache and its original shard row."""
    relative = path.relative_to(path.parents[2]) if path.suffix == ".pth" else Path(path.name)
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return f"{cache_key} {checksum} {relative.as_posix()}\n".encode("ascii")


def _record_feature(path: Path, cache_key: str) -> None:
    # Versioned encoders validate tensors before writing them. A crash between
    # a file and its receipt leaves only that row pending on the next attempt.
    receipt = feature_receipt(path, cache_key)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".pending-") as scratch:
        marker = Path(scratch) / "receipt"
        marker.write_bytes(receipt)
        marker.chmod(0o644)
        marker.replace(path.with_name(path.name + ".sha256"))


def publish(src: Path, dest: Path, cache_key: str | None = None) -> None:
    with zipfile.ZipFile(src) as z:
        if not any(name.endswith("/data.pkl") for name in z.namelist()) or z.testzip() is not None:
            raise ValueError(f"Invalid archive {src.name}")
    with src.open("rb+") as f:
        os.fsync(f.fileno())
    # Both locations are on the same cache mount. link() fails if a destination
    # unexpectedly appeared, unlike replace(), and exposes only a complete file.
    os.link(src, dest)
    src.unlink()
    if cache_key:
        _record_feature(dest, cache_key)


def encode(
    script: str, spec_path: Path, scratch: Path, output: Path, pending: list[int], cache_key: str | None = None,
) -> int:
    child = subprocess.Popen([sys.executable, script, "--run_spec", str(spec_path)], start_new_session=True)
    next_file = 0
    try:
        while True:
            code = child.poll()
            while next_file < len(pending):
                src = scratch / f"{next_file}.pth"
                if not src.exists():
                    break
                # The last observed file may still be open. Success or a later
                # sequential output guarantees that torch.save has returned.
                if code is None and not (scratch / f"{next_file + 1}.pth").exists():
                    break
                try:
                    publish(src, output / f"{pending[next_file]}.pth", cache_key)
                except zipfile.BadZipFile:
                    if code:
                        return code
                    raise
                next_file += 1
            if code is not None:
                if code == 0 and next_file != len(pending):
                    raise RuntimeError(f"Encoder wrote {next_file}/{len(pending)} expected features")
                return code
            time.sleep(0.2)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def run(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    plan = spec.pop("shard_plan")
    root = Path(spec["cache_root_dir"])
    output = Path(spec["output_shard_dir"]) / "0"
    output.mkdir(parents=True, exist_ok=True)
    skipped = set(plan["valid_indices"])
    pending = [i for i in range(plan["expected_count"]) if i not in skipped]
    if len(pending) + len(skipped) != plan["expected_count"] or not set(plan["invalid_indices"]).issubset(pending):
        raise ValueError("Inconsistent shard length or resume indices")
    print(f"Shard {spec['node_rank']}: reusing {len(plan['valid_indices'])}, pending {len(pending)}", flush=True)
    spec["encode_empty_prompt"] = spec["encode_empty_prompt"] and not plan["empty_prompt_ready"]
    cache_key = spec["cache_key"] if spec.get("feature_version") else None
    if not pending and not spec["encode_empty_prompt"]:
        return 0

    # Inputs live in the container. Feature staging must stay on the cache
    # filesystem for atomic link() publication and interruption-safe resume.
    with (
        tempfile.TemporaryDirectory(prefix="precache-", dir=DATASET_TMP_ROOT) as dataset,
        tempfile.TemporaryDirectory(prefix=".pending-", dir=root) as temp,
    ):
        if pending:
            prepare_rows(spec, plan, pending, Path(dataset))
            for index in plan["invalid_indices"]:
                bad = output / f"{index}.pth"
                bad.rename(bad.with_suffix(f".invalid-{time.time_ns()}"))
            spec["output_shard_dir"] = temp
            script = ENTRYPOINT
        else:
            # Crash between the last sample and the rank-zero empty prompt.
            spec.update(
                prompts=[{"index": 0, "label": "__empty__", "text": "", "seed": 0}],
                val_cache_dir=str(root), output_filename="empty_prompt_embed.pt", write_verified=False,
            )
            script = EMPTY_ENCODER
        # The v1 entrypoint writes effective_config next to this spec.
        filtered = spec_path.with_name(f"pending_rank{spec['node_rank']}.json")
        filtered.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        result = encode(script, filtered, Path(temp) / "0", output, pending, cache_key)
        if cache_key and not result and spec["encode_empty_prompt"]:
            _record_feature(root / "empty_prompt_embed.pt", cache_key)
        return result


def _stop(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    os.umask(0o022)
    signal.signal(signal.SIGTERM, _stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_spec", required=True, type=Path)
    raise SystemExit(run(parser.parse_args().run_spec))
