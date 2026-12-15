"""Standalone container supervisor for the pinned DiffSynth v1 entrypoint.

DiffSynth enumerates its unshuffled CSV from zero. Publish its compact outputs
one by one under the *original* row numbers. Never write into a good .pth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ENTRYPOINT = "/opt/h3_runner/entrypoint.py"
EMPTY_ENCODER = "/opt/h3_runner/val_precache.py"


def prepare_rows(spec: dict, csv_out: Path) -> list[int]:
    plan = spec["shard_plan"]
    source = Path(spec["dataset_metadata_path"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan["csv_sha256"]:
        raise ValueError("Shard CSV differs from the master's sample order")
    skipped = set(plan["valid_indices"])
    pending = []
    with source.open(newline="", encoding="utf-8") as src, csv_out.open("w", newline="", encoding="utf-8") as out:
        reader = csv.reader(src)
        writer = csv.writer(out)
        writer.writerow(next(reader))
        for i, row in enumerate(reader):
            if i not in skipped:
                writer.writerow(row)
                pending.append(i)
    if len(pending) + len(skipped) != plan["expected_count"] or not skipped.issubset(range(plan["expected_count"])):
        raise ValueError("Inconsistent shard length or resume indices")
    return pending


def publish(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(src) as z:
        if not any(name.endswith("/data.pkl") for name in z.namelist()) or z.testzip() is not None:
            raise ValueError(f"Invalid archive {src.name}")
    with src.open("rb+") as f:
        os.fsync(f.fileno())
    # Both locations are on the same cache mount. link() fails if a destination
    # unexpectedly appeared, unlike replace(), and exposes only a complete file.
    os.link(src, dest)
    src.unlink()


def encode(script: str, spec_path: Path, scratch: Path, output: Path, pending: list[int]) -> int:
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
                    publish(src, output / f"{pending[next_file]}.pth")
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
    csv_out = spec_path.with_name(f"pending_rank{spec['node_rank']}.csv")
    pending = prepare_rows({**spec, "shard_plan": plan}, csv_out)
    print(f"Shard {spec['node_rank']}: reusing {len(plan['valid_indices'])}, pending {len(pending)}", flush=True)
    for index in plan["invalid_indices"]:
        if index not in pending:
            raise ValueError("Conflicting resume indices")
        bad = output / f"{index}.pth"
        bad.rename(bad.with_suffix(f".invalid-{time.time_ns()}"))

    spec["encode_empty_prompt"] = spec["encode_empty_prompt"] and not plan["empty_prompt_ready"]
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=root) as temp:
        if pending:
            spec.update(dataset_metadata_path=str(csv_out), output_shard_dir=temp)
            script = ENTRYPOINT
        elif spec["encode_empty_prompt"]:
            # Crash between the last sample and the rank-zero empty prompt.
            spec.update(prompts=[dict(index=0, label="__empty__", text="", seed=0)],
                        val_cache_dir=str(root), output_filename="empty_prompt_embed.pt", write_verified=False)
            script = EMPTY_ENCODER
        else:
            return 0
        filtered = spec_path.with_name(f"pending_rank{spec['node_rank']}.json")
        filtered.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        return encode(script, filtered, Path(temp) / "0", output, pending)


def _stop(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    os.umask(0o022)
    signal.signal(signal.SIGTERM, _stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_spec", required=True, type=Path)
    raise SystemExit(run(parser.parse_args().run_spec))
