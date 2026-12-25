from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_weight_paths(path: Path) -> str | list[str]:
    """Resolve a component file or sharded directory into safetensors path(s) for DiffSynth ModelConfig."""
    if path.is_file():
        return str(path)
    if path.is_dir():
        shards = sorted(str(p) for p in path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors weight files found under {path}")
        return shards[0] if len(shards) == 1 else shards
    raise FileNotFoundError(f"Model weight path does not exist: {path}")


class ContractWriter:
    """Standard Container Runtime Contract v1 writer (rank == 0 only)."""

    def __init__(self, output_dir: Path) -> None:
        os.umask(0o022)
        self.output_dir = output_dir
        self.metrics_path = output_dir / "metrics.jsonl"
        self.checkpoints_dir = output_dir / "checkpoints"
        self.checkpoints_index = self.checkpoints_dir / "index.json"
        self.resume_states_dir = output_dir / "resume_states"
        self.resume_latest_path = self.resume_states_dir / "latest.json"
        self.samples_dir = output_dir / "samples"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.resume_states_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    def write_effective_config(self, config: dict[str, Any]) -> None:
        write_json_atomic(self.output_dir / "effective_config.json", config)

    def append_metric(
        self,
        *,
        step: int,
        total_steps: int,
        epoch: float,
        loss: float,
        lr: float,
        step_time_sec: float,
        samples_per_sec: float | None = None,
        ema_loss: float | None = None,
        dpo: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "ts": utc_now_iso(),
            "step": step,
            "total_steps": total_steps,
            "epoch": round(epoch, 5),
            "loss": round(loss, 6),
            "ema_loss": round(ema_loss, 6) if ema_loss is not None else None,
            "lr": lr,
            "step_time_sec": round(step_time_sec, 4),
            "samples_per_sec": round(samples_per_sec, 4) if samples_per_sec is not None else None,
        }
        if dpo is not None:
            record["dpo"] = dpo
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

    def record_checkpoint(
        self,
        *,
        step: int,
        epoch: float,
        loss: float | None,
        file_path: Path,
        is_final: bool = False,
        raw_loss: float | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "step": step,
            "epoch": round(epoch, 5),
            "loss": round(loss, 6) if loss is not None else None,
            "file_name": file_path.name,
            "file_path": str(file_path),
            "file_size_bytes": file_path.stat().st_size,
            "sha256": sha256_file(file_path),
            "is_final": is_final,
            "created_at": utc_now_iso(),
        }
        if raw_loss is not None:
            entry["raw_loss"] = round(raw_loss, 6)
        existing: list[dict[str, Any]] = []
        if self.checkpoints_index.is_file():
            try:
                loaded = json.loads(self.checkpoints_index.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = [item for item in loaded if item.get("step") != step]
            except (OSError, ValueError):
                existing = []
        existing.append(entry)
        existing.sort(key=lambda item: int(item["step"]))
        write_json_atomic(self.checkpoints_index, existing)
        return entry

    def finalize_resume_state(
        self,
        *,
        step: int,
        epoch: float,
        step_dir: Path,
        complete_ranks: list[int],
        keep_last_snapshots: int = 2,
    ) -> dict[str, Any]:
        files_manifest: list[dict[str, Any]] = []
        total_bytes = 0
        for item in sorted(step_dir.rglob("*")):
            if item.is_file():
                size = item.stat().st_size
                total_bytes += size
                files_manifest.append(
                    {
                        "rel_path": item.relative_to(step_dir).as_posix(),
                        "size": size,
                        "sha256": sha256_file(item),
                    }
                )
        payload = {
            "step": step,
            "epoch": round(epoch, 5),
            "state_dir": step_dir.name,
            "complete_ranks": sorted(complete_ranks),
            "total_bytes": total_bytes,
            "files": files_manifest,
            "updated_at": utc_now_iso(),
        }
        write_json_atomic(self.resume_latest_path, payload)

        # Prune older snapshot directories strictly AFTER latest.json is atomically committed
        step_dirs = sorted(
            (p for p in self.resume_states_dir.iterdir() if p.is_dir() and p.name.startswith("step_")),
            key=lambda p: int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else -1,
        )
        excess = len(step_dirs) - max(1, keep_last_snapshots)
        for old_dir in step_dirs[: max(0, excess)]:
            if old_dir.resolve() != step_dir.resolve():
                shutil.rmtree(old_dir, ignore_errors=True)
        return payload

    def write_sample_manifest(
        self,
        *,
        step: int,
        checkpoint_file: str | None,
        images: list[dict[str, Any]],
    ) -> Path:
        step_dir = self.samples_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "step": step,
            "checkpoint_file": checkpoint_file,
            "created_at": utc_now_iso(),
            "images": images,
        }
        manifest_path = step_dir / "manifest.json"
        write_json_atomic(manifest_path, manifest)
        return manifest_path
