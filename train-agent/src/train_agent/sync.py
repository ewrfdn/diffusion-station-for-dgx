from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from .checkpoints import guard_published_checkpoints
from .models import SyncPullRequest, SyncStatus

logger = logging.getLogger("train_agent.sync")

_PROGRESS_RE = re.compile(r"([\d,]+)\s+\d+%\s+([\d.]+)([KMG]?)B/s")
_SAFE_CACHE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _find_any_local_docker_image(docker_bin: str) -> str | None:
    try:
        proc = subprocess.run(
            [docker_bin, "images", "-q"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            img_id = line.strip()
            if img_id:
                return img_id
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def delete_managed_directory(
    base_root: Path, entry_name: str, docker_bin: str | None = None, *, protect_checkpoints: bool = False
) -> tuple[bool, int]:
    """Delete a single managed directory under base_root, handling container root-owned subdirs safely.

    Returns (existed, freed_bytes).
    """
    if not _SAFE_CACHE_ID_RE.match(entry_name) or entry_name in (".", ".."):
        raise ValueError(f"Invalid managed directory name: {entry_name!r}")
    root_resolved = base_root.resolve()
    target = (root_resolved / entry_name).resolve()
    if target.parent != root_resolved:
        raise ValueError(f"Refusing to delete path outside managed root: {target}")
    if not target.exists():
        return False, 0

    freed_bytes = 0
    for item in target.rglob("*"):
        try:
            if item.is_file() or item.is_symlink():
                freed_bytes += item.lstat().st_size
        except OSError:
            continue

    if protect_checkpoints:
        guard_published_checkpoints(target)
    try:
        shutil.rmtree(target)
    except PermissionError:
        pass

    if target.exists():
        exe = docker_bin or shutil.which("docker")
        img_id = _find_any_local_docker_image(exe) if exe else None
        if exe and img_id:
            proc = subprocess.run(
                [
                    exe,
                    "run",
                    "--rm",
                    "--entrypoint",
                    "rm",
                    "-v",
                    f"{root_resolved}:/cleanup_root:rw",
                    img_id,
                    "-rf",
                    f"/cleanup_root/{entry_name}",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 and target.exists():
                raise PermissionError(
                    f"Docker-assisted removal failed for {target}: {(proc.stderr or proc.stdout).strip()}"
                )
        if target.exists():
            # Final direct attempt to surface the exact OS error
            shutil.rmtree(target)

    return True, freed_bytes


def delete_cache_directory(base_root: Path, cache_id: str, docker_bin: str | None = None) -> tuple[bool, int]:
    return delete_managed_directory(base_root, cache_id, docker_bin=docker_bin)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_preference_csvs(directory: Path, cache_key: str) -> None:
    """Check the DPO sample-to-feature index before publishing a merged cache on either node."""
    marker = directory / ".precache.json"
    if not marker.is_file():
        return
    identity = json.loads(marker.read_text(encoding="utf-8"))
    if identity.get("dataset_purpose") != "preference":
        return
    hashes = identity["csv_sha256"]
    if identity["cache_key"] != cache_key or not hashes or len(hashes) != len(identity["nodes"]):
        raise ValueError("Invalid DPO cache identity")
    for rank, expected in enumerate(hashes):
        path = directory / f"metadata_shard_{rank}.csv"
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Missing or invalid DPO index: {path.name}")


def verify_directory_manifest(directory: Path, expected_revision_sha256: str | None = None, verify_hashes: bool = True) -> str:
    """Verify manifest.json file sizes (and optionally sha256 hashes) before marking .verified."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json missing in {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    revision = str(manifest.get("revision_sha256") or "")
    if expected_revision_sha256 and revision and revision != expected_revision_sha256:
        raise ValueError(
            f"Manifest revision mismatch in {directory}: expected {expected_revision_sha256}, got {revision}"
        )

    files = manifest.get("files") or []
    for entry in files:
        rel_path = entry.get("rel_path")
        if not rel_path:
            continue
        target = directory / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing file declared in manifest: {target}")
        expected_size = entry.get("size")
        if expected_size is not None and target.stat().st_size != int(expected_size):
            raise ValueError(f"Size mismatch for {target}: expected {expected_size}, got {target.stat().st_size}")
        expected_hash = entry.get("sha256")
        if verify_hashes and expected_hash:
            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                raise ValueError(f"SHA256 mismatch for {target}: expected {expected_hash}, got {actual_hash}")

    return revision or sha256_file(manifest_path)


def _to_mbps(value: float, unit: str) -> float:
    if unit == "G":
        return round(value * 1024.0, 2)
    if unit == "M":
        return round(value, 2)
    if unit == "K":
        return round(value / 1024.0, 4)
    return round(value / (1024.0 * 1024.0), 6)


class RsyncManager:
    """Executes symmetric read-only rsync Pull transfers with progress tracking and atomic verification."""

    def __init__(self, rsync_bin: str | None = None) -> None:
        self._rsync_bin = rsync_bin or shutil.which("rsync") or "rsync"
        self._lock = threading.Lock()
        self._jobs: dict[str, SyncStatus] = {}

    def get_status(self, sync_id: str) -> SyncStatus | None:
        with self._lock:
            return self._jobs.get(sync_id)

    def pull_sync(self, req: SyncPullRequest) -> SyncStatus:
        sync_id = f"sync_{uuid4().hex[:12]}"
        status = SyncStatus(sync_id=sync_id, scope=req.scope, status="running")
        with self._lock:
            self._jobs[sync_id] = status

        target_dir = Path(req.target_dir)
        staging_dir = target_dir.parent / ".staging" / f"{target_dir.name}_{sync_id}"
        use_staging = req.scope in ("model", "dataset") and not target_dir.exists()
        dest_dir = staging_dir if use_staging else target_dir
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            # Recover if a container running as root previously created a parent dir (e.g. resume_states/)
            parent_dir = dest_dir.parent.resolve()
            exe = shutil.which("docker")
            img_id = _find_any_local_docker_image(exe) if exe else None
            if exe and img_id and hasattr(os, "getuid") and hasattr(os, "getgid"):
                subprocess.run(
                    [
                        exe,
                        "run",
                        "--rm",
                        "--entrypoint",
                        "chown",
                        "-v",
                        f"{parent_dir}:/fix_dir:rw",
                        img_id,
                        "-R",
                        f"{os.getuid()}:{os.getgid()}",
                        "/fix_dir",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            dest_dir.mkdir(parents=True, exist_ok=True)

        source = req.rsync_source.rstrip("/") + "/"
        cmd = [self._rsync_bin, "-a", "--partial", "--info=progress2"]
        if req.delete_extraneous:
            cmd.append("--delete")
        for pat in req.exclude_patterns:
            cmd.extend(["--exclude", pat])
        if use_staging and target_dir.is_dir():
            cmd.extend(["--link-dest", str(target_dir)])
        cmd.extend([source, str(dest_dir) + "/"])

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                match = _PROGRESS_RE.search(line)
                if match:
                    bytes_tx = int(match.group(1).replace(",", ""))
                    speed_mbps = _to_mbps(float(match.group(2)), match.group(3))
                    with self._lock:
                        status.bytes_transferred = bytes_tx
                        status.speed_mbps = speed_mbps
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"rsync failed (exit {rc}): {stderr_text.strip()}")

            revision = ""
            if req.verify_manifest and (dest_dir / "manifest.json").is_file():
                revision = verify_directory_manifest(
                    dest_dir,
                    expected_revision_sha256=req.expected_manifest_sha256,
                    verify_hashes=True,
                )

            if use_staging:
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                dest_dir.rename(target_dir)
                dest_dir = target_dir

            if req.write_verified_marker:
                if req.scope == "cache_shard" and req.expected_manifest_sha256:
                    verify_preference_csvs(dest_dir, req.expected_manifest_sha256)
                verified_path = dest_dir / ".verified"
                verified_path.write_text(f"{revision or req.expected_manifest_sha256 or 'ok'}\n", encoding="utf-8")

            with self._lock:
                status.status = "succeeded"
            return status
        except Exception as exc:  # noqa: BLE001
            logger.error("Sync %s failed (%s -> %s): %s", sync_id, req.rsync_source, req.target_dir, exc)
            if use_staging and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            with self._lock:
                status.status = "failed"
                status.error = str(exc)
            return status

    def start_pull_async(self, req: SyncPullRequest) -> SyncStatus:
        sync_id = f"sync_{uuid4().hex[:12]}"
        status = SyncStatus(sync_id=sync_id, scope=req.scope, status="running")
        with self._lock:
            self._jobs[sync_id] = status

        def _worker() -> None:
            result = self.pull_sync(req)
            with self._lock:
                self._jobs[sync_id] = SyncStatus(
                    sync_id=sync_id,
                    scope=result.scope,
                    status=result.status,
                    bytes_transferred=result.bytes_transferred,
                    bytes_total=result.bytes_total,
                    speed_mbps=result.speed_mbps,
                    error=result.error,
                )

        threading.Thread(target=_worker, daemon=True, name=f"rsync-{sync_id}").start()
        return status


def evict_lru_caches(cache_root: Path, low_disk_gb: float, protected_cache_ids: set[str]) -> list[str]:
    """Evict least-recently-used feature_caches ONLY when free NVMe drops below threshold.

    Never touches /srv/model, /srv/train-data/shards, or /srv/lora-assets.
    """
    if not cache_root.is_dir():
        return []
    evicted: list[str] = []

    def _free_gb() -> float:
        return shutil.disk_usage(cache_root).free / (1024**3)

    if _free_gb() >= low_disk_gb:
        return evicted

    candidates: list[tuple[float, Path]] = []
    for entry in cache_root.iterdir():
        if not entry.is_dir() or entry.name.startswith(".") or entry.name in protected_cache_ids:
            continue
        last_used = entry / ".last_used_at"
        mtime = last_used.stat().st_mtime if last_used.is_file() else entry.stat().st_mtime
        candidates.append((mtime, entry))
    candidates.sort(key=lambda item: item[0])

    for _, cache_dir in candidates:
        if _free_gb() >= low_disk_gb:
            break
        try:
            delete_cache_directory(cache_root, cache_dir.name)
            evicted.append(cache_dir.name)
            logger.info("Evicted LRU cache %s to reclaim NVMe space", cache_dir.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to evict LRU cache %s: %s", cache_dir.name, exc)
    return evicted


def touch_cache_last_used(cache_dir: Path) -> None:
    if cache_dir.is_dir():
        marker = cache_dir / ".last_used_at"
        marker.write_text(f"{time.time():.3f}\n", encoding="utf-8")
