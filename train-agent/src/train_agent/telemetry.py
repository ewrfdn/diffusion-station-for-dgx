from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

from .config import AgentConfig
from .models import HardwareTelemetry, NodeInventory


def _read_proc_meminfo_gb() -> tuple[float, float, float]:
    """Read (total_gb, available_gb, cached_gb) from Linux /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0, 0.0, 0.0
    total_kb = avail_kb = cached_kb = 0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
            elif line.startswith("Cached:"):
                cached_kb = int(line.split()[1])
    except (OSError, ValueError):
        return 0.0, 0.0, 0.0
    div = 1024 * 1024
    return round(total_kb / div, 2), round(avail_kb / div, 2), round(cached_kb / div, 2)


def _query_nvidia_smi() -> tuple[float, float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0.0, 0.0
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0.0, 0.0
        first = proc.stdout.strip().splitlines()[0]
        util_s, temp_s = [part.strip() for part in first.split(",")[:2]]
        return float(util_s), float(temp_s)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0, 0.0


def _query_rdma_status(ifname: str) -> tuple[bool, int, list[str]]:
    operstate = Path(f"/sys/class/net/{ifname}/operstate")
    speed_file = Path(f"/sys/class/net/{ifname}/speed")
    ib_dir = Path("/sys/class/infiniband")

    link_up = False
    speed_gbps = 0
    if operstate.is_file():
        try:
            link_up = operstate.read_text(encoding="utf-8").strip().lower() == "up"
        except OSError:
            link_up = False
    if speed_file.is_file():
        try:
            mbps = int(speed_file.read_text(encoding="utf-8").strip())
            if mbps > 0:
                speed_gbps = mbps // 1000
        except (OSError, ValueError):
            speed_gbps = 0

    ib_devices: list[str] = []
    if ib_dir.is_dir():
        try:
            ib_devices = sorted(p.name for p in ib_dir.iterdir() if p.is_dir())
        except OSError:
            ib_devices = []
    return link_up, speed_gbps, ib_devices


def resolve_local_rdma_hca(ifname: str) -> tuple[str | None, int | None]:
    """Resolve the local RoCE HCA name and IPv4 RoCEv2 GID index bound to `ifname` via Linux sysfs."""
    ib_dir = Path("/sys/class/infiniband")
    if not ifname or not ib_dir.is_dir():
        return None, None
    fallback_hca: str | None = None
    fallback_gid: int | None = None
    try:
        for hca_path in sorted(ib_dir.iterdir()):
            if not hca_path.is_dir():
                continue
            ports_dir = hca_path / "ports"
            if not ports_dir.is_dir():
                continue
            for port_dir in sorted(ports_dir.iterdir()):
                ndevs_dir = port_dir / "gid_attrs" / "ndevs"
                types_dir = port_dir / "gid_attrs" / "types"
                gids_dir = port_dir / "gids"
                if not ndevs_dir.is_dir():
                    continue
                for idx_file in sorted(ndevs_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
                    if not idx_file.name.isdigit():
                        continue
                    try:
                        ndev = idx_file.read_text(encoding="utf-8").strip()
                    except OSError:
                        continue
                    if ndev != ifname:
                        continue
                    idx = int(idx_file.name)
                    gid_type = ""
                    gid_val = ""
                    try:
                        gid_type = (types_dir / idx_file.name).read_text(encoding="utf-8").strip()
                    except OSError:
                        pass
                    try:
                        gid_val = (gids_dir / idx_file.name).read_text(encoding="utf-8").strip().lower()
                    except OSError:
                        pass
                    if "v2" in gid_type.lower() and gid_val.startswith("0000:0000:0000:0000:0000:ffff:"):
                        return hca_path.name, idx
                    if fallback_hca is None and "v2" in gid_type.lower():
                        fallback_hca, fallback_gid = hca_path.name, idx
    except OSError:
        return fallback_hca, fallback_gid
    return fallback_hca, fallback_gid


def resolve_node_local_nccl_env(config: AgentConfig) -> dict[str, str]:
    """Build node-local NCCL/Gloo interface and RoCEv2 HCA/GID env overrides for this host."""
    env: dict[str, str] = {
        "NCCL_SOCKET_IFNAME": config.network.rdma_ifname,
        "GLOO_SOCKET_IFNAME": config.network.rdma_ifname,
    }
    hca, gid_idx = resolve_local_rdma_hca(config.network.rdma_ifname)
    if hca:
        env["NCCL_IB_HCA"] = hca
    if gid_idx is not None:
        env["NCCL_IB_GID_INDEX"] = str(gid_idx)
    return env


def collect_hardware_telemetry(config: AgentConfig) -> HardwareTelemetry:
    proc_total, proc_avail, mem_page_cache_gb = _read_proc_meminfo_gb()
    if psutil is not None:
        vm = psutil.virtual_memory()
        mem_total_gb = round(vm.total / (1024**3), 2)
        mem_available_gb = round(vm.available / (1024**3), 2)
    else:
        mem_total_gb = proc_total
        mem_available_gb = proc_avail
    gpu_util, gpu_temp = _query_nvidia_smi()

    disk_target = config.paths.work_root
    while not disk_target.exists() and disk_target != disk_target.parent:
        disk_target = disk_target.parent
    try:
        disk_free_gb = round(shutil.disk_usage(disk_target).free / (1024**3), 2)
    except OSError:
        disk_free_gb = 0.0

    link_up, speed_gbps, ib_devices = _query_rdma_status(config.network.rdma_ifname)
    return HardwareTelemetry(
        mem_total_gb=mem_total_gb,
        mem_available_gb=mem_available_gb,
        mem_page_cache_gb=mem_page_cache_gb,
        gpu_util_pct=gpu_util,
        gpu_temp_c=gpu_temp,
        disk_free_gb=disk_free_gb,
        rdma_link_up=link_up,
        rdma_speed_gbps=speed_gbps,
        ib_devices=ib_devices,
    )


def _scan_verified_revisions(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not root.is_dir():
        return found
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        verified = entry / ".verified"
        manifest = entry / "manifest.json"
        if not verified.is_file():
            continue
        revision = ""
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                revision = str(data.get("revision_sha256") or "")
            except (OSError, ValueError):
                revision = ""
        if not revision:
            try:
                revision = verified.read_text(encoding="utf-8").strip()
            except OSError:
                revision = ""
        found[entry.name] = revision
    return found


def _scan_docker_images() -> dict[str, str]:
    exe = shutil.which("docker")
    if not exe:
        return {}
    try:
        proc = subprocess.run(
            [exe, "images", "--digests", "--no-trunc", "--format", "{{.Repository}}:{{.Tag}}|{{.Digest}}|{{.ID}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return {}
        result: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) != 3:
                continue
            ref, digest, img_id = parts
            if "<none>" in ref:
                continue
            chosen = digest if digest and digest != "<none>" else img_id
            result[ref] = chosen
        return result
    except (OSError, subprocess.SubprocessError):
        return {}


def collect_inventory(config: AgentConfig) -> NodeInventory:
    caches: list[str] = []
    if config.paths.cache_root.is_dir():
        for entry in sorted(config.paths.cache_root.iterdir()):
            if entry.is_dir() and not entry.name.startswith(".") and (entry / ".verified").is_file():
                caches.append(entry.name)
    return NodeInventory(
        docker_images=_scan_docker_images(),
        models=_scan_verified_revisions(config.paths.model_root),
        datasets=_scan_verified_revisions(config.paths.dataset_root),
        caches=caches,
    )


def get_local_image_digest(image_ref: str) -> str | None:
    exe = shutil.which("docker")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "image", "inspect", image_ref, "--format", "{{index .RepoDigests 0}}|{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            # Fallback if RepoDigests is empty (locally built image not yet pushed)
            proc2 = subprocess.run(
                [exe, "image", "inspect", image_ref, "--format", "{{.Id}}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc2.returncode != 0:
                return None
            return proc2.stdout.strip() or None
        raw = proc.stdout.strip()
        repo_digest, _, image_id = raw.partition("|")
        if "@" in repo_digest:
            return repo_digest.split("@", 1)[1].strip()
        return image_id.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def inspect_infiniband_available() -> bool:
    return Path("/dev/infiniband").exists() or os.environ.get("TRAIN_AGENT_MOCK_RDMA") == "1"
