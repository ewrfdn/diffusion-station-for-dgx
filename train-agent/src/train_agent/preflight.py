from __future__ import annotations

import shutil
import subprocess

from .config import AgentConfig
from .models import PreflightCheckItem, PreflightRequest, PreflightResponse
from .telemetry import (
    collect_hardware_telemetry,
    get_local_image_digest,
    inspect_infiniband_available,
)


def _ping_peer(ip: str) -> bool:
    ping_bin = shutil.which("ping")
    if not ping_bin:
        return True
    try:
        proc = subprocess.run(
            [ping_bin, "-c", "1", "-W", "2", ip],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_preflight(config: AgentConfig, req: PreflightRequest) -> PreflightResponse:
    hw = collect_hardware_telemetry(config)
    checks: list[PreflightCheckItem] = []

    mem_ok = hw.mem_available_gb >= req.min_available_mem_gb
    mem_detail = f"available={hw.mem_available_gb:.1f}GB (min={req.min_available_mem_gb:.1f}GB, page_cache={hw.mem_page_cache_gb:.1f}GB)"
    if not mem_ok and hw.mem_page_cache_gb >= 10.0:
        mem_detail += " — consider host drop_caches if no container is running"
    checks.append(PreflightCheckItem(name="memory", ok=mem_ok, detail=mem_detail))

    disk_ok = hw.disk_free_gb >= req.min_disk_free_gb
    checks.append(
        PreflightCheckItem(
            name="disk",
            ok=disk_ok,
            detail=f"free={hw.disk_free_gb:.1f}GB (min={req.min_disk_free_gb:.1f}GB)",
        )
    )

    local_digest = get_local_image_digest(req.required_image_ref)
    digest_ok = bool(local_digest) and (
        local_digest == req.expected_image_digest
        or req.expected_image_digest in ("", "any")
    )
    needs_pull = not digest_ok
    checks.append(
        PreflightCheckItem(
            name="docker_image",
            ok=digest_ok,
            detail=f"ref={req.required_image_ref} actual={local_digest or 'missing'} expected={req.expected_image_digest}",
        )
    )

    if req.require_rdma:
        ib_ok = inspect_infiniband_available() and (hw.rdma_link_up or bool(hw.ib_devices))
        checks.append(
            PreflightCheckItem(
                name="rdma",
                ok=ib_ok,
                detail=f"link_up={hw.rdma_link_up} speed={hw.rdma_speed_gbps}Gbps devices={hw.ib_devices}",
            )
        )
        if config.role == "worker":
            ping_ok = _ping_peer(req.master_rdma_ip)
            checks.append(
                PreflightCheckItem(
                    name="rdma_connectivity",
                    ok=ping_ok,
                    detail=f"ping master {req.master_rdma_ip}: {'ok' if ping_ok else 'unreachable'}",
                )
            )

    overall_ok = all(item.ok for item in checks)
    return PreflightResponse(
        node_id=config.node_id,
        ok=overall_ok,
        needs_image_pull=needs_pull,
        checks=checks,
    )
