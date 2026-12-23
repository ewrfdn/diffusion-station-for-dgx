from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class NetworkConfig:
    server_listen: str = "127.0.0.1:9100"
    cluster_listen: str = "10.0.0.10:9100"
    worker_listen: str = "10.0.0.11:9101"
    master_url: str = "http://10.0.0.10:9100"
    rdma_ip: str = "10.0.0.10"
    rdma_ifname: str = "enp1s0f0np0"
    rdzv_port: int = 29500
    rsync_port: int = 8730
    registry_host: str = "10.0.0.10:5000"
    registry_mode: Literal["distribution", "nuc"] = "distribution"


@dataclass(frozen=True)
class AuthConfig:
    server_token: str = ""
    cluster_secret: str = ""


@dataclass(frozen=True)
class PathsConfig:
    model_root: Path = Path("/srv/model")
    dataset_root: Path = Path("/srv/train-data")
    work_root: Path = Path("/srv/train-work")
    state_dir: Path = Path("/srv/train-work/agent-state")
    lora_assets_root: Path = Path("/srv/lora-assets")

    @property
    def eval_root(self) -> Path:
        return self.work_root / "lora-evals"

    @property
    def cache_root(self) -> Path:
        return self.work_root / "cache"

    @property
    def val_cache_root(self) -> Path:
        return self.work_root / "val-cache"

    @property
    def jobs_root(self) -> Path:
        return self.work_root / "jobs"


@dataclass(frozen=True)
class LimitsConfig:
    min_available_mem_gb: float = 105.0
    min_disk_free_gb: float = 120.0
    container_mem_limit_gb: float = 116.0
    heartbeat_interval_sec: int = 5
    heartbeat_timeout_sec: int = 30
    worker_lease_ttl_sec: int = 45
    cache_lru_low_disk_gb: float = 200.0


@dataclass(frozen=True)
class AgentConfig:
    role: Literal["master", "worker"]
    node_id: str
    network: NetworkConfig = field(default_factory=NetworkConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)

    @classmethod
    def from_toml(cls, path: Path) -> AgentConfig:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        role = raw.get("role")
        if role not in ("master", "worker"):
            raise ValueError(f"Invalid role in {path}: {role!r}")
        node_id = str(raw.get("node_id") or "").strip()
        if not node_id:
            raise ValueError(f"node_id is required in {path}")

        net_raw = raw.get("network", {})
        if net_raw.get("registry_mode", "distribution") not in ("distribution", "nuc"):
            raise ValueError("network.registry_mode must be distribution or nuc")
        network = NetworkConfig(
            server_listen=str(net_raw.get("server_listen", "127.0.0.1:9100")),
            cluster_listen=str(net_raw.get("cluster_listen", "10.0.0.10:9100")),
            worker_listen=str(net_raw.get("worker_listen", "10.0.0.11:9101")),
            master_url=str(net_raw.get("master_url", "http://10.0.0.10:9100")).rstrip("/"),
            rdma_ip=str(net_raw.get("rdma_ip", "10.0.0.10")),
            rdma_ifname=str(net_raw.get("rdma_ifname", "enp1s0f0np0")),
            rdzv_port=int(net_raw.get("rdzv_port", 29500)),
            rsync_port=int(net_raw.get("rsync_port", 8730)),
            registry_host=str(net_raw.get("registry_host", "10.0.0.10:5000")),
            registry_mode=net_raw.get("registry_mode", "distribution"),
        )

        auth_raw = raw.get("auth", {})
        auth = AuthConfig(
            server_token=str(auth_raw.get("server_token", os.environ.get("TRAIN_AGENT_SERVER_TOKEN", ""))),
            cluster_secret=str(auth_raw.get("cluster_secret", os.environ.get("TRAIN_AGENT_CLUSTER_SECRET", ""))),
        )
        if not auth.cluster_secret:
            raise ValueError(f"auth.cluster_secret is required in {path}")
        if role == "master" and not auth.server_token:
            raise ValueError(f"auth.server_token is required for master in {path}")

        paths_raw = raw.get("paths", {})
        work_root = Path(paths_raw.get("work_root", "/srv/train-work"))
        paths = PathsConfig(
            model_root=Path(paths_raw.get("model_root", "/srv/model")),
            dataset_root=Path(paths_raw.get("dataset_root", "/srv/train-data")),
            work_root=work_root,
            state_dir=Path(paths_raw.get("state_dir", work_root / "agent-state")),
            lora_assets_root=Path(paths_raw.get("lora_assets_root", "/srv/lora-assets")),
        )

        lim_raw = raw.get("limits", {})
        limits = LimitsConfig(
            min_available_mem_gb=float(lim_raw.get("min_available_mem_gb", 105.0)),
            min_disk_free_gb=float(lim_raw.get("min_disk_free_gb", 120.0)),
            container_mem_limit_gb=float(lim_raw.get("container_mem_limit_gb", 116.0)),
            heartbeat_interval_sec=int(lim_raw.get("heartbeat_interval_sec", 5)),
            heartbeat_timeout_sec=int(lim_raw.get("heartbeat_timeout_sec", 30)),
            worker_lease_ttl_sec=int(lim_raw.get("worker_lease_ttl_sec", 45)),
            cache_lru_low_disk_gb=float(lim_raw.get("cache_lru_low_disk_gb", 200.0)),
        )
        if limits.worker_lease_ttl_sec <= limits.heartbeat_timeout_sec:
            raise ValueError("limits.worker_lease_ttl_sec must be strictly greater than heartbeat_timeout_sec")

        return cls(role=role, node_id=node_id, network=network, auth=auth, paths=paths, limits=limits)


def split_host_port(addr: str) -> tuple[str, int]:
    host, _, port_str = addr.rpartition(":")
    if not host or not port_str:
        raise ValueError(f"Invalid host:port address: {addr!r}")
    return host, int(port_str)
