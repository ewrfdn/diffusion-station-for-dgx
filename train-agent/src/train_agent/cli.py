from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

import uvicorn

from .config import AgentConfig, split_host_port


def _run_master(config: AgentConfig) -> None:
    from .master.api import create_master_app

    app = create_master_app(config)
    server_host, server_port = split_host_port(config.network.server_listen)
    cluster_host, cluster_port = split_host_port(config.network.cluster_listen)

    async def serve_both() -> None:
        servers: list[uvicorn.Server] = []
        cfg_server = uvicorn.Config(app, host=server_host, port=server_port, log_level="info")
        servers.append(uvicorn.Server(cfg_server))
        if (cluster_host, cluster_port) != (server_host, server_port):
            cfg_cluster = uvicorn.Config(app, host=cluster_host, port=cluster_port, log_level="info")
            servers.append(uvicorn.Server(cfg_cluster))
        await asyncio.gather(*(srv.serve() for srv in servers))

    asyncio.run(serve_both())


def _run_worker(config: AgentConfig) -> None:
    from .worker.api import create_worker_app

    app = create_worker_app(config)
    host, port = split_host_port(config.network.worker_listen)
    uvicorn.run(app, host=host, port=port, log_level="info")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="DGX Spark Distributed Training Agent")
    parser.add_argument(
        "--config",
        default=os.environ.get("TRAIN_AGENT_CONFIG", "agent.toml"),
        help="Path to agent.toml configuration file",
    )
    args = parser.parse_args()
    config = AgentConfig.from_toml(Path(args.config))
    if config.role == "master":
        _run_master(config)
    else:
        _run_worker(config)


if __name__ == "__main__":
    main()
