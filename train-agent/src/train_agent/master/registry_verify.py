"""Read-only comparison, never push, pull, import or alter the registered pins."""

from __future__ import annotations

import asyncio
import re
import time
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, Field

from ..registry import (
    MANIFEST_ACCEPT_HEADER,
    RegistryAuthError,
    RegistryError,
    docker_basic_auth,
    list_tags,
)
from .registry_gc import MaintenanceError, panel_origin

if TYPE_CHECKING:
    from .orchestrator import JobOrchestrator

_TAG = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}")
_REPO = re.compile(r"[a-z0-9]+(?:(?:[._/]|__|-+)[a-z0-9]+)*")


class RegisteredImage(BaseModel):
    id: str
    image_ref: str
    image_digest: str
    synced_nodes: list[str] = Field(default_factory=list)


class VerifyRequest(BaseModel):
    images: list[RegisteredImage] = Field(max_length=1000)


async def verify_images(
    cluster: JobOrchestrator, request: VerifyRequest, *, transport=None
) -> dict:
    net = cluster.config.network
    host = net.registry_host
    panel_origin(host)
    registered = {}
    nodes = {cluster.config.node_id, *cluster._workers}
    for image in request.images:
        if not image.image_ref.startswith(host + "/"):
            continue
        repo, _, tag = image.image_ref[len(host) + 1 :].rpartition(":")
        if not _REPO.fullmatch(repo) or not _TAG.fullmatch(tag):
            raise MaintenanceError("发现不含有效版本标签的登记，请核对镜像引用", 409)
        registered[repo, tag] = image
        nodes.update(image.synced_nodes)
    try:
        auth = docker_basic_auth(host)
    except RegistryAuthError:
        auth = None
    if auth is None:
        raise MaintenanceError("请先在主节点为训练服务用户登录新仓库", 403)

    async def inspect(node: str, ref: str) -> str | None:
        rec = cluster._workers.get(node)
        if node != cluster.config.node_id and (
            not rec
            or time.monotonic() - rec.last_seen_monotonic
            > cluster.config.limits.heartbeat_timeout_sec
        ):
            return None
        try:
            local = await cluster._executor_for(node).inspect_training_image(ref)
        except (httpx.HTTPError, OSError, RuntimeError, ValueError):
            return None
        return local.image_digest if local else None

    limit = asyncio.Semaphore(3)
    targets = sorted(nodes)
    async with httpx.AsyncClient(
        base_url=f"http://{host}",
        auth=auth,
        trust_env=False,
        follow_redirects=False,
        transport=transport,
        timeout=10,
        headers={"Accept": MANIFEST_ACCEPT_HEADER},
    ) as client:

        async def verify(repo: str, tag: str, image: RegisteredImage) -> dict:
            async with limit:
                r = await client.head(f"/v2/{repo}/manifests/{tag}")
                digest = None
                if r.status_code != 404:
                    r.raise_for_status()
                    digest = r.headers.get("docker-content-digest", "")
                    if not re.fullmatch("sha256:[a-f0-9]{64}", digest):
                        raise MaintenanceError("仓库未返回有效的清单摘要")
                local = await asyncio.gather(
                    *(inspect(node, image.image_ref) for node in targets)
                )
                return {
                    "id": image.id,
                    "image_ref": image.image_ref,
                    "expected_digest": image.image_digest,
                    "registry_digest": digest,
                    "nodes": dict(zip(targets, local, strict=True)),
                }

        extra = []
        try:
            async with asyncio.timeout(90):
                for repo in sorted({r for r, _ in registered}):
                    tags = await list_tags(client, repo)
                    extra.extend(
                        f"{host}/{repo}:{tag}"
                        for tag in sorted(tags)
                        if (repo, tag) not in registered
                    )
                items = await asyncio.gather(
                    *(verify(*key, im) for key, im in registered.items())
                )
        except RegistryError as exc:
            raise MaintenanceError(str(exc)) from None
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise MaintenanceError(
                f"核对仓库版本失败，HTTP {status}", 403 if status in (401, 403) else 502
            ) from None
        except (ValueError, TimeoutError, httpx.HTTPError):
            raise MaintenanceError("无法获取仓库版本，请检查连接和仓库状态") from None
    return {"items": items, "unregistered": extra}
