from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

MANIFEST_ACCEPT_HEADER = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)

_REPO = re.compile(r"[a-z0-9]+(?:(?:[._/]|__|-+)[a-z0-9]+)*")
_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_JOB_ID = re.compile(r"[0-9a-f]{24}")


class RegistryError(Exception):
    """Safe diagnostic for registry operations. Never include a server body or credentials."""


class RegistryAuthError(RegistryError):
    pass


class _Unavailable(RegistryError):
    pass


def docker_basic_auth(host: str) -> httpx.BasicAuth | None:
    """Read the service user's Docker login for this exact authority on every operation."""
    config_dir = os.environ.get("DOCKER_CONFIG") or Path.home() / ".docker"
    try:
        data = json.loads((Path(config_dir) / "config.json").read_text(encoding="utf-8"))
        auths = data.get("auths", {})
        if not isinstance(auths, dict):
            raise TypeError
        if host not in auths:
            return None
        encoded = auths[host]["auth"]
        if not isinstance(encoded, str):
            raise TypeError
        raw = base64.b64decode(encoded, validate=True)
        user, _, password = raw.partition(b":")
        if not user or not password:
            raise ValueError
        return httpx.BasicAuth(user, password)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise RegistryAuthError("无法读取仓库的 Docker Basic 登录凭据，请检查训练服务用户的 Docker 配置") from None


@dataclass(frozen=True)
class RegistryDeleteOutcome:
    deleted: bool
    status: str  # deleted | already_absent | skipped_external | skipped_shared_digest | delete_disabled | error
    resolved_digest: str | None = None
    error: str | None = None
    job_id: str | None = None


def _normalize_host(host: str) -> str:
    cleaned = host.strip().lower()
    return re.sub(r"^https?://", "", cleaned).rstrip("/")


def parse_image_ref(image_ref: str) -> tuple[str, str, str]:
    """Parse `<registry>/<repo>:<tag>` or `<registry>/<repo>@<digest>` into `(registry_host, repository, reference)`."""
    raw = image_ref.strip()
    if not raw:
        raise ValueError("image_ref must not be empty")

    first, sep, rest = raw.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        registry_host = first
        path_and_ref = rest
    else:
        registry_host = ""
        path_and_ref = raw

    if not path_and_ref:
        raise ValueError(f"Invalid image_ref (missing repository): {image_ref!r}")

    if "@" in path_and_ref:
        repo, _, reference = path_and_ref.partition("@")
    elif ":" in path_and_ref:
        repo, _, reference = path_and_ref.rpartition(":")
    else:
        repo, reference = path_and_ref, "latest"

    repo = repo.strip("/")
    reference = reference.strip()
    if not repo or not reference:
        raise ValueError(f"Invalid image_ref: {image_ref!r}")
    return registry_host, repo, reference


def _http_error(status: int) -> RegistryError:
    hints = {
        401: "仓库认证失败，请以训练服务用户重新执行 docker login",
        403: "仓库拒绝访问，请检查账号删除权限或标签保护设置",
        409: "仓库正在维护，请稍后再试",
        412: "标签摘要已变化，请重新核对镜像",
        429: "仓库请求受限，请稍后再试",
        503: "仓库暂不可用，请核对维护状态",
    }
    cls = _Unavailable if status in (502, 503, 504) else RegistryError
    return cls(f"{hints.get(status, '仓库请求失败')}（HTTP {status}）")


async def list_tags(client: httpx.AsyncClient, repo: str, *, missing_ok: bool = True) -> set[str]:
    """List only the requested repository. Never send Basic auth to a Link URL."""
    if len(repo) > 255 or not _REPO.fullmatch(repo):
        raise RegistryError("无效的仓库名称")
    tags: set[str] = set()
    params = {"n": "200"}
    for _ in range(50):
        response = await client.get(f"/v2/{repo}/tags/list", params=params)
        if missing_ok and response.status_code == 404 and not tags:
            return set()
        if response.status_code != 200:
            raise _http_error(response.status_code)
        body = response.json()
        values = body.get("tags") if isinstance(body, dict) else None
        if (
            not isinstance(values, list)
            or body.get("name") != repo
            or any(not isinstance(t, str) or not _TAG.fullmatch(t) for t in values)
        ):
            raise RegistryError("仓库返回了无效的版本列表")
        if not values:
            if "link" in response.headers:
                break
            return tags
        if values[-1] in tags:
            break
        tags.update(values)
        if "link" not in response.headers and len(values) < 200:
            return tags
        params["last"] = values[-1]
    raise RegistryError("无法获取完整的仓库版本列表")


async def _manifest_digest(client: httpx.AsyncClient, path: str) -> str | None:
    response = await client.head(path)
    if response.status_code == 404:
        # An unrecognised route or wrong endpoint must not authorize local deletion.
        ping = await client.get("/v2/")
        if ping.status_code != 200:
            raise _http_error(ping.status_code)
        if ping.headers.get("Docker-Distribution-Api-Version") != "registry/2.0":
            raise RegistryError("无法确认仓库返回的 404 来自 Registry v2")
        return None
    if response.status_code != 200:
        raise _http_error(response.status_code)
    digest = response.headers.get("Docker-Content-Digest", "")
    if not _DIGEST.fullmatch(digest):
        raise RegistryError("仓库未返回有效的清单摘要")
    return digest


async def _check_distribution_aliases(
    client: httpx.AsyncClient,
    repo: str,
    ref: str,
    expected: str,
) -> None:
    # Distribution deletes by digest. Refuse to delete another tag's manifest.
    tags = await list_tags(client, repo, missing_ok=False)
    if not _DIGEST.fullmatch(ref) and ref not in tags:
        raise RegistryError("仓库标签列表与清单不一致，请重新核对")
    for tag in tags - {ref}:
        digest = await _manifest_digest(client, f"/v2/{repo}/manifests/{tag}")
        if digest is None:
            raise RegistryError("仓库标签列表已变化，请重新核对")
        if digest == expected:
            raise RegistryError("其他版本仍引用此摘要，不能按摘要删除")
    if await _manifest_digest(client, f"/v2/{repo}/manifests/{ref}") != expected:
        raise RegistryError("核对仓库标签期间摘要已变化，请重新核对")


async def _wait_for_removal(client: httpx.AsyncClient, path: str, expected: str) -> None:
    # NUC pauses the whole registry during maintenance. Retry reads only, never DELETE.
    delay = 0.25
    while True:
        try:
            current = await _manifest_digest(client, path)
            if current is None:
                return
            if current != expected:
                raise RegistryError("删除期间标签已指向其他摘要，请重新核对")
        except (_Unavailable, httpx.TransportError):
            pass
        await asyncio.sleep(delay)
        delay = min(delay * 2, 2.0)


async def delete_from_private_registry(
    *,
    image_ref: str,
    expected_digest: str,
    configured_registry_host: str,
    mode: str = "distribution",
    scheme: str = "http",
    timeout_sec: float = 90.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> RegistryDeleteOutcome:
    """Remove a pinned tag via NUC or a non-shared manifest via Distribution."""
    try:
        ref_host, repo, ref = parse_image_ref(image_ref)
    except ValueError:
        return RegistryDeleteOutcome(False, "error", error="无效的镜像地址")
    host = _normalize_host(configured_registry_host)
    if not host or ref_host.lower() != host:
        return RegistryDeleteOutcome(False, "skipped_external")

    digest_ref = bool(_DIGEST.fullmatch(ref))
    if mode not in ("nuc", "distribution") or scheme not in ("http", "https"):
        return RegistryDeleteOutcome(False, "error", error="仓库模式或协议无效")
    if configured_registry_host.strip().lower().startswith("https://"):
        scheme = "https"
    if (
        not re.fullmatch(r"(?:[a-z0-9][a-z0-9.-]*|\[[a-f0-9:]+\])(?::\d{1,5})?", host)
        or len(repo) > 255
        or not _REPO.fullmatch(repo)
        or not _DIGEST.fullmatch(expected_digest)
        or (digest_ref and (mode == "nuc" or ref != expected_digest))
        or (not digest_ref and (not _TAG.fullmatch(ref) or ref == "latest"))
        or image_ref != f"{ref_host}/{repo}{'@' if digest_ref else ':'}{ref}"
    ):
        return RegistryDeleteOutcome(False, "error", error="需提供明确的非 latest 版本及有效的 SHA256 摘要")

    path = f"/v2/{repo}/manifests/{ref}"
    job_id = None
    try:
        auth = docker_basic_auth(host)
        if mode == "nuc" and auth is None:
            raise RegistryAuthError("请先在主节点以训练服务用户登录新仓库")
        async with (
            asyncio.timeout(timeout_sec),
            httpx.AsyncClient(
                base_url=f"{scheme}://{host}",
                auth=auth,
                timeout=min(20.0, timeout_sec),
                transport=transport,
                headers={"Accept": MANIFEST_ACCEPT_HEADER},
                follow_redirects=False,
                trust_env=False,
            ) as client,
        ):
            current = await _manifest_digest(client, path)
            if current is None:
                return RegistryDeleteOutcome(True, "already_absent", expected_digest)
            if current != expected_digest:
                raise RegistryError("标签摘要与登记不一致，请重新核对镜像")
            if mode == "nuc":
                response = await client.delete(path, headers={"If-Match": f'"{expected_digest}"'})
            else:
                await _check_distribution_aliases(client, repo, ref, expected_digest)
                response = await client.delete(f"/v2/{repo}/manifests/{expected_digest}")

            if response.status_code == 405:
                return RegistryDeleteOutcome(False, "delete_disabled", expected_digest, "镜像仓库未开启删除 API")
            if response.status_code == 404:
                if await _manifest_digest(client, path) is None:
                    return RegistryDeleteOutcome(True, "already_absent", expected_digest)
                raise RegistryError("删除接口返回 404，但标签仍然存在")
            if mode == "nuc":
                if response.status_code != 202:
                    raise _http_error(response.status_code)
                candidate = response.headers.get("X-NUC-Job-ID", "")
                if not _JOB_ID.fullmatch(candidate):
                    raise RegistryError("仓库未返回有效的删除任务编号，请核对维护记录")
                job_id = candidate
            elif response.status_code not in (200, 202):
                raise _http_error(response.status_code)
            await _wait_for_removal(client, path, expected_digest)
            return RegistryDeleteOutcome(True, "deleted", expected_digest, job_id=job_id)
    except RegistryError as exc:
        error = str(exc)
    except (TimeoutError, httpx.TimeoutException):
        error = "未能在时限内确认标签已删除，请核对仓库维护记录"
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        error = "无法核对镜像仓库响应，请检查连接和仓库状态"
    return RegistryDeleteOutcome(False, "error", expected_digest, error, job_id)
