from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

import httpx

MANIFEST_ACCEPT_HEADER = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


@dataclass(frozen=True)
class RegistryDeleteOutcome:
    deleted: bool
    status: str  # deleted | already_absent | skipped_external | skipped_shared_digest | delete_disabled | error
    resolved_digest: str | None = None
    error: str | None = None


def _normalize_host(host: str) -> str:
    cleaned = host.strip().lower()
    for prefix in ("https://", "http://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.rstrip("/")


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


async def delete_from_private_registry(
    *,
    image_ref: str,
    expected_digest: str,
    configured_registry_host: str,
    scheme: str = "http",
    timeout_sec: float = 20.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> RegistryDeleteOutcome:
    """Delete an image manifest from the cluster's private Docker Registry v2.

    Only operates when `image_ref`'s registry host matches `configured_registry_host`.
    """
    try:
        ref_host, repo, reference = parse_image_ref(image_ref)
    except ValueError as exc:
        return RegistryDeleteOutcome(deleted=False, status="error", error=str(exc))

    norm_ref_host = _normalize_host(ref_host)
    norm_cfg_host = _normalize_host(configured_registry_host)
    if not norm_ref_host or not norm_cfg_host or norm_ref_host != norm_cfg_host:
        return RegistryDeleteOutcome(
            deleted=False,
            status="skipped_external",
            error=None,
        )

    base_url = f"{scheme}://{norm_cfg_host}"
    encoded_repo = "/".join(quote(seg, safe="") for seg in repo.split("/"))
    headers = {"Accept": MANIFEST_ACCEPT_HEADER}
    norm_expected = expected_digest.strip()

    try:
        async with httpx.AsyncClient(timeout=timeout_sec, transport=transport) as client:
            digest_to_delete: str | None = None

            head_url = f"{base_url}/v2/{encoded_repo}/manifests/{quote(reference, safe=':')}"
            head_resp = await client.head(head_url, headers=headers)

            if head_resp.status_code == 200:
                tag_digest = (head_resp.headers.get("Docker-Content-Digest") or "").strip()
                if norm_expected and tag_digest and tag_digest != norm_expected:
                    # Tag now points to a newer digest; only delete the registered expected_digest if still present
                    exp_head = await client.head(
                        f"{base_url}/v2/{encoded_repo}/manifests/{quote(norm_expected, safe=':')}",
                        headers=headers,
                    )
                    if exp_head.status_code == 404:
                        return RegistryDeleteOutcome(
                            deleted=True,
                            status="already_absent",
                            resolved_digest=norm_expected,
                        )
                    digest_to_delete = norm_expected
                else:
                    digest_to_delete = tag_digest or norm_expected
            elif head_resp.status_code == 404:
                if norm_expected.startswith("sha256:"):
                    exp_head = await client.head(
                        f"{base_url}/v2/{encoded_repo}/manifests/{quote(norm_expected, safe=':')}",
                        headers=headers,
                    )
                    if exp_head.status_code == 404:
                        return RegistryDeleteOutcome(
                            deleted=True,
                            status="already_absent",
                            resolved_digest=norm_expected,
                        )
                    if exp_head.status_code == 200:
                        digest_to_delete = (exp_head.headers.get("Docker-Content-Digest") or norm_expected).strip()
                    else:
                        return RegistryDeleteOutcome(
                            deleted=False,
                            status="error",
                            error=f"Registry HEAD digest returned HTTP {exp_head.status_code}",
                        )
                else:
                    return RegistryDeleteOutcome(deleted=True, status="already_absent")
            else:
                return RegistryDeleteOutcome(
                    deleted=False,
                    status="error",
                    error=f"Registry HEAD manifest returned HTTP {head_resp.status_code}",
                )

            if not digest_to_delete:
                return RegistryDeleteOutcome(
                    deleted=False,
                    status="error",
                    error="Registry did not return Docker-Content-Digest and no expected digest was provided",
                )

            del_url = f"{base_url}/v2/{encoded_repo}/manifests/{quote(digest_to_delete, safe=':')}"
            del_resp = await client.delete(del_url, headers=headers)
            if del_resp.status_code in (200, 202):
                return RegistryDeleteOutcome(
                    deleted=True,
                    status="deleted",
                    resolved_digest=digest_to_delete,
                )
            if del_resp.status_code == 404:
                return RegistryDeleteOutcome(
                    deleted=True,
                    status="already_absent",
                    resolved_digest=digest_to_delete,
                )
            if del_resp.status_code == 405:
                return RegistryDeleteOutcome(
                    deleted=False,
                    status="delete_disabled",
                    resolved_digest=digest_to_delete,
                    error="私有镜像仓库未开启删除 API，请在 train-registry 容器配置 REGISTRY_STORAGE_DELETE_ENABLED=true",
                )
            return RegistryDeleteOutcome(
                deleted=False,
                status="error",
                resolved_digest=digest_to_delete,
                error=f"Registry DELETE returned HTTP {del_resp.status_code}: {del_resp.text[:240]}",
            )
    except httpx.HTTPError as exc:
        return RegistryDeleteOutcome(
            deleted=False,
            status="error",
            error=f"无法连接私有镜像仓库 {norm_cfg_host}: {exc}",
        )
