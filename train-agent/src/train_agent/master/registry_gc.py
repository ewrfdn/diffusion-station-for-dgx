"""NUC maintenance uses a separate admin session. Never give it to a Docker client."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import secrets
import time
from contextlib import suppress

import httpx


class MaintenanceError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        self.status = status
        super().__init__(message)


def panel_origin(host: str) -> str:
    # The origin must come from local configuration, never an image ref or browser.
    ip, _, port = host.partition(":")
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        raise MaintenanceError("NUC 仓库地址无效", 409) from None
    if port != "5001" or not addr.is_private or addr.is_loopback or addr.is_link_local:
        raise MaintenanceError("请检查 NUC 局域网仓库地址和端口", 409)
    return f"http://{addr}:8080"


async def _request(
    client: httpx.AsyncClient, path: str, body: dict | None = None
) -> dict:
    try:
        response = await (
            client.get(path) if body is None else client.post(path, json=body)
        )
    except httpx.HTTPError:
        raise MaintenanceError(
            "无法确认 NUC 响应，请在管理面板核对任务，勿重复提交"
        ) from None
    if response.status_code in (401, 403):
        raise MaintenanceError("NUC 面板认证失败或会话失效，请检查面板管理员密码", 403)
    if response.status_code == 429:
        raise MaintenanceError("NUC 面板登录受限，请稍后再试", 429)
    if response.status_code in (400, 409, 422):
        raise MaintenanceError(
            "NUC 拒绝操作，仓库可能正忙或预演已失效，请核对后重新预演", 409
        )
    if response.status_code != 200:
        raise MaintenanceError(f"NUC 面板 HTTP {response.status_code}，请检查维护记录")
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise MaintenanceError("NUC 面板响应无效")
    return data


async def _job(client: httpx.AsyncClient, op: str, body: dict) -> dict:
    accepted = await _request(client, "/api/registry/" + op, body)
    jid = accepted.get("id")
    if not isinstance(jid, str) or not re.fullmatch("[0-9a-f]{24}", jid):
        raise MaintenanceError("NUC 没有返回有效的维护任务编号")
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        items = (await _request(client, "/api/registry/jobs")).get("items")
        if not isinstance(items, list):
            break
        row = next(
            (r for r in items if isinstance(r, dict) and r.get("id") == jid), None
        )
        if not row or row.get("op") != op or row.get("deep") is not False:
            break
        if row.get("status") == "failed":
            raise MaintenanceError(
                f"NUC 维护任务 {jid} 失败，请检查仓库后重新预演", 409
            )
        if row.get("status") == "success":
            if all(type(row.get(k)) is int and row[k] >= 0 for k in ("count", "bytes")):
                return row
            break
        if row.get("status") != "running":
            break
        await asyncio.sleep(1)
    raise MaintenanceError(
        f"无法确认 NUC 任务 {jid} 是否完成，请在面板核对，勿重复执行"
    )


async def _logout(client: httpx.AsyncClient) -> None:
    with suppress(httpx.HTTPError):
        await client.post("/api/logout", json={}, timeout=3)
    await client.aclose()


class RegistryGC:
    """One short-lived preview per cluster. The opaque handle never contains a cookie."""

    def __init__(self, host: str, *, transport: httpx.AsyncBaseTransport | None = None):
        self.host = host
        self.transport = transport
        self._client: httpx.AsyncClient | None = None
        self._handle = ""
        self._preview_id = ""
        self._expires = 0
        self._timer: asyncio.TimerHandle | None = None

    def _take(self) -> httpx.AsyncClient | None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        client, self._client = self._client, None
        self._handle = ""
        return client

    def _expire(self) -> None:
        client = self._take()
        if client:
            asyncio.create_task(_logout(client))

    async def close(self) -> None:
        client = self._take()
        if client:
            await _logout(client)

    async def preview(self, password: str) -> dict:
        origin = panel_origin(self.host)
        client = httpx.AsyncClient(
            base_url=origin,
            timeout=10,
            trust_env=False,
            follow_redirects=False,
            headers={"Origin": origin, "X-NUC-Request": "1"},
            transport=self.transport,
        )
        try:
            await _request(client, "/api/login", {"password": password})
            del password
            if not client.cookies.get("nuc-lan"):
                raise MaintenanceError("NUC 未建立维护会话", 403)
            await self.close()
            row = await _job(client, "preview", {"deep": False})
            expires = row.get("expires")
            if (
                type(expires) is not int
                or expires <= time.time()
                or row.get("manifests")
            ):
                raise MaintenanceError("普通回收预演无效或已过期，请在面板核对", 409)
            # Reuse exactly this panel session once, bounded by the NUC's own deadline.
            result = {
                "count": row["count"],
                "bytes": row["bytes"],
                "expires": expires,
                "preview": "",
            }
            if row["count"]:
                self._expires = min(expires, int(time.time()) + 600)
                self._handle = secrets.token_hex(24)
                self._preview_id = row["id"]
                self._client = client
                self._timer = asyncio.get_running_loop().call_later(
                    self._expires - time.time(), self._expire
                )
                result.update(preview=self._handle, expires=self._expires)
            return result
        finally:
            if self._client is not client:
                await _logout(client)

    async def collect(self, preview: str, confirm: str) -> dict:
        if (
            confirm != "GC"
            or not preview.isascii()
            or not self._client
            or time.time() >= self._expires
            or not secrets.compare_digest(preview, self._handle)
        ):
            raise MaintenanceError("确认文字无效或预演已失效，请重新核对", 409)
        client = self._take()
        assert client is not None
        try:
            row = await _job(
                client,
                "gc",
                {"preview": self._preview_id, "confirm": "GC", "backup": False},
            )
            return {"count": row["count"], "bytes": row["bytes"]}
        finally:
            await _logout(client)
