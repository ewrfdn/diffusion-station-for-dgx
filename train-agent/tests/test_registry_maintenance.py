from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from train_agent.config import AgentConfig, AuthConfig, NetworkConfig, PathsConfig
from train_agent.docker_runner import DockerRunner
from train_agent.master.api import create_master_app
from train_agent.master.registry_gc import MaintenanceError, RegistryGC, panel_origin
from train_agent.master.registry_verify import VerifyRequest, verify_images
from train_agent.models import TrainingImageInfo
from train_agent.registry import RegistryDeleteOutcome

HOST = "192.168.50.149:5001"
REF = HOST + "/test/image:v1"
SHA = "sha256:" + "a" * 64
HEADERS = {"Authorization": "Bearer srv"}
IMAGE = TrainingImageInfo(image_id=SHA, image_digest=SHA)
DELETE = "/api/v1/images/delete"
GC = "/api/v1/images/gc/"


@pytest.fixture
def cluster(tmp_path):
    cfg = AgentConfig(
        role="master",
        node_id="spark-0",
        network=NetworkConfig(registry_host=HOST, registry_mode="nuc"),
        auth=AuthConfig(server_token="srv", cluster_secret="cluster"),
        paths=PathsConfig(state_dir=tmp_path / "state", work_root=tmp_path / "work"),
    )
    docker = MagicMock()
    docker.inspect_training_image.return_value = IMAGE
    docker.remove_image.return_value = (True, True, "Untagged")
    app = create_master_app(cfg, docker=docker, enable_watchdog=False)
    with TestClient(app, headers=HEADERS) as client:
        yield client, app.state.orchestrator, docker


class Panel:
    def __init__(self):
        self.calls = []
        self.job = {}
        self.status = "success"
        self.count = 2

    def __call__(self, req):
        path = req.url.path
        self.calls.append(path)
        assert req.url.host == HOST.split(":")[0] and req.url.port == 8080
        assert req.headers["origin"] == "http://192.168.50.149:8080"
        assert req.headers["x-nuc-request"] == "1"
        assert "authorization" not in req.headers
        if path == "/api/login":
            if json.loads(req.content) != {"password": "panel-only"}:
                return httpx.Response(403, text="untrusted credential echo")
            return httpx.Response(
                200,
                headers={"Set-Cookie": "nuc-lan=cookie-only; Path=/; HttpOnly"},
                json={"ok": True},
            )
        if path == "/api/logout":
            return httpx.Response(200, json={"ok": True})
        assert req.headers["cookie"] == "nuc-lan=cookie-only"
        if path == "/api/registry/jobs":
            return httpx.Response(
                200,
                json={
                    "items": [
                        dict(
                            self.job,
                            status=self.status,
                            count=self.count,
                            bytes=200,
                            expires=int(time.time()) + 600,
                            message="untrusted",
                        )
                    ]
                },
            )
        if path == "/api/registry/preview":
            assert json.loads(req.content) == {"deep": False}
            self.job = {"id": "a" * 24, "deep": False, "op": "preview"}
        else:
            assert path == "/api/registry/gc"
            assert json.loads(req.content) == {
                "preview": "a" * 24,
                "confirm": "GC",
                "backup": False,
            }
            self.job = {"id": "b" * 24, "deep": False, "op": "gc"}
        return httpx.Response(200, json=self.job)


def test_gc_separate_session_one_shot_and_redaction(cluster):
    client, master, docker = cluster
    panel = Panel()
    master.registry_gc.transport = httpx.MockTransport(panel)
    for bad in [{"password": "bad", "deep": True}, {"password": "bad"}]:
        r = client.post(GC + "preview", json=bad)
        assert r.status_code in (400, 403)
        assert "bad" not in r.text and "untrusted" not in r.text
    r = client.post(GC + "preview", json={"password": "panel-only"})
    assert (
        r.status_code == 200 and r.json()["count"] == 2 and "cookie-only" not in r.text
    )
    assert "panel-only" not in r.text and "/api/registry/gc" not in panel.calls
    for handle, word in (("a" * 24, "GC"), (r.json()["preview"], "yes")):
        assert (
            client.post(
                GC + "collect", json={"preview": handle, "confirm": word}
            ).status_code
            == 409
        )
    body = {"preview": r.json()["preview"], "confirm": "GC"}
    assert client.post(GC + "collect", json=body).json() == {"count": 2, "bytes": 200}
    assert client.post(GC + "collect", json=body).status_code == 409
    assert (
        panel.calls[-1] == "/api/logout" and panel.calls.count("/api/registry/gc") == 1
    )
    docker.run_registry_gc.assert_not_called()


def test_gc_rejected_when_busy_and_no_automatic_collection(cluster):
    client, master, docker = cluster
    panel = Panel()
    master.registry_gc.transport = httpx.MockTransport(panel)
    master._jobs["busy"] = SimpleNamespace(status="running")
    assert (
        client.post(GC + "preview", json={"password": "panel-only"}).status_code == 409
    )
    assert (
        client.post(DELETE, json={"image_ref": REF, "image_digest": SHA}).status_code
        == 409
    )
    assert not panel.calls
    master._jobs.clear()
    panel.count = 0
    assert (
        client.post(GC + "preview", json={"password": "panel-only"}).json()["preview"]
        == ""
    )
    assert panel.calls[-1] == "/api/logout"
    panel.status = "failed"
    r = client.post(GC + "preview", json={"password": "panel-only"})
    assert r.status_code == 409 and "untrusted" not in r.text
    assert "/api/registry/gc" not in panel.calls
    docker.remove_image.assert_not_called()


def test_gc_expiry_and_panel_address():
    for bad in (
        "127.0.0.1:5001",
        "example.com:5001",
        "192.168.0.1:5000",
        "localhost@10.0.0.1:5001",
    ):
        with pytest.raises(MaintenanceError):
            panel_origin(bad)

    async def run():
        panel = Panel()
        gc = RegistryGC(HOST, transport=httpx.MockTransport(panel))
        result = await gc.preview("panel-only")
        with (
            patch(
                "train_agent.master.registry_gc.time.time",
                return_value=result["expires"],
            ),
            pytest.raises(MaintenanceError),
        ):
            await gc.collect(result["preview"], "GC")
        await gc.close()
        assert "/api/registry/gc" not in panel.calls

    asyncio.run(run())


def test_delete_nuc_tag_only_drift_offline_and_job_id(cluster):
    client, _master, docker = cluster
    body = {"image_ref": REF, "image_digest": SHA, "run_gc": True}
    with patch(
        "train_agent.master.orchestrator.delete_from_private_registry",
        new_callable=AsyncMock,
    ) as delete:
        assert (
            client.post(DELETE, json=dict(body, target_nodes=["offline"])).status_code
            == 409
        )
        docker.inspect_training_image.return_value = IMAGE.model_copy(
            update={"image_digest": "sha256:" + "b" * 64}
        )
        assert client.post(DELETE, json=body).status_code == 409
        delete.assert_not_called()
        docker.inspect_training_image.return_value = IMAGE
        delete.return_value = RegistryDeleteOutcome(False, "error", error="拒绝删除")
        assert client.post(DELETE, json=body).json()["registry_error"] == "拒绝删除"
        docker.remove_image.assert_not_called()
        delete.return_value = RegistryDeleteOutcome(
            True, "deleted", SHA, job_id="a" * 24
        )
        res = client.post(DELETE, json=body).json()
        assert res["gc_status"] == "confirmation_required" and not res["gc_ran"]
        assert res["registry_job_id"] == "a" * 24 and res["deleted_nodes"] == [
            "spark-0"
        ]
        assert delete.await_args.kwargs["mode"] == "nuc"
        docker.remove_image.assert_called_once_with(REF, SHA)
        docker.run_registry_gc.assert_not_called()


def test_local_delete_verifies_digest_immediately_before_removing():
    runner = DockerRunner()
    p = SimpleNamespace(
        returncode=0, stdout=json.dumps([{"RepoTags": [REF], "RepoDigests": []}])
    )
    with patch.object(runner, "_run_cmd", return_value=p) as cmd:
        assert runner.remove_image(REF, SHA)[0] is False
        cmd.assert_called_once()


def test_verify_registry_drift_does_not_modify_or_pull(cluster):
    _, master, docker = cluster
    req = VerifyRequest(
        images=[
            {
                "id": "one",
                "image_ref": REF,
                "image_digest": SHA,
                "synced_nodes": ["spark-0", "spark-1"],
            },
            {"id": "two", "image_ref": "other:5001/test/image:v1", "image_digest": SHA},
        ]
    )

    def handler(r):
        assert r.url.host == "192.168.50.149" and r.method in ("GET", "HEAD")
        if r.method == "HEAD":
            return httpx.Response(
                200, headers={"Docker-Content-Digest": "sha256:" + "b" * 64}
            )
        return httpx.Response(200, json={"name": "test/image", "tags": ["v1", "v2"]})

    with patch(
        "train_agent.master.registry_verify.docker_basic_auth",
        return_value=httpx.BasicAuth("u", "p"),
    ):
        data = asyncio.run(
            verify_images(master, req, transport=httpx.MockTransport(handler))
        )
    assert data["unregistered"] == [HOST + "/test/image:v2"]
    (row,) = data["items"]
    assert row["registry_digest"] != SHA and row["nodes"] == {
        "spark-0": SHA,
        "spark-1": None,
    }
    docker.pull_image.assert_not_called()
    docker.remove_image.assert_not_called()
