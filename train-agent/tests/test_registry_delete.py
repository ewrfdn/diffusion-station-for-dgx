from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_agent.registry import (
    RegistryAuthError,
    delete_from_private_registry,
    docker_basic_auth,
)

HOST = "nuc.example:5001"
REPO = "team/h3-diffsynth"
TAG = "2026.12.1-arm64"
REF = f"{HOST}/{REPO}:{TAG}"
PATH = f"/v2/{REPO}/manifests/{TAG}"
SHA = "sha256:" + "a" * 64
JOB = "0123456789abcdef01234567"
AUTH = base64.b64encode(b"worker:unit:test").decode()


def _manifest(digest: str = SHA) -> httpx.Response:
    return httpx.Response(200, headers={"Docker-Content-Digest": digest})


def _accepted(job_id: str = JOB) -> httpx.Response:
    return httpx.Response(202, headers={"X-NUC-Job-ID": job_id})


def _v2() -> httpx.Response:
    return httpx.Response(200, headers={"Docker-Distribution-Api-Version": "registry/2.0"})


class RegistryDeleteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        config = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"DOCKER_CONFIG": config}))
        self.file = Path(config) / "config.json"
        self.file.write_text(json.dumps({"auths": {HOST: {"auth": AUTH}}}), encoding="utf-8")
        self.calls: list[httpx.Request] = []

    async def delete(self, *responses, **kwargs):
        self.calls.clear()
        scripted = iter(responses)

        def respond(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            self.assertEqual(request.url.netloc, HOST.encode())
            response = next(scripted, None)
            self.assertIsNotNone(response, f"Unexpected {request.method} {request.url}")
            if isinstance(response, Exception):
                raise response
            return response

        args = {"image_ref": REF, "expected_digest": SHA, "configured_registry_host": HOST, "mode": "nuc"}
        return await delete_from_private_registry(**(args | kwargs), transport=httpx.MockTransport(respond))

    async def test_nuc_pinned_tag_only_waits_for_authenticated_removal(self) -> None:
        with patch("train_agent.registry.asyncio.sleep", new=AsyncMock()):
            result = await self.delete(
                _manifest(),
                _accepted(),
                _manifest(),
                httpx.Response(502),
                httpx.Response(503),
                httpx.ConnectError("offline"),
                httpx.Response(404),
                _v2(),
            )
        self.assertTrue(result.deleted)
        self.assertEqual((result.status, result.job_id, result.resolved_digest), ("deleted", JOB, SHA))
        self.assertEqual([r.method for r in self.calls], ["HEAD", "DELETE"] + ["HEAD"] * 5 + ["GET"])
        self.assertTrue(all(r.headers["Authorization"] == "Basic " + AUTH for r in self.calls))
        self.assertTrue(all(r.url.path == PATH for r in self.calls[:-1]))
        deletion = self.calls[1]
        self.assertEqual(deletion.headers["If-Match"], f'"{SHA}"')
        self.assertEqual(deletion.url.query, b"")
        self.assertEqual(deletion.content, b"")
        self.assertEqual(self.calls[-1].url.path, "/v2/")

    async def test_missing_malformed_and_other_credentials(self) -> None:
        self.file.unlink()
        self.assertIsNone(docker_basic_auth(HOST))
        self.assertFalse((await self.delete()).deleted)
        self.file.write_text(json.dumps({"auths": {"nuc.example:5002": {"auth": AUTH}}}))
        self.assertIsNone(docker_basic_auth(HOST))
        self.assertFalse((await self.delete()).deleted)
        for content in ("{", "[]", '{"auths":null}', json.dumps({"auths": {HOST: {"auth": "**bad**"}}})):
            self.file.write_text(content)
            with self.assertRaises(RegistryAuthError):
                docker_basic_auth(HOST)
            self.assertFalse((await self.delete()).deleted)
        self.assertEqual(self.calls, [])

    async def test_foreign_and_noncanonical_references_do_not_send_credentials(self) -> None:
        self.assertEqual((await self.delete(image_ref="elsewhere.example/team/h3:v1")).status, "skipped_external")
        for value in (
            f"{HOST}/{REPO}",
            f"{HOST}/{REPO}@{SHA}",
            f"{HOST}/{REPO}:latest",
            f"{HOST}/team/../x:v1",
            f"{HOST}//x:v1",
            REF + "?n=1",
            REF + "#hash",
            REF + "/bad",
        ):
            with self.subTest(image=value):
                self.assertFalse((await self.delete(image_ref=value)).deleted)
        self.assertFalse((await self.delete(expected_digest="sha256:aa")).deleted)
        self.assertFalse((await self.delete(mode="unknown")).deleted)

    async def test_fail_closed_for_auth_denial_drift_and_unverified_404(self) -> None:
        for response in (
            httpx.Response(401),
            httpx.Response(403),
            _manifest("sha256:" + "b" * 64),
            httpx.Response(200),
            httpx.Response(307, headers={"Location": "http://other/"}),
        ):
            result = await self.delete(response)
            self.assertFalse(result.deleted)
            self.assertEqual(len(self.calls), 1)
        for ping in (httpx.Response(401), httpx.Response(404), httpx.Response(200)):
            self.assertFalse((await self.delete(httpx.Response(404), ping)).deleted)
        absent = await self.delete(httpx.Response(404), _v2())
        self.assertTrue(absent.deleted)
        self.assertEqual(absent.status, "already_absent")
        self.assertFalse((await self.delete(_manifest(), httpx.Response(404), _manifest())).deleted)

    async def test_never_retry_delete_or_echo_gateway_payload(self) -> None:
        for code in (401, 403, 409, 412, 429, 503):
            with self.subTest(code=code):
                result = await self.delete(_manifest(), httpx.Response(code, text=AUTH))
                self.assertFalse(result.deleted)
                self.assertIn(str(code), result.error)
                self.assertNotIn(AUTH, repr(result))
        result = await self.delete(_manifest(), httpx.ReadError(AUTH))
        self.assertFalse(result.deleted)
        self.assertNotIn(AUTH, repr(result))

    async def test_acceptance_alone_does_not_authorize_local_removal(self) -> None:
        for response in (httpx.Response(200), httpx.Response(202), _accepted("invalid")):
            result = await self.delete(_manifest(), response)
            self.assertFalse(result.deleted)
            self.assertIsNone(result.job_id)
        for response in (httpx.Response(403), _manifest("sha256:" + "b" * 64)):
            result = await self.delete(_manifest(), _accepted(), response)
            self.assertFalse(result.deleted)
            self.assertEqual(result.job_id, JOB)
        result = await self.delete(_manifest(), _accepted(), _manifest(), timeout_sec=0.1)
        self.assertFalse(result.deleted)
        self.assertEqual(result.job_id, JOB)

    async def test_distribution_alias_on_next_page_blocks_digest_removal(self) -> None:
        first = httpx.Response(
            200,
            json={"name": REPO, "tags": [TAG]},
            headers={"Link": '<https://invalid.example/next>; rel="next"'},
        )
        second = httpx.Response(200, json={"name": REPO, "tags": ["alias"]})
        self.file.unlink()
        result = await self.delete(_manifest(), first, second, _manifest(), mode="distribution")
        self.assertFalse(result.deleted)
        self.assertFalse(any(r.method == "DELETE" or "Authorization" in r.headers for r in self.calls))
        self.assertEqual(self.calls[2].url.params["last"], TAG)
        self.assertEqual(self.calls[3].url.path, f"/v2/{REPO}/manifests/alias")

    async def test_distribution_rechecks_pin_after_listing_and_refuses_unknown_aliases(self) -> None:
        result = await self.delete(
            _manifest(),
            httpx.Response(200, json={"name": REPO, "tags": [TAG]}),
            _manifest("sha256:" + "b" * 64),
            mode="distribution",
        )
        self.assertFalse(result.deleted)
        self.assertFalse(any(r.method == "DELETE" for r in self.calls))
        result = await self.delete(
            _manifest(),
            httpx.Response(404),
            image_ref=f"{HOST}/{REPO}@{SHA}",
            mode="distribution",
        )
        self.assertFalse(result.deleted)
        self.assertFalse(any(r.method == "DELETE" for r in self.calls))
