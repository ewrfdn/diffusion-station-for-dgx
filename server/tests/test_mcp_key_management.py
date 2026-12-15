import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.tests.test_caption_soft_delete import _make_settings


API = "/api/mcp-keys"
LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
ACCEPT = {"Accept": "application/json, text/event-stream"}


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


class McpKeyManagementTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = _make_settings(root)
        self.admin = bearer(self.settings.token)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))

    def client(self, **options):
        return TestClient(create_app(replace(self.settings, **options)), base_url="http://127.0.0.1:8100")

    def create(self, client, name):
        response = client.post(API, headers=self.admin, json={"name": name})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        item = response.json()
        self.assertTrue(item["enabled"])
        self.assertEqual(item["source"], "managed")
        self.assertIsNone(item["last_used_at"])
        self.assertNotIn(item["token"], item["masked_key"])
        return item

    def metadata(self, client):
        response = client.get(API, headers=self.admin)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(response.json()["local_endpoint"], "http://127.0.0.1:8100/mcp")
        self.assertNotIn('"token"', response.text)
        return {k["id"]: k for k in response.json()["items"]}

    def test_first_key_live_rotation_usage_and_revocation(self):
        with self.client() as client:
            self.assertEqual(self.metadata(client), {})
            self.assertEqual(client.post("/mcp", json=LIST).status_code, 404)
            one = self.create(client, "  工作台助手  ")
            two = self.create(client, "其他客户端")
            self.assertNotEqual(one["token"], two["token"])
            path = f"{API}/{one['id']}"
            auth = {**ACCEPT, **bearer(one["token"])}
            second = {**ACCEPT, "X-API-Key": two["token"]}
            items = self.metadata(client)
            self.assertEqual(items[one["id"]]["name"], "工作台助手")
            self.assertEqual(len(items), 2)
            for key in (one, two):
                self.assertNotIn(key["token"], str(items))
            self.assertEqual(client.get("/mcp", headers=auth).status_code, 405)
            self.assertEqual(client.post("/mcp", json=LIST, headers={**auth, **second}).status_code, 401)
            self.assertEqual(client.post("/mcp", json=LIST, headers={**auth, "Host": "invalid.test"}).status_code, 421)
            self.assertIsNone(self.metadata(client)[one["id"]]["last_used_at"])
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 200)
            items = self.metadata(client)
            used = items[one["id"]]["last_used_at"]
            self.assertTrue(used)
            self.assertIsNone(items[two["id"]]["last_used_at"])
            disabled = client.patch(path, headers=self.admin, json={"enabled": False})
            self.assertFalse(disabled.json()["enabled"])
            self.assertNotIn(one["token"], disabled.text)
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 401)
            self.assertEqual(client.post("/mcp", headers=second, json=LIST).status_code, 200)
            self.assertEqual(self.metadata(client)[one["id"]]["last_used_at"], used)
        with self.client() as client:
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 401)
            revealed = client.post(f"{path}/reveal", headers=self.admin, json={})
            self.assertEqual(revealed.headers["Cache-Control"], "no-store")
            self.assertEqual(revealed.json(), {"token": one["token"]})
            self.assertTrue(client.patch(path, headers=self.admin, json={"enabled": True}).json()["enabled"])
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 200)
            self.assertEqual(client.delete(path, headers=self.admin).json(), {"deleted": True})
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 401)
            self.assertEqual(client.post(f"{path}/reveal", headers=self.admin).status_code, 404)
            self.assertEqual(client.post("/mcp", headers=second, json=LIST).status_code, 200)
            self.assertEqual(client.delete(f"{API}/{two['id']}", headers=self.admin).status_code, 200)
            self.assertEqual(client.post("/mcp", headers=second, json=LIST).status_code, 404)

    def test_admin_only_and_cookie_login(self):
        with self.client() as client:
            key = self.create(client, "工作台测试")
            path = f"{API}/{key['id']}"
            for headers in ({}, bearer(key["token"]), {"X-API-Key": key["token"]}, bearer(self.settings.train_agent_token)):
                for request in (
                    client.get(API, headers=headers),
                    client.post(API, headers=headers, json={"name": "禁止新增"}),
                    client.post(f"{path}/reveal", headers=headers, json={}),
                    client.patch(path, headers=headers, json={"enabled": False}),
                    client.delete(path, headers=headers),
                ):
                    self.assertEqual(request.status_code, 401)
                    self.assertNotIn(key["token"], request.text)
            client.post("/api/auth/login", json={"password": self.settings.password}).raise_for_status()
            self.assertEqual(len(client.get(API).json()["items"]), 1)
            self.assertEqual(client.post(f"{path}/reveal", json={}).json()["token"], key["token"])
            for body in ({"name": "   "}, {"name": "长" * 81}, {"name": "指定", "token": key["token"]}):
                invalid = client.post(API, json=body)
                self.assertEqual(invalid.status_code, 422)
                self.assertNotIn(key["token"], invalid.text)
            self.assertEqual(client.patch(path, json={"enabled": "false"}).status_code, 422)
            self.assertEqual(client.patch(path, json={"enabled": True, "token": "bad"}).status_code, 422)
            self.assertEqual(client.post(API, json={"name": "工作台测试"}).status_code, 409)

    def test_env_key_can_be_revoked_even_on_restart(self):
        token = token_urlsafe(32)
        auth = {**ACCEPT, **bearer(token)}
        with self.client(mcp_api_key=token) as client:
            row, = self.metadata(client).values()
            self.assertEqual(row["source"], "env")
            path = f"{API}/{row['id']}"
            self.assertEqual(client.post(f"{path}/reveal", headers=self.admin).json()["token"], token)
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 200)
            self.assertTrue(self.metadata(client)[row["id"]]["last_used_at"])
            client.patch(path, headers=self.admin, json={"enabled": False}).raise_for_status()
        with self.client(mcp_api_key=token) as client:
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 404)
            client.delete(path, headers=self.admin).raise_for_status()
        with self.client(mcp_api_key=token) as client:
            self.assertFalse(self.metadata(client))
            self.assertEqual(client.post("/mcp", headers=auth, json=LIST).status_code, 404)

    def test_public_origin_works_without_env_key(self):
        with self.assertRaises(ValueError):
            replace(self.settings, mcp_public_origin="https://*.example.com")
        origin = "https://workbench.example.com"
        with self.client(mcp_public_origin=origin) as client:
            self.assertEqual(client.get(API, headers=self.admin).json()["public_origin"], origin)
            key = self.create(client, "远程客户端")
            headers = {**ACCEPT, **bearer(key["token"]), "Origin": origin}
            self.assertEqual(client.post(origin + "/mcp", headers=headers, json=LIST).status_code, 200)
