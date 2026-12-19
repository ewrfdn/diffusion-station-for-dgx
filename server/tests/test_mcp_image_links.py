"""Exercise the public signed image boundary against real, temporary workbench data."""

import json
import logging
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlsplit

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.tests.test_caption_soft_delete import (
    _create_sample_caption_dir,
    _make_settings,
    _seed_caption_task,
)

LOCAL = "http://127.0.0.1:8100"
REMOTE = "https://images.example.com:8443"


class McpImageLinkTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = replace(_make_settings(self.root), mcp_api_key=token_urlsafe(32))
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.folder = self.root / "private" / "collection"
        self.files = _create_sample_caption_dir(self.folder)

    def start(self, origin=""):
        return TestClient(create_app(replace(self.settings, mcp_public_origin=origin)), base_url=LOCAL)

    def seed(self, client):
        state = client.app.state
        self.task = _seed_caption_task(state.tasks.data, state.captions, self.folder, self.files)

    def call(self, client, token=None, item_id=None):
        args = {"task_id": self.task}
        name = "list_caption_items"
        if item_id is not None:
            name = "review_caption"
            args.update(item_id=item_id, include_image=False)
        response = client.post("/mcp", headers={
            "X-API-Key": token or self.settings.mcp_api_key,
            "Accept": "application/json, text/event-stream",
            "X-Forwarded-Host": "untrusted.example.com",
        }, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        response.raise_for_status()
        self.assertEqual(response.headers["cache-control"], "no-store")
        result = response.json()["result"]
        self.assertFalse(result["isError"], result["content"][0])
        self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        return result["structuredContent"]

    def test_public_origin_persistence_and_soft_delete(self):
        with self.start(REMOTE) as client:
            self.seed(client)
            row = self.call(client)["items"][0]
            item_id = row["item_id"]
            detail = self.call(client, item_id=item_id)
            for entry in (row, detail):
                url = entry["image_url"]
                self.assertTrue(url.startswith(f"{REMOTE}/mcp/images/{item_id}?type=caption_items&"))
                self.assertNotIn(self.settings.mcp_api_key, url)
                self.assertNotIn("private", url)
                self.assertTrue(entry["image_expires_at"])
                self.assertEqual(client.get(url).content, self.files[0][1].read_bytes())
            self.assertEqual(client.get(f"/api/images/{item_id}?type=caption").status_code, 401)
            self.assertEqual(client.get(f"/mcp/images/{item_id}?type=caption_items").status_code, 404)
        key_file, = self.root.glob("*.mcp-images.key")
        self.assertEqual(key_file.stat().st_size, 32)
        if os.name != "nt":
            self.assertEqual(key_file.stat().st_mode & 0o077, 0)
        with self.start(REMOTE) as client:
            self.assertEqual(client.get(url).content, self.files[0][1].read_bytes())
            client.app.state.tasks.soft_delete_caption_item(self.task, item_id)
            self.assertEqual(client.get(url).status_code, 404)

    def test_tampering_rejected_before_database_and_image_lookup(self):
        with self.start() as client:
            self.seed(client)
            first, second, *_ = self.call(client)["items"]
            url = first["image_url"]
            self.assertTrue(url.startswith(LOCAL + "/mcp/images/"))
            parts = urlsplit(url)
            params = dict(parse_qsl(parts.query))
            invalid = [
                parts._replace(query="").geturl(), url + "&type=caption_items", url + "&foo=extra",
                url + "&sig=wrong", parts._replace(path=urlsplit(second["image_url"]).path).geturl(),
            ]
            for key, value in (
                ("type", "lora_eval_samples"), ("type", "other"), ("k", "2"), ("g", "x"),
                ("exp", str(int(params["exp"]) - 10)), ("exp", "bad"), ("sig", "无效"),
                ("sig", "x" + params["sig"]),
            ):
                invalid.append(parts._replace(query=urlencode({**params, key: value})).geturl())
            state = client.app.state
            with (
                patch.object(state.mcp_image_links, "_connect", side_effect=AssertionError("unexpected SQL")),
                patch.object(state.images, "get", side_effect=AssertionError("unexpected image access")),
            ):
                for link in invalid:
                    with self.subTest(link=link.split("?")[0]):
                        res = client.get(link)
                        self.assertEqual(res.status_code, 404)
                        self.assertIn("no-store", res.headers["cache-control"])
                        self.assertFalse(res.content)
            self.assertEqual(client.post(url).status_code, 405)
            self.assertEqual(client.get(url).content, self.files[0][1].read_bytes())
            self.files[0][1].write_bytes(self.files[1][1].read_bytes())
            self.assertEqual(client.get(url).status_code, 404)

    def test_concurrent_keys_are_isolated_and_revocable(self):
        with self.start() as client:
            self.seed(client)
            keys = client.app.state.mcp_keys
            managed = keys.create("another client")
            with ThreadPoolExecutor(max_workers=2) as pool:
                env, other = pool.map(lambda key: self.call(client, key)["items"][0]["image_url"],
                                      [self.settings.mcp_api_key, managed["token"]])
            self.assertNotEqual(env, other)
            self.assertEqual(client.get(other).status_code, 200)
            keys.set_enabled(managed["id"], False)
            self.assertEqual(client.get(other).status_code, 404)
            self.assertEqual(client.get(env).status_code, 200)
            keys.set_enabled(managed["id"], True)
            self.assertEqual(client.get(other).status_code, 200)
            keys.delete(managed["id"])
            self.assertEqual(client.get(other).status_code, 404)
            self.assertEqual(client.get(env).status_code, 200)
        with self.start() as client:
            self.assertEqual(client.get(env).status_code, 200)
        key_file, = self.root.glob("*.mcp-images.key")
        key_file.unlink()
        with self.start() as client:
            self.assertEqual(client.get(env).status_code, 404)
            self.assertEqual(client.get(self.call(client)["items"][0]["image_url"]).status_code, 200)

    def test_access_log_excludes_signature(self):
        logger = logging.getLogger("uvicorn.access")
        with self.assertLogs(logger, level="INFO") as captured:
            for path in ("/mcp/images/42?type=caption_items&sig=temporary", "/api/health?test=1"):
                logger.info('%s - "%s %s HTTP/%s" %d', "client", "GET", path, "1.1", 200)
        self.assertIn("/mcp/images/42", captured.output[0])
        self.assertNotIn("temporary", captured.output[0])
        self.assertIn("/api/health?test=1", captured.output[1])
