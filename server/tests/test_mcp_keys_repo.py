import os
import secrets
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from server.app.models.mcp_keys import McpKeyRepository
from server.app.services.errors import ServiceError


class McpKeyRepositoryTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tasks.sqlite3"
        self.repo = self.restart()

    def restart(self, env_key=""):
        repo = McpKeyRepository(self.path, env_key)
        repo.initialize()
        return repo

    def test_managed_key_lifecycle(self):
        self.assertEqual(self.repo.authenticate(""), 0)
        self.assertFalse(self.repo.key_path.exists())
        item = self.repo.create("  Workstation  ")
        token = item.pop("token")
        self.assertRegex(token, r"^mcp_[A-Za-z0-9_-]{43,}$")
        self.assertNotIn(token.encode(), self.path.read_bytes())
        self.assertNotIn(token, str(item))
        self.assertNotIn(self.repo.key_path.read_bytes(), self.path.read_bytes())
        if os.name != "nt":
            self.assertEqual(self.repo.key_path.stat().st_mode & 0o077, 0)
        self.assertEqual(item["name"], "Workstation")
        self.assertEqual(item["source"], "managed")
        self.assertIs(item["enabled"], True)
        self.assertIsNone(item["last_used_at"])
        self.assertEqual(set(item), {"id", "name", "masked_key", "source", "enabled", "created_at", "last_used_at"})
        key_id = item["id"]
        repo = self.restart()
        self.assertEqual(repo.list(), [item])
        self.assertEqual(repo.reveal(key_id), token)
        self.assertEqual(repo.reveal(key_id), token)
        self.assertEqual(repo.authenticate(token), key_id)
        for bad in ("", token + " ", item["masked_key"], token.swapcase()):
            self.assertIsNone(repo.authenticate(bad))
        self.assertIsNone(repo.list()[0]["last_used_at"])
        repo.mark_used(key_id)
        timestamp = repo.list()[0]["last_used_at"]
        self.assertTrue(timestamp)
        with patch("server.app.models.mcp_keys._now", return_value="2000-01-01T00:00:00.000000+00:00"):
            repo.mark_used(key_id)
        self.assertEqual(repo.list()[0]["last_used_at"], timestamp)
        self.assertIs(repo.set_enabled(key_id, False)["enabled"], False)
        self.assertEqual(repo.authenticate(token), 0)
        self.assertIs(repo.set_enabled(key_id, True)["enabled"], True)
        self.assertEqual(repo.authenticate(token), key_id)
        repo.delete(key_id)
        self.assertEqual(repo.list(), [])
        self.assertEqual(self.restart(token).authenticate(token), 0)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(ciphertext) FROM mcp_keys").fetchone()[0], 0)
        for method, args in ((repo.reveal, (key_id,)), (repo.delete, (key_id,)), (repo.set_enabled, (key_id, True))):
            with self.assertRaises(ServiceError) as error:
                method(*args)
            self.assertEqual(error.exception.status_code, 404)
        replacement = repo.create(item["name"])
        self.assertGreater(replacement["id"], key_id)
        repo.mark_used(key_id)
        self.assertIsNone(repo.list()[0]["last_used_at"])
        self.assertIsNone(repo.authenticate(token))

    def test_names_and_concurrent_first_creation(self):
        for name in (" \t ", "a" * 81):
            with self.assertRaises(ServiceError) as error:
                self.repo.create(name)
            self.assertEqual(error.exception.status_code, 422)
        with ThreadPoolExecutor(max_workers=4) as pool:
            created = list(pool.map(self.repo.create, ["Desktop", "Server", "Laptop", "a" * 80]))
        self.assertEqual(len({key["token"] for key in created}), len(created))
        for key in created:
            self.assertEqual(self.repo.reveal(key["id"]), key["token"])
        with self.assertRaises(ServiceError) as error:
            self.repo.create(" DESKTOP ")
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(len(self.repo.list()), len(created))

    def test_environment_rotation_disable_delete_and_restart(self):
        old, new = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        repo = self.restart(old)
        item, = repo.list()
        key_id = item["id"]
        self.assertEqual(item["source"], "env")
        self.assertEqual(repo.reveal(key_id), old)
        self.assertEqual(repo.authenticate(old), key_id)
        self.assertFalse(repo.key_path.exists())
        self.assertNotIn(old.encode(), self.path.read_bytes())
        repo.set_enabled(key_id, False)
        self.assertEqual(self.restart(old).authenticate(old), 0)
        self.assertEqual(self.restart().list(), [])
        repo = self.restart(new)
        self.assertIsNone(repo.authenticate(old))
        self.assertGreater(repo.authenticate(new), key_id)
        with self.assertRaises(ServiceError):
            repo.reveal(key_id)
        repo = self.restart(old)
        self.assertIs(repo.list()[0]["enabled"], False)
        repo.set_enabled(key_id, True)
        managed = repo.create("客户端")
        repo.delete(key_id)
        for env_key in (old, "", old):
            repo = self.restart(env_key)
            self.assertIsNone(repo.authenticate(old))
            self.assertEqual(repo.authenticate(managed["token"]), managed["id"])
            self.assertEqual(len(repo.list()), 1)
        self.assertIsNotNone(self.restart(new).authenticate(new))
        self.assertIsNone(self.restart().authenticate(new))

    def test_short_environment_key_and_name_collision(self):
        self.repo.create("MCP_API_KEY")
        repo = self.restart("tiny")
        env, managed = repo.list()
        self.assertNotEqual(env["name"], managed["name"])
        self.assertEqual(env["masked_key"], "••••••••")
        with self.assertRaises(ServiceError):
            repo.create(env["name"])

    def test_lost_or_wrong_file_does_not_rotate_secrets(self):
        item = self.repo.create("原密钥")
        key_path = self.repo.key_path
        original = key_path.read_bytes()
        key_path.unlink()
        for data in (None, b"invalid", Fernet.generate_key()):
            if data is not None:
                key_path.write_bytes(data)
            repo = self.restart()
            for method, arg in ((repo.reveal, item["id"]), (repo.create, "新密钥")):
                with self.assertRaisesRegex(ServiceError, "mcp-key") as error:
                    method(arg)
                self.assertEqual(error.exception.status_code, 503)
            self.assertEqual(key_path.read_bytes() if key_path.exists() else None, data)
            self.assertEqual(repo.authenticate(item["token"]), item["id"])
        key_path.write_bytes(original)
        self.assertEqual(self.repo.reveal(item["id"]), item["token"])
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE mcp_keys SET ciphertext = ?", (b"broken",))
        with self.assertRaisesRegex(ServiceError, "解密"):
            self.repo.reveal(item["id"])
