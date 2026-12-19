"""Provider request mode survives API edits, restarts and SQLite upgrades."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.app.migrations import run_migrations
from server.app.schemas.llm import ProviderInput
from server.app.services.llm_providers import LlmProviderService
from server.tests.test_caption_soft_delete import _make_settings

API = "/api/llm/providers"
PROVIDER = {
    "name": "test",
    "protocol": "gemini",
    "base_url": "https://example.invalid/v1beta",
    "endpoint": "/models/{model}:generateContent",
    "api_key": "test-only",
    "models": [{"name": "test", "model_key": "demo", "status": "default"}],
}


class ProviderStreamTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_stream_setting_round_trip_and_legacy_edits(self):
        settings = _make_settings(self.root)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        client = self.enterContext(TestClient(create_app(settings)))
        client.headers.update({"Authorization": f"Bearer {settings.token}"})
        for invalid in (None, "false", 1):
            response = client.post(API, json={**PROVIDER, "stream": invalid})
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(PROVIDER["api_key"], response.text)
        created = client.post(API, json={**PROVIDER, "stream": True})
        self.assertEqual(created.status_code, 201)
        self.assertIs(created.json()["stream"], True)
        url = f"{API}/{created.json()['id']}"
        update = {**PROVIDER, "models": created.json()["models"]}
        del update["api_key"]
        for change, expected in (({}, True), ({"stream": False}, False), ({"stream": True}, True)):
            response = client.put(url, json={**update, **change})
            self.assertEqual(response.status_code, 200)
            self.assertIs(response.json()["stream"], expected)
            self.assertIs(client.get(url).json()["stream"], expected)
            self.assertIs(client.get(API).json()[0]["stream"], expected)
            model = client.app.state.llm.resolve(update["models"][0]["id"])
            self.assertIs(model.stream, expected)
            self.assertEqual(model.api_key, PROVIDER["api_key"])

    def test_stream_defaults_and_legacy_migration_preserve_models_and_credentials(self):
        for mode in ("new", "numbered", "direct"):
            path = self.root / f"{mode}.sqlite3"
            run_migrations(path)
            service = LlmProviderService(path)
            service.initialize()
            provider = service.save(ProviderInput.model_validate(PROVIDER))
            self.assertIs(provider.stream, False)
            with self.subTest(mode=mode), closing(sqlite3.connect(path)) as db:
                if mode != "new":
                    db.executescript("""
                        ALTER TABLE llm_providers DROP COLUMN stream;
                        DELETE FROM schema_migration WHERE name='0007_llm_provider_stream';
                    """)
                    if mode == "numbered":
                        run_migrations(path)
                    else:
                        service.initialize()
                self.assertEqual(service.get(provider.id), provider)
                self.assertIs(service.resolve().stream, False)
                with self.assertRaises(sqlite3.IntegrityError), db:
                    db.execute("UPDATE llm_providers SET stream=2")
                with db:
                    db.execute("UPDATE llm_providers SET stream=1")
                run_migrations(path)
                service.initialize()
                model = service.resolve()
                self.assertIs(model.stream, True)
                self.assertEqual(model.id, provider.models[0].id)
                self.assertEqual(model.api_key, PROVIDER["api_key"])
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
