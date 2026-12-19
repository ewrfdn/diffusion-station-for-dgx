import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from server.app.main import create_app


class FrontendFilesTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dist = root / "webui" / "dist"
        (self.dist / "assets").mkdir(parents=True)
        self.index = self.dist / "index.html"
        self.write_index("old")
        with patch("server.app.main.PROJECT_ROOT", root):
            self.client = TestClient(create_app())
        self.addCleanup(self.client.close)

    def write_index(self, version):
        self.index.write_bytes(f'<script src="/assets/index-{version}.js"></script>'.encode())
        os.utime(self.index, (0, 0))

    def test_same_size_release_does_not_reuse_stale_entry_page(self):
        # Simulate an existing browser cache populated by the previous static server.
        legacy = TestClient(StaticFiles(directory=self.dist, html=True))
        self.addCleanup(legacy.close)
        cached = legacy.get("/")
        self.write_index("new")
        self.assertEqual(len(cached.content), self.index.stat().st_size)
        etag = {"If-None-Match": "W/" + cached.headers["etag"]}
        date = {"If-Modified-Since": cached.headers["last-modified"]}
        for path in ("/", "/index.html"):
            for headers in (etag, date, etag | date):
                with self.subTest(path=path, headers=headers):
                    response = self.client.get(path, headers=headers)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.content, self.index.read_bytes())
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    self.assertNotIn("etag", response.headers)
                    self.assertNotIn("last-modified", response.headers)
            head = self.client.head(path, headers=etag)
            self.assertEqual(head.status_code, 200)
            self.assertEqual(head.headers["cache-control"], "no-store")
            self.assertEqual(head.content, b"")

    def test_hashed_assets_keep_conditional_requests_and_missing_assets_return_404(self):
        path = "/assets/index-new.js"
        (self.dist / "assets" / "index-new.js").write_bytes(b"export default 1")
        asset = self.client.get(path)
        self.assertEqual(asset.status_code, 200)
        self.assertEqual(self.client.get(path, headers={"If-None-Match": asset.headers["etag"]}).status_code, 304)
        self.assertEqual(self.client.get("/assets/index-missing.js").status_code, 404)
        self.assertEqual(self.client.get("/api/missing").status_code, 404)
