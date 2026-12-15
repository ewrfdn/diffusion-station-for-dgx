import asyncio
import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.models.caption_schema import file_hash
from server.app.models.captions import ThumbnailSource, ThumbnailSources
from server.app.services import thumbnails
from server.app.services.directories import is_staging_directory
from server.tests.test_caption_soft_delete import _make_settings, _seed_caption_task


class TestThumbnailSources(unittest.TestCase):
    def test_capacity_200_evicts_least_recently_used(self):
        sources = ThumbnailSources()
        for i in range(200):
            sources.remember(str(i), ThumbnailSource(Path(str(i))))
        self.assertEqual(sources.get("0").path, Path("0"))
        sources.remember("200", ThumbnailSource(Path("200")))
        self.assertIsNone(sources.get("1"))
        self.assertIsNotNone(sources.get("0"))
        self.assertIsNotNone(sources.get("200"))


class TestThumbnails(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        settings = _make_settings(root)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"Authorization": f"Bearer {settings.token}"})
        self.tasks = app.state.tasks.repository
        self.repo = app.state.captions
        self.service = app.state.thumbnails
        self.folder = root / "input"
        self.folder.mkdir()
        self.image = self.folder / "sample.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (1024, 512), "navy").save(self.image, exif=exif)
        self.digest = file_hash(self.image)
        self.url = f"/api/thumbnails/{self.digest}.webp"
        self.target = self.service.root / self.digest[:2] / f"{self.digest}.webp"
        self.cid = self.repo.save_collection(name="test")["id"]
        self.tid = self.seed(self.image, self.cid)
        self.page = f"/api/caption-collections/{self.cid}/caption-items"

    def seed(self, image, cid):
        files = [(image.name, image, image.with_suffix(".json"), "test")]
        return _seed_caption_task(self.tasks, self.repo, image.parent, files, collection_id=cid)

    def test_list_warms_cache_without_generating_or_changing_original_api(self):
        item = self.client.get(self.page).json()["items"][0]
        self.assertEqual(item["file_sha256"], self.digest)
        self.assertFalse(self.service.root.exists())
        self.assertTrue(is_staging_directory(self.service.root.parent.name))
        with patch.object(self.repo, "_connect", side_effect=AssertionError("unexpected SQL")):
            response = self.client.get(self.url)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/webp")
            self.assertEqual(response.headers["cache-control"], "private, no-cache")
            self.assertEqual(response.content, self.target.read_bytes())
            with Image.open(BytesIO(response.content)) as thumb:
                self.assertEqual((thumb.format, thumb.size), ("WEBP", (256, 512)))
        self.assertEqual(self.client.get(item["image_url"]).content, self.image.read_bytes())

        self.client.get(f"/api/tasks/{self.tid}/caption-items").raise_for_status()
        with (
            patch.object(self.repo, "_connect", side_effect=AssertionError("unexpected SQL")),
            patch.object(thumbnails, "_encode", side_effect=AssertionError("unexpected encode")),
            patch("hashlib.file_digest", side_effect=AssertionError("unexpected rehash")),
        ):
            self.assertEqual(self.client.get(self.url).content, response.content)
            headers = {"If-None-Match": f'"other", W/{response.headers["etag"]}'}
            unchanged = self.client.get(self.url, headers=headers)
            self.assertEqual((unchanged.status_code, unchanged.content), (304, b""))
            self.assertEqual(unchanged.headers["etag"], response.headers["etag"])

    def test_cold_lookup_then_reuse_and_repair_disk_file(self):
        with patch.object(self.repo, "thumbnail_paths", wraps=self.repo.thumbnail_paths) as lookup:
            first = self.client.get(self.url)
            first.raise_for_status()
            self.target.write_bytes(b"truncated")
            self.assertEqual(self.client.get(self.url).content, first.content)
            self.assertEqual(self.target.read_bytes(), first.content)
            lookup.assert_called_once_with(self.digest)
        self.repo.thumbnail_sources = ThumbnailSources()
        with patch.object(thumbnails, "_encode", side_effect=AssertionError("unexpected encode")):
            self.assertEqual(self.client.get(self.url).content, first.content)

    def test_auth_unknown_digest_and_unlisted_disk_file(self):
        self.assertEqual(
            self.client.get(self.url, headers={"Authorization": "Bearer invalid"}).status_code, 401
        )
        with patch.object(self.repo, "_connect", side_effect=AssertionError("unexpected SQL")):
            for digest in ("short", "0" * 63, "0" * 65, "g" * 64):
                self.assertEqual(self.client.get(f"/api/thumbnails/{digest}.webp").status_code, 404)
        fake = "0" * 64
        target = self.service.root / "00" / f"{fake}.webp"
        target.parent.mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(target)
        miss = self.client.get(f"/api/thumbnails/{fake}.webp", headers={"If-None-Match": "*"})
        self.assertEqual(miss.status_code, 404)
        self.assertEqual(miss.headers["cache-control"], "no-store")

    def test_source_replaced_or_missing_does_not_serve_a_stale_thumbnail(self):
        first = self.client.get(self.url)
        first.raise_for_status()
        headers = {"If-None-Match": first.headers["etag"]}
        self.image.write_bytes(b"replaced")
        self.assertEqual(self.client.get(self.url, headers=headers).status_code, 404)
        self.image.unlink()
        self.assertEqual(self.client.get(self.url).status_code, 404)

    def test_recycle_hides_collection_but_not_individual_trash_previews(self):
        item = self.client.get(self.page).json()["items"][0]
        self.client.delete(f"{self.page}/{item['id']}").raise_for_status()
        self.client.get(self.url).raise_for_status()
        self.repo.save_collection(self.cid, status="deleted")
        self.assertEqual(self.client.get(self.url, headers={"If-None-Match": "*"}).status_code, 404)
        self.repo.save_collection(self.cid, status="active")
        self.client.get(self.url).raise_for_status()

    def test_identical_copy_survives_missing_first_source_and_shares_disk_file(self):
        duplicate = self.folder / "other.jpg"
        duplicate.write_bytes(self.image.read_bytes())
        other = self.repo.save_collection(name="other")["id"]
        self.seed(duplicate, other)
        self.client.get(self.page).raise_for_status()
        first = self.client.get(self.url)
        first.raise_for_status()
        self.image.unlink()
        self.assertEqual(self.client.get(self.url).content, first.content)
        self.assertEqual(list(self.service.root.rglob("*.webp")), [self.target])
        self.repo.save_collection(other, status="deleted")
        self.assertEqual(self.client.get(self.url).status_code, 404)

    def test_same_digest_concurrent_requests_share_one_job(self):
        service = thumbnails.ThumbnailService(self.repo)

        async def request_batch():
            return await asyncio.gather(*(service.get(self.digest) for _ in range(36)))

        with patch.object(service, "_resolve", wraps=service._resolve) as resolve:
            results = asyncio.run(request_batch())
            resolve.assert_called_once_with(self.digest)
        self.assertEqual(set(results), {self.target.read_bytes()})
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_collection_recycled_during_encoding_cannot_serve_the_result(self):
        self.client.get(self.page).raise_for_status()
        encode = thumbnails._encode

        def recycle(stream):
            self.repo.save_collection(self.cid, status="deleted")
            return encode(stream)

        with patch.object(thumbnails, "_encode", side_effect=recycle):
            self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get(self.url).status_code, 404)

    def test_same_prefix_different_images_have_separate_files(self):
        # Among 257 distinct inputs at least two must have the same first byte.
        seen = {}
        for index in range(257):
            out = BytesIO()
            Image.new("RGB", (16, 16), (index % 256, index // 256, 0)).save(out, "PNG")
            data = out.getvalue()
            prefix = hashlib.sha256(data).digest()[0]
            if prefix in seen:
                break
            seen[prefix] = data
        targets = []
        for name, payload in (("a.png", seen[prefix]), ("b.png", data)):
            source = self.folder / name
            source.write_bytes(payload)
            self.seed(source, self.cid)
            digest = file_hash(source)
            self.client.get(f"/api/thumbnails/{digest}.webp").raise_for_status()
            targets.append(self.service.root / f"{prefix:02x}" / f"{digest}.webp")
        self.assertNotEqual(*targets)
        self.assertEqual(set(targets), set(targets[0].parent.glob("*.webp")))

    def test_small_transparent_webp_is_not_enlarged(self):
        source = self.folder / "small.webp"
        Image.new("RGBA", (32, 48), (10, 20, 30, 120)).save(source)
        self.seed(source, self.cid)
        response = self.client.get(f"/api/thumbnails/{file_hash(source)}.webp")
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as thumb:
            self.assertEqual(thumb.size, (32, 48))
            self.assertEqual(thumb.getpixel((0, 0))[3], 120)
