import asyncio
import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.config import ImageCacheConfig, read_toml_config
from server.app.main import create_app
from server.app.schemas.image_cache import ImageSource
from server.app.schemas.tasks import ExtractionParams
from server.app.services import image_cache, thumbnails
from server.app.services.directories import is_staging_directory
from server.app.utils.hashing import file_hash
from server.app.services.media import collect_published_images
from server.app.services.image_lru import ImageLRU
from server.app.services.result_files import FRAME_PATTERN, GALLERY_FILENAME
from server.tests.test_caption_soft_delete import _make_settings, _seed_caption_task


class TestImageLRU(unittest.TestCase):
    def test_independent_sizes_and_invalidation_fence(self):
        config = Path(self.enterContext(tempfile.TemporaryDirectory())) / "config.toml"
        config.write_text("[image_cache]\nframe=1\ncaption=2\ntrain_sample=3\n")
        sizes = read_toml_config(str(config)).image_cache
        self.assertEqual(sizes, ImageCacheConfig(1, 2, 3, 200))
        for bad in ("0", "-1", "true", "2.1"):
            config.write_text(f"[image_cache]\nframe={bad}")
            with self.assertRaisesRegex(ValueError, "image_cache.frame"):
                read_toml_config(str(config))
        frames = ImageLRU(sizes.frame)
        captions = ImageLRU(sizes.caption)
        generation = frames.generation
        for key in (1, 2):
            src = ImageSource(Path(str(key)), None, "task")
            frames.remember(key, src, generation)
            captions.remember(key, src, captions.generation)
        self.assertIsNone(frames.get(1))
        self.assertIsNotNone(captions.get(1))
        frames.forget_owner("task")
        self.assertIsNone(frames.remember(2, src, generation))
        self.assertIsNone(frames.get(2))
        self.assertIsNotNone(captions.get(2))

    def test_capacity_200_evicts_least_recently_used(self):
        sources = ImageLRU()
        for i in range(200):
            sources.remember(str(i), ImageSource(Path(str(i)), None, "owner"), sources.generation)
        self.assertEqual(sources.get("0").path, Path("0"))
        sources.remember("200", ImageSource(Path("200"), None, "owner"), sources.generation)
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
        self.tasks = app.state.tasks.data
        self.repo = app.state.captions
        self.service = app.state.images
        self.folder = root / "input"
        self.folder.mkdir()
        self.image = self.folder / "sample.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (1024, 512), "navy").save(self.image, exif=exif)
        self.digest = file_hash(self.image)
        self.target = self.service.root / self.digest[:2] / f"{self.digest}.webp"
        self.cid = self.repo.save_collection(name="test")["id"]
        self.tid = self.seed(self.image, self.cid)
        self.url = self.url_for(self.image)
        self.page = f"/api/caption-collections/{self.cid}/caption-items"

    def url_for(self, path, kind="caption"):
        with self.repo._connect() as db:
            query = "SELECT id FROM extracted_images WHERE path=?" if kind == "frame" else (
                "SELECT id FROM caption_items WHERE path=?"
            )
            item_id = db.execute(query, (str(path),)).fetchone()[0]
        return f"/api/images/{item_id}?type={kind}&variant=thumbnail"

    def seed(self, image, cid):
        files = [(image.name, image, image.with_suffix(".json"), "test")]
        return _seed_caption_task(self.tasks, self.repo, image.parent, files, collection_id=cid)

    def make_gallery(self, *, output=None):
        output = output or self.folder.parent / "output"
        task = self.tasks.create(self.folder, output, ExtractionParams(frame_interval=30))
        self.tasks.claim()
        root = output / task.id
        video = root / "0001-clip"
        video.mkdir(parents=True)
        index = {"videos": [{"directory": video.name, "video": "clip.mp4", "frames": 2}]}
        (root / GALLERY_FILENAME).write_text(json.dumps(index), encoding="utf-8")
        frames = [video / (FRAME_PATTERN % i) for i in range(2)]
        for frame, color in zip(frames, ("green", "red")):
            Image.new("RGB", (1024, 576), color).save(frame)
        self.tasks.finish(task.id, {"images_total": 2}, root, images=collect_published_images(root))
        return f"/api/tasks/{task.id}", frames

    def test_gallery_and_duplicate_cards_warm_unlabelled_frames_without_per_image_sql(self):
        task, frames = self.make_gallery()
        items = self.client.get(task + "/images").json()["items"]
        self.assertFalse(self.service.root.exists())
        urls = [f"/api/images/{item['id']}?type=frame&variant=thumbnail" for item in items]
        self.assertEqual(len(set(urls)), 2)
        with patch("sqlite3.connect", side_effect=AssertionError("unexpected SQL")):
            for url in urls:
                response = self.client.get(url)
                response.raise_for_status()
                with Image.open(BytesIO(response.content)) as thumbnail:
                    self.assertEqual((thumbnail.format, thumbnail.size), ("WEBP", (512, 288)))
        self.assertEqual(self.client.get(items[0]["url"]).content, frames[0].read_bytes())
        self.assertEqual(items[0]["url"], f"/api/images/{items[0]['id']}?type=frame&variant=original")
        legacy = task + "/images/" + items[0]["path"]
        self.assertEqual(self.client.get(legacy, headers={"If-None-Match": "*"}).status_code, 304)
        self.repo.frame_sources.clear()
        report = self.client.post(task + "/duplicates", json={"threshold": 64}).json()
        self.assertEqual(report["duplicate_count"], 1)
        with patch("sqlite3.connect", side_effect=AssertionError("unexpected SQL")):
            for url in urls:
                self.client.get(url).raise_for_status()

    def test_same_frame_across_gallery_and_caption_reuses_verified_webp_and_etag(self):
        task, frames = self.make_gallery()
        tid = self.seed(frames[0], self.cid)
        item = self.client.get(task + "/images?limit=1").json()["items"][0]
        url = self.url_for(frames[0], "frame")
        first = self.client.get(url)
        first.raise_for_status()
        caption = self.client.get(f"/api/tasks/{tid}/caption-items").json()["items"][0]
        self.assertEqual(caption["file_sha256"], item["file_sha256"])
        caption_url = self.url_for(frames[0])
        self.assertNotEqual(caption_url, url)
        with (
            patch("sqlite3.connect", side_effect=AssertionError("unexpected SQL")),
            patch.object(thumbnails, "_encode", side_effect=AssertionError("unexpected encode")),
        ):
            # The second type verifies its own source, then shares the on-disk derivative.
            self.assertEqual(self.client.get(caption_url).content, first.content)
            response = self.client.get(caption_url, headers={"If-None-Match": first.headers["etag"]})
            self.assertEqual((response.status_code, response.content), (304, b""))
        self.repo.save_collection(self.cid, status="deleted")
        self.assertEqual(self.client.get(caption_url, headers={"If-None-Match": "*"}).status_code, 404)
        self.assertEqual(self.client.get(url).content, first.content)
        self.assertEqual(len(list(self.service.root.rglob("*.webp"))), 1)

    def test_cold_frame_lookup_rechecks_gallery_membership_even_on_disk_and_lru_hits(self):
        _, frames = self.make_gallery()
        url = self.url_for(frames[0], "frame")
        self.client.get(url).raise_for_status()
        index = frames[0].parents[1] / GALLERY_FILENAME
        index.write_text('{"videos":[]}', encoding="utf-8")
        self.assertEqual(self.client.get(url, headers={"If-None-Match": "*"}).status_code, 404)
        self.repo.frame_sources.clear()
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_frame_outside_configured_output_is_not_eligible_by_id(self):
        task, frames = self.make_gallery(output=self.folder.parent / "outside")
        self.assertEqual(self.client.get(task + "/images").status_code, 403)
        url = self.url_for(frames[0], "frame")
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_transient_frame_read_failure_rechecks_the_source_before_reuse(self):
        task, frames = self.make_gallery()
        url = self.url_for(frames[0], "frame")
        self.client.get(task + "/images").raise_for_status()
        first = self.client.get(url)
        first.raise_for_status()
        with (
            patch.object(image_cache, "resolve_image", side_effect=[FileNotFoundError(), frames[0]]) as resolve,
            patch("hashlib.file_digest", wraps=hashlib.file_digest) as verify,
        ):
            self.assertEqual(self.client.get(url).content, first.content)
            self.assertEqual(resolve.call_count, 2)
            verify.assert_called_once()
        frames[0].unlink()
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_pending_task_deletion_revokes_cached_frames_even_if_cleanup_fails(self):
        task, frames = self.make_gallery()
        url = self.url_for(frames[0], "frame")
        self.client.get(task + "/images").raise_for_status()
        self.client.get(url).raise_for_status()
        with patch("server.app.services.task_workflow.shutil.rmtree", side_effect=PermissionError):
            self.assertEqual(self.client.delete(task).status_code, 409)
        self.assertTrue(frames[0].exists())
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_deleting_a_frame_forgets_its_source_but_not_an_identical_copy(self):
        task, frames = self.make_gallery()
        url = self.url_for(frames[0], "frame")
        copy = self.folder / "copy.jpg"
        copy.write_bytes(frames[0].read_bytes())
        self.seed(copy, self.cid)
        page = self.client.get(task + "/images").json()
        original = self.client.get(url)
        original.raise_for_status()
        payload = {"paths": [page["items"][0]["path"]]}
        preview = self.client.post(task + "/images/delete-preview", json=payload).json()
        first, second = [row["id"] for row in page["items"]]
        self.assertEqual(self.repo.frame_sources.get(first).path, frames[0])
        payload["token"] = preview["token"]
        self.client.post(task + "/images/batch-delete", json=payload).raise_for_status()
        self.assertIsNone(self.repo.frame_sources.get(first))
        self.assertIsNotNone(self.repo.frame_sources.get(second))
        self.assertEqual(self.client.get(url, headers={"If-None-Match": "*"}).status_code, 404)
        self.assertEqual(self.client.get(self.url_for(copy)).content, original.content)
        self.repo.save_collection(self.cid, status="deleted")
        self.assertEqual(self.client.get(self.url_for(copy)).status_code, 404)

    def test_list_warms_cache_for_thumbnails_and_originals(self):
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
        original = self.client.get(item["image_url"])
        self.assertEqual(original.headers["etag"], f'"{self.digest}"')
        old_url = self.page + f"/{item['id']}/image"
        self.assertEqual(
            self.client.get(old_url, headers={"If-None-Match": original.headers["etag"]}).status_code, 304
        )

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
        with patch.object(self.repo, "caption_source", wraps=self.repo.caption_source) as lookup:
            first = self.client.get(self.url)
            first.raise_for_status()
            self.target.write_bytes(b"truncated")
            self.assertEqual(self.client.get(self.url).content, first.content)
            self.assertEqual(self.target.read_bytes(), first.content)
            lookup.assert_called_once_with(1)
        self.repo.caption_sources.clear()
        with patch.object(thumbnails, "_encode", side_effect=AssertionError("unexpected encode")):
            self.assertEqual(self.client.get(self.url).content, first.content)

    def test_auth_unknown_source_and_retired_hash_url(self):
        first = self.client.get(self.url)
        first.raise_for_status()
        denied = self.client.get(
            self.url, headers={"Authorization": "Bearer invalid", "If-None-Match": first.headers["etag"]}
        )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(self.client.get(f"/api/thumbnails/{self.digest}.webp").status_code, 404)
        self.assertEqual(self.client.get("/api/images/1?type=other").status_code, 422)
        self.assertEqual(self.client.get("/api/images/1?type=frame&variant=unknown").status_code, 422)
        with patch.object(self.repo, "_connect", side_effect=AssertionError("unexpected SQL")):
            for key in ("0", "-1", "01", "x", str(2**63)):
                self.assertEqual(self.client.get(f"/api/images/{key}?type=caption").status_code, 404)
        miss = self.client.get("/api/images/999?type=caption&variant=thumbnail", headers={"If-None-Match": "*"})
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
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get(self.url_for(duplicate)).content, first.content)
        self.assertEqual(list(self.service.root.rglob("*.webp")), [self.target])
        self.repo.save_collection(other, status="deleted")
        self.assertEqual(self.client.get(self.url_for(duplicate)).status_code, 404)

    def test_same_digest_concurrent_requests_share_one_job(self):
        service = self.service

        async def request_batch():
            return await asyncio.gather(*[service.get("caption", "1", "thumbnail") for _ in range(36)])

        with patch.object(service, "_resolve", wraps=service._resolve) as resolve:
            results = asyncio.run(request_batch())
            resolve.assert_called_once_with("caption", "1", "thumbnail")
        self.assertEqual({r.thumbnail for r in results}, {self.target.read_bytes()})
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
            self.client.get(self.url_for(source)).raise_for_status()
            targets.append(self.service.root / f"{prefix:02x}" / f"{digest}.webp")
        self.assertNotEqual(*targets)
        self.assertEqual(set(targets), set(targets[0].parent.glob("*.webp")))

    def test_small_transparent_webp_is_not_enlarged(self):
        source = self.folder / "small.webp"
        Image.new("RGBA", (32, 48), (10, 20, 30, 120)).save(source)
        self.seed(source, self.cid)
        response = self.client.get(self.url_for(source))
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as thumb:
            self.assertEqual(thumb.size, (32, 48))
            self.assertEqual(thumb.getpixel((0, 0))[3], 120)
