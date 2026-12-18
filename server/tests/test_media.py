import hashlib
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from PIL import Image

from server.app.config import read_toml_config
from server.app.services import hashing, media
from server.app.utils.errors import MediaExtractionError


class TestFfmpegConfig(unittest.TestCase):
    def test_parallel_limit_is_independent_of_task_count(self) -> None:
        config = Path(self.enterContext(tempfile.TemporaryDirectory())) / "config.toml"
        workers = "[workers]\nvideo_extract_max_running = 3\n"
        config.write_text(workers, encoding="utf-8")
        self.assertEqual(read_toml_config(str(config)).ffmpeg_max_parallel, 1)

        config.write_text(workers + "ffmpeg_max_parallel = 2\n", encoding="utf-8")
        settings = read_toml_config(str(config))
        self.assertEqual((settings.video_extract_max_running, settings.ffmpeg_max_parallel), (3, 2))
        for invalid in ("0", "9", "true"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "ffmpeg_max_parallel"):
                config.write_text(workers + f"ffmpeg_max_parallel = {invalid}\n", encoding="utf-8")
                read_toml_config(str(config))


def _write_frame(output: Path) -> int:
    output.mkdir()
    Image.new("RGB", (32, 32), "blue").save(output / (media.FRAME_PATTERN % 0))
    return 1


class TestVideoExtraction(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "input"
        self.staging = root / "staging"
        self.staging.mkdir()
        for folder in ("b", "a"):
            directory = self.source / folder
            directory.mkdir(parents=True)
            (directory / "clip.mp4").touch()
        self.enterContext(patch.object(media, "_ffmpeg_executable", return_value="ffmpeg"))
        self.enterContext(patch.object(hashing, "_worker_count", return_value=1))

    def test_parallel_completion_preserves_input_order_for_deduplication(self) -> None:
        first_started = Event()
        second_written = Event()

        def extract(executable, video, output, interval):
            if video.parent.name == "a":
                first_started.set()
                self.assertTrue(second_written.wait(5), "Second video did not run concurrently")
                return _write_frame(output)
            self.assertTrue(first_started.wait(5))
            count = _write_frame(output)
            second_written.set()
            return count

        with patch.object(media, "_extract_video", side_effect=extract):
            summary, images = media.extract_task(self.source, self.staging, 3, ffmpeg_max_parallel=2, tags=["蓝天"])

        self.assertEqual(summary["images_extracted"], 2)
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual([(image.video, image.video_dir) for image in images], [("a/clip.mp4", "0001-clip")])
        self.assertTrue(Path(images[0].path).is_file())
        self.assertEqual(images[0].file_sha256, hashlib.sha256(Path(images[0].path).read_bytes()).hexdigest())
        self.assertEqual(images[0].tags, ["蓝天"])
        self.assertFalse(list(self.staging.glob("*/*.json")))
        self.assertEqual(media.collect_published_images(self.staging, ["蓝天"]), images)
        self.assertEqual(list((self.staging / "0002-clip").iterdir()), [])

    def test_limit_one_runs_videos_serially(self) -> None:
        order = []

        def extract(executable, video, output, interval):
            order.append(video.parent.name)
            return _write_frame(output)

        with patch.object(media, "ThreadPoolExecutor") as pool, patch.object(media, "_extract_video", side_effect=extract):
            summary, _ = media.extract_task(self.source, self.staging, 3, ffmpeg_max_parallel=1)
        pool.assert_not_called()
        self.assertEqual(order, ["a", "b"])
        self.assertEqual(summary["videos_processed"], 2)

    def test_parallel_failure_identifies_bad_video_and_counts_successes(self) -> None:
        def extract(executable, video, output, interval):
            if video.parent.name == "a":
                raise RuntimeError("bad stream")
            return _write_frame(output)

        with patch.object(media, "_extract_video", side_effect=extract):
            with self.assertRaises(MediaExtractionError) as failure:
                media.extract_task(self.source, self.staging, 3, ffmpeg_max_parallel=2)

        summary = failure.exception.summary
        self.assertEqual(summary["errors"], [{"video": "a/clip.mp4", "message": "bad stream"}])
        self.assertEqual(summary["videos_processed"], 1)
        self.assertEqual(summary["images_extracted"], 1)
        self.assertFalse((self.staging / media.GALLERY_FILENAME).exists())
