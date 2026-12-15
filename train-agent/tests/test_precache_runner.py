from __future__ import annotations

import csv
import hashlib
import json
import signal
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

AGENT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(AGENT_SRC))

from train_agent.models import PrecacheShardRequest  # noqa: E402
from train_agent.plugins.backends import precache_runner as runner  # noqa: E402
from train_agent.precache import inspect_precache_shard  # noqa: E402


def _save_feature(path: Path, sample_id: str) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("feature/data.pkl", b"opaque")
        z.writestr("feature/data/0", sample_id.encode())
        z.writestr("feature/version", b"3\n")


class TestPrecacheRunner(unittest.TestCase):
    """Drive the supervisor with a fake DiffSynth process writing compact local indices."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "fc_720p_ar_fixture"
        self.output = self.cache / "shard_0" / "0"
        self.output.mkdir(parents=True)
        self.prompt = self.cache / "empty_prompt_embed.pt"
        self.csv = self.root / "metadata.csv"
        self.rows = [
            ["images/a.jpg", "first", "a"],
            ["images/b.jpg", '第一行, "引号"\r\nsecond line', "b"],
            ["images/c.jpg", "third", "c"],
            ["images/d.jpg", "fourth", "d"],
        ]
        with self.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "prompt", "sample_id"])
            writer.writerows(self.rows)
        self.spec_path = self.root / "run_spec_rank0.json"
        self.encoded: list[list[str]] = []
        self.interrupt_after: int | None = None
        self.popen = Mock(side_effect=self._encoder)
        popen_patch = patch.object(runner.subprocess, "Popen", self.popen)
        popen_patch.start()
        self.addCleanup(popen_patch.stop)

    def _plan(self) -> None:
        status = inspect_precache_shard(
            self.root,
            PrecacheShardRequest(
                feature_cache_id=self.cache.name, rank=0, expected_count=len(self.rows), verify=True
            ),
        )
        spec = {
            "node_rank": 0,
            "cache_root_dir": str(self.cache),
            "output_shard_dir": str(self.output.parent),
            "dataset_metadata_path": str(self.csv),
            "encode_empty_prompt": True,
            "shard_plan": {
                "expected_count": len(self.rows),
                "csv_sha256": hashlib.sha256(self.csv.read_bytes()).hexdigest(),
                "valid_indices": status.valid_indices,
                "invalid_indices": status.invalid_indices,
                "empty_prompt_ready": status.empty_prompt_ready,
            },
        }
        self.spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def _encoder(self, argv: list[str], **_kwargs: object) -> Mock:
        spec = json.loads(Path(argv[argv.index("--run_spec") + 1]).read_text(encoding="utf-8"))
        child = Mock()
        code = 0
        if runner.EMPTY_ENCODER in argv:
            self.assertFalse(spec["write_verified"])
            self.assertEqual([item["text"] for item in spec["prompts"]], [""])
            _save_feature(Path(spec["val_cache_dir"]) / spec["output_filename"], "empty")
        else:
            self.assertIn(runner.ENTRYPOINT, argv)
            scratch = Path(spec["output_shard_dir"]) / "0"
            self.assertNotEqual(scratch, self.output)
            scratch.mkdir(parents=True)
            with Path(spec["dataset_metadata_path"]).open(newline="", encoding="utf-8") as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader), ["image", "prompt", "sample_id"])
                for i, row in enumerate(reader):
                    dest = scratch / f"{i}.pth"
                    if i == self.interrupt_after:
                        dest.write_bytes(b"PK\x03\x04unfinished archive")
                        code = 137
                        break
                    _save_feature(dest, row[2])
                    self.encoded.append(row)
            if not code and spec["encode_empty_prompt"]:
                _save_feature(self.prompt, "empty")
        child.poll.return_value = code
        return child

    def _assert_original_order(self) -> None:
        self.assertEqual(len(list(self.output.glob("*.pth"))), len(self.rows))
        for i, row in enumerate(self.rows):
            with zipfile.ZipFile(self.output / f"{i}.pth") as feature:
                self.assertEqual(feature.read("feature/data/0").decode(), row[2])

    def test_holes_invalid_file_multiline_csv_and_idempotent_replay(self) -> None:
        _save_feature(self.output / "0.pth", "a")
        _save_feature(self.output / "2.pth", "c")
        (self.output / "1.pth").write_bytes(b"broken")
        _save_feature(self.prompt, "previous-empty")
        original = {p: p.read_bytes() for p in (self.output / "0.pth", self.output / "2.pth", self.prompt)}
        self._plan()
        self.assertEqual(runner.run(self.spec_path), 0)
        self.assertEqual(self.encoded, [self.rows[1], self.rows[3]])
        self._assert_original_order()
        for path, content in original.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual([p.read_bytes() for p in self.output.glob("1.invalid-*")], [b"broken"])
        self._plan()
        self.assertEqual(runner.run(self.spec_path), 0)
        self.popen.assert_called_once()

    def test_interruption_preserves_completed_files_and_retries_only_missing(self) -> None:
        self.interrupt_after = 2
        self._plan()
        self.assertEqual(runner.run(self.spec_path), 137)
        self.assertEqual(sorted(p.name for p in self.output.glob("*.pth")), ["0.pth", "1.pth"])
        self.assertFalse(self.prompt.exists())
        self.interrupt_after = None
        self._plan()
        self.assertEqual(runner.run(self.spec_path), 0)
        self.assertEqual(self.encoded, self.rows)
        self._assert_original_order()
        self.assertTrue(self.prompt.exists())

    def test_pause_stops_process_group_without_publishing_the_open_file(self) -> None:
        self.interrupt_after = 2
        self._plan()
        child = Mock(pid=1234)
        child.poll.return_value = None

        def running(argv: list[str], **kwargs: object) -> Mock:
            self._encoder(argv, **kwargs)
            return child

        self.popen.side_effect = running
        with (
            patch.object(runner.os, "killpg", create=True) as stop,
            patch.object(runner.time, "sleep", side_effect=lambda _: runner._stop(signal.SIGTERM, None)),
            self.assertRaises(SystemExit) as exc,
        ):
            runner.run(self.spec_path)
        self.assertEqual(exc.exception.code, 128 + signal.SIGTERM)
        stop.assert_called_once_with(child.pid, signal.SIGTERM)
        child.wait.assert_called_once()
        self.assertEqual(sorted(p.name for p in self.output.glob("*.pth")), ["0.pth", "1.pth"])

    def test_missing_empty_prompt_only(self) -> None:
        for i, row in enumerate(self.rows):
            _save_feature(self.output / f"{i}.pth", row[2])
        self.prompt.write_bytes(b"partial")
        self._plan()
        self.assertEqual(runner.run(self.spec_path), 0)
        self.assertEqual(self.encoded, [])
        self.assertIn(runner.EMPTY_ENCODER, self.popen.call_args.args[0])
        with zipfile.ZipFile(self.prompt) as archive:
            self.assertEqual(archive.read("feature/data/0"), b"empty")
        self._assert_original_order()

    def test_changed_csv_rejected_before_altering_output(self) -> None:
        bad = self.output / "1.pth"
        bad.write_bytes(b"broken")
        self._plan()
        self.csv.write_bytes(self.csv.read_bytes().replace(b"third", b"changed"))
        with self.assertRaisesRegex(ValueError, "CSV"):
            runner.run(self.spec_path)
        self.popen.assert_not_called()
        self.assertEqual(bad.read_bytes(), b"broken")

    def test_never_overwrite_feature_that_appeared_after_planning(self) -> None:
        self._plan()
        dest = self.output / "0.pth"
        _save_feature(dest, "concurrent write")
        before = dest.read_bytes()
        with self.assertRaises(FileExistsError):
            runner.run(self.spec_path)
        self.assertEqual(dest.read_bytes(), before)
