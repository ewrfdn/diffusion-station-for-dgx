"""Real DPO image uploads, archives, train-agent index and HTTP lifecycle in a temporary workspace."""

import json
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from server.app.migrations import run_migrations
from server.app.services.dataset_export import DatasetExportService, _manifest_revision
from server.app.services.preference_versions import export
from server.app.services.training import TrainingService
from server.tests.test_evaluations import CACHE, sha
from server.tests.test_preferences import GROUPS, PreferenceFixture

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train-agent" / "src"))
from train_agent.plugins.dataset_views import (
    build_diffsynth_sharded_csv_view,
    extract_images,
)

DATASETS = "/api/training/datasets"
RL = "/api/training/preference/datasets"
VERSIONS = "/api/training/preference/versions"


class PreferenceMigrationTest(unittest.TestCase):
    def test_upgrade_from_0008_keeps_existing_datasets_as_sft(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.sqlite3"
        run_migrations(path)
        training = TrainingService(path)
        training.initialize()
        original = training.exported_datasets.create({
            "id": "existing", "display_name": "普通图文", "sample_count": 3, "shard_count": 1,
            "total_bytes": 100, "mount_dir": str(path.parent / "existing"), "manifest_sha256": "old",
        })
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                DROP TABLE preference_versions;
                ALTER TABLE exported_datasets DROP COLUMN purpose;
                DELETE FROM schema_migration WHERE name='0009_preference_versions';
            """)
        for _ in range(2):
            run_migrations(path)
            training.initialize()
            self.assertEqual(training.exported_datasets.list(), [original])
            self.assertEqual(original["purpose"], "sft")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM preference_versions").fetchone()[0], 0)
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])


class PreferenceDatasetTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch()
        for i in range(4):
            self.publish(i)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.ids = [entry["id"] for entry in self.candidates()["items"]]
        self.group_id = self.group["id"]

    def pair(self, chosen=1, rejected=0, **overrides):
        return self.review({
            "decision": "pair", "chosen_id": self.ids[chosen], "rejected_id": self.ids[rejected],
            "evidence": "人工评语不能变成提示词",
        }, **overrides)

    def preview(self):
        result = self.client.post(RL + "/preview", json={"group_id": self.group_id})
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def export(self, plan=None, status=201, name="偏好对"):
        response = self.client.post(RL + "/export", json={
            "display_name": name, "group_id": self.group_id,
            "selection_sha256": (plan or self.preview())["selection_sha256"],
        })
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def pairs(self, result):
        response = self.client.get(f"{VERSIONS}/{result['version_id']}/pairs.jsonl")
        self.assertEqual(response.status_code, 200, response.text)
        version = next(v for v in result["dataset"]["preference_versions"] if v["id"] == result["version_id"])
        self.assertEqual(sha(response.content), version["pairs_sha256"])
        self.assertTrue(response.content.endswith(b"\n"))
        return [json.loads(line) for line in response.content.splitlines()]

    def test_real_tar_preference_mapping_and_two_node_view(self):
        self.pair()
        self.pair(2, 3, prompt_item_id=self.q)
        plan = self.preview()
        self.assertEqual((plan["pair_count"], plan["sample_count"], plan["prompt_count"]), (2, 4, 2))
        self.assertEqual(self.client.get(GROUPS).json()["items"][0]["pair_count"], 2)
        first = self.export(plan)
        self.assertFalse(first["reused"])
        ds = first["dataset"]
        self.assertEqual((ds["purpose"], ds["sample_count"]), ("preference", 4))
        self.assertEqual(ds["preference_versions"][0]["model_id"], "m")
        folder = Path(ds["mount_dir"])
        manifest = json.loads((folder / "manifest.json").read_bytes())
        self.assertEqual(manifest["purpose"], "preference")
        self.assertEqual(manifest["revision_sha256"], ds["manifest_sha256"])
        self.assertEqual(self.client.get(DATASETS).json()["items"][0], ds)
        with tarfile.open(folder / "shards/shard_000.tar", "r:") as archive:
            self.assertEqual(len(archive.getmembers()), 12)
            for i in range(4):
                stem = f"{i + 1:06d}"
                text = self.group["params"]["prompts"][i // 2]["text"]
                self.assertEqual(archive.extractfile(stem + ".txt").read().decode(), text)
                meta = json.load(archive.extractfile(stem + ".json"))
                self.assertEqual((meta["id"], meta["item_id"], meta["caption"]), (stem, self.ids[i], text))
                self.assertEqual(sha(archive.extractfile(stem + ".png").read()), meta["sha256"])
                self.assertNotIn("chosen_id", meta)
                self.assertNotIn("evidence", meta)
        view = build_diffsynth_sharded_csv_view(folder, 2)
        self.assertEqual(view.sample_count, 4)
        self.assertEqual([[s.sample_id for s in shard] for shard in view.shards],
                         [["000001", "000003"], ["000002", "000004"]])
        for rank, samples in enumerate(view.shards):
            extract_images(samples, self.root / f"node{rank}")
        pairs = self.pairs(first)
        self.assertEqual([(row["chosen_id"], row["rejected_id"]) for row in pairs],
                         [("000002", "000001"), ("000003", "000004")])
        for i, row in enumerate(pairs):
            self.assertEqual(row["split"], "train")
            for shard in view.shards:
                self.assertEqual(sha(shard[i].prompt.encode()), row["prompt_sha256"])
        with tarfile.open(folder / "versions" / f"{first['version_id']}.tar", "r:") as version:
            manifest = json.load(version.extractfile("manifest.json"))
            self.assertEqual(manifest["dataset_manifest_sha256"], ds["manifest_sha256"])
            self.assertEqual(manifest["selection_sha256"], plan["selection_sha256"])
            self.assertEqual(sha(version.extractfile("selection.jsonl").read()), plan["selection_sha256"])
            for filename, digest in manifest["files"].items():
                self.assertEqual(sha(version.extractfile(filename).read()), digest)

    def test_only_current_v1_decisions_and_no_silent_export_after_changes(self):
        self.pair(role="vote")
        self.pair(expected_revision=1, request_id="v2", rubric_version="v2")
        self.review({"decision": "tie"}, prompt_item_id=self.q)
        self.assertEqual(self.preview()["pair_count"], 0)
        self.export(status=400)
        self.pair(expected_revision=2, request_id="final")
        before = self.preview()
        self.assertEqual(before["pair_count"], 1)
        self.review({"decision": "withdrawn"}, request_id="withdraw", expected_revision=3)
        self.export(before, status=409)
        self.assertEqual(self.preview()["pair_count"], 0)
        self.assertEqual(self.client.get(GROUPS).json()["items"][0]["pair_count"], 0)
        self.assertFalse(list(self.settings.train_data_root.rglob("*.tar")))

    def test_idempotent_export_reversal_reuses_shards_and_cache_sft_is_blocked(self):
        self.pair()
        first = self.export()
        ds = first["dataset"]
        retry = self.export()
        self.assertTrue(retry["reused"])
        self.assertEqual(first["version_id"], retry["version_id"])
        self.assertEqual(retry["dataset"], ds)
        request = {"dataset_id": ds["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"}}
        result = self.client.post(CACHE + "/train", json=request)
        self.assertEqual(result.status_code, 202, result.text)
        cache = result.json()["feature_cache"]
        self.assertEqual(cache["dataset_purpose"], "preference")
        job = result.json()["precache_job"]
        self.assertEqual((job["total_count"], cache["cache_type"]), (2, "train_feature"))
        spec = self.agent.submit_precache_job.call_args.args[0]
        self.assertEqual(spec["dataset_manifest_sha256"], ds["manifest_sha256"])
        incomplete = self.event(job["id"], 1, "feature_cache_ready", feature_cache_id=cache["id"],
                                item_count=1, total_bytes=1000, synced_nodes=["spark-0"])
        self.assertEqual(incomplete.status_code, 409)
        self.assertEqual(self.repo.feature_caches.get(cache["id"])["status"], "building")
        self.event(job["id"], 1, "job_finished", status="succeeded", cache_result={
            "feature_cache_id": cache["id"], "item_count": 2, "total_bytes": 2000, "synced_nodes": ["spark-0", "spark-1"],
        }).raise_for_status()
        caches = {c["id"]: c for c in self.client.get(CACHE).json()["items"]}
        self.assertEqual(caches[cache["id"]]["dataset_purpose"], "preference")
        self.assertEqual(caches["fc_old"]["dataset_purpose"], "sft")
        blocked = self.client.post("/api/training/jobs", json={"display_name": "SFT", "train_cache_id": cache["id"]})
        self.assertEqual(blocked.status_code, 409, blocked.text)
        self.agent.submit_train_job.assert_not_called()
        self.pair(0, 1, request_id="reverse", expected_revision=1)
        second = self.export(name="复核")
        self.assertTrue(second["reused"])
        self.assertEqual(second["dataset"]["id"], ds["id"])
        self.assertEqual(len(second["dataset"]["preference_versions"]), 2)
        self.assertEqual(second["dataset"]["manifest_sha256"], ds["manifest_sha256"])
        self.assertNotEqual(first["version_id"], second["version_id"])
        self.assertEqual(self.pairs(first)[0]["chosen_id"], "000002")
        self.assertEqual(self.pairs(second)[0]["chosen_id"], "000001")
        self.assertTrue(self.client.post(CACHE + "/train", json=request).json()["reused"])
        self.assertEqual(self.client.delete(self.url).status_code, 409)
        self.agent.delete_job.assert_not_called()
        url = DATASETS + "/" + ds["id"]
        self.assertEqual(self.client.delete(url).status_code, 409)
        self.client.delete(CACHE + "/" + cache["id"]).raise_for_status()
        self.client.delete(url).raise_for_status()
        self.assertFalse(Path(ds["mount_dir"]).exists())
        self.assertEqual(self.client.get(f"{VERSIONS}/{first['version_id']}/pairs.jsonl").status_code, 404)
        self.client.delete(self.url).raise_for_status()
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_new_pool_after_selection_grows_and_no_pair_straddles_shards(self):
        self.pair()
        first = self.export()
        self.pair(2, 3, prompt_item_id=self.q)
        second = export(DatasetExportService(self.settings, self.repo), self.group_id, "两对",
                        self.preview()["selection_sha256"], target_shard_bytes=1)
        self.assertFalse(second["reused"])
        self.assertNotEqual(first["dataset"]["id"], second["dataset"]["id"])
        self.assertEqual(second["dataset"]["shard_count"], 2)
        folder = Path(second["dataset"]["mount_dir"])
        for i, path in enumerate(sorted((folder / "shards").glob("*.tar"))):
            with tarfile.open(path, "r:") as archive:
                self.assertEqual({p.split(".")[0] for p in archive.getnames()},
                                 {f"{2*i+1:06d}", f"{2*i+2:06d}"})

    def test_changed_original_and_mid_export_reversal_do_not_leave_partial_files(self):
        self.pair()
        plan = self.preview()
        path = self.root / "generated" / self.spec["images"][1]["generated_image_id"] / "image.png"
        saved = path.read_bytes()
        path.write_bytes(b"damaged")
        self.export(plan, status=409)
        path.write_bytes(saved)

        def change_after_packing(entries):
            self.pair(0, 1, request_id="reverse", expected_revision=1)
            return _manifest_revision(entries)

        with patch("server.app.services.dataset_export._manifest_revision", side_effect=change_after_packing):
            self.export(plan, status=409)
        self.assertFalse(list(self.settings.train_data_root.rglob("*.tar")))
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_versions").fetchone()[0], 0)

    def test_concurrent_exports_create_one_pool_and_damage_blocks_precache(self):
        self.pair()
        plan = self.preview()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.export, [plan, plan]))
        self.assertEqual(len({r["version_id"] for r in results}), 1)
        self.assertEqual(sum(r["reused"] for r in results), 1)
        ds = results[0]["dataset"]
        self.assertEqual(len(list(self.settings.train_data_root.rglob("shard_*.tar"))), 1)
        path = Path(ds["mount_dir"]) / "shards/shard_000.tar"
        with path.open("r+b") as stream:
            stream.write(b"tampered")
        result = self.client.post(CACHE + "/train", json={
            "dataset_id": ds["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"},
        })
        self.assertEqual(result.status_code, 409, result.text)
        self.export(plan, status=409)
