"""Real DPO image uploads, archives, train-agent index and HTTP lifecycle in a temporary workspace."""

import io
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

from PIL import Image

from server.app.migrations import run_migrations
from server.app.schemas.llm import ConfiguredModel
from server.app.services.dataset_export import DatasetExportService, _manifest_revision
from server.app.services.preference_versions import export
from server.app.services.training import TrainingService
from server.tests.test_evaluations import CACHE, sha
from server.tests.test_preference_templates import reply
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

    def score(self, prompt_item_id, revision, values):
        result = self.client.post(self.url + "/scores", json={
            "prompt_item_id": prompt_item_id, "expected_revision": revision, "request_id": f"manual-{revision}",
            "scores": [{"candidate_id": candidate_id, "score": score} for candidate_id, score in values.items()],
        })
        self.assertTrue(result.is_success, result.text)

    def repair(self, source, score, revision):
        image = io.BytesIO()
        Image.new("RGB", (256, 256), (63, 82, 100 + revision)).save(image, format="PNG")
        result = self.client.post(self.url + "/repairs", data={
            "prompt_item_id": self.p, "source_candidate_id": source, "score": str(score),
            "expected_revision": str(revision), "request_id": f"repair-{revision}",
            "evidence": "人工修复指尖",
        }, files={"file": ("edited.png", image.getvalue(), "image/png")})
        self.assertEqual(result.status_code, 201, result.text)
        self.assertEqual(result.json()["revision"], revision + 1)
        return result.json()

    def selection(self, result):
        folder = Path(result["dataset"]["mount_dir"])
        with tarfile.open(folder / "versions" / f"{result['version_id']}.tar", "r:") as version:
            return [json.loads(line) for line in version.extractfile("selection.jsonl")]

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

    def test_model_scores_export_directly_and_manual_override_reverses_the_same_pool(self):
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        response = reply(json.dumps({"decision": "scored", "scores": [
            {"i": 1, "score": 80, "evidence": "主体清楚"},
            {"i": 2, "score": 20, "evidence": "背景不完整"},
        ]}))
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", return_value=response),
        ):
            result = self.client.post(self.url + "/model-review", json={
                "prompt_item_id": self.p, "expected_revision": 0, "model_id": 7, "kind": "rewards",
            })
        self.assertEqual(result.status_code, 200, result.text)
        vote = result.json()
        best, worst = vote["validate_json"]["display_order"]
        self.assertEqual(vote["role"], "vote")
        plan = self.preview()
        self.assertEqual((plan["scored_count"], plan["incomplete_count"], plan["pair_count"]), (1, 1, 1))
        self.assertEqual((plan["tied_count"], plan["legacy_count"]), (0, 0))
        self.assertEqual(self.client.get(GROUPS).json()["items"][0]["pair_count"], 1)
        original = self.export(plan)
        _, frozen = self.selection(original)
        self.assertEqual((frozen["decision"]["chosen_id"], frozen["decision"]["rejected_id"]), (best, worst))
        self.assertEqual({s["annotation_id"] for s in frozen["scores"]}, {vote["id"]})
        self.assertEqual({s["source"] for s in frozen["scores"]}, {"model"})
        self.score(self.p, 1, {best: 0})
        self.export(plan, status=409)
        edited = self.export()
        self.assertTrue(edited["reused"])
        self.assertEqual(original["dataset"]["id"], edited["dataset"]["id"])
        self.assertNotEqual(original["version_id"], edited["version_id"])
        self.assertEqual(self.pairs(original)[0]["chosen_id"], self.pairs(edited)[0]["rejected_id"])
        _, revised = self.selection(edited)
        by_id = {s["candidate_id"]: s for s in revised["scores"]}
        self.assertEqual((by_id[best]["source"], by_id[best]["score"]), ("human", 0))
        self.assertEqual((by_id[worst]["source"], by_id[worst]["score"]), ("model", 20))
        self.assertEqual(by_id[worst]["annotation_id"], vote["id"])
        self.assertEqual(self.selection(original)[1], frozen)

    def test_incomplete_or_tied_scores_never_fall_back_to_manual_pairs(self):
        self.pair()
        self.pair(3, 2, prompt_item_id=self.q)
        previous = self.preview()
        self.assertEqual(previous["legacy_count"], 2)
        self.score(self.p, 1, {self.ids[0]: 0})
        partial = self.preview()
        self.assertEqual((partial["pair_count"], partial["incomplete_count"], partial["legacy_count"]), (1, 1, 1))
        self.export(previous, status=409)
        self.score(self.p, 2, {self.ids[0]: 9})
        self.export(partial, status=409)
        self.score(self.p, 3, {self.ids[1]: 9})
        tied = self.preview()
        self.assertEqual((tied["pair_count"], tied["scored_count"], tied["tied_count"]), (1, 1, 1))
        self.assertEqual((tied["legacy_count"], tied["incomplete_count"]), (1, 0))
        self.assertEqual(self.client.get(GROUPS).json()["items"][0]["pair_count"], 1)
        (pair,) = self.pairs(self.export())
        self.assertEqual(pair["pair_id"], "p000002")
        self.score(self.q, 1, {self.ids[2]: 0, self.ids[3]: 0})
        self.assertEqual(self.preview()["pair_count"], 0)
        self.export(status=400)

    def test_tied_extremes_use_first_generated_candidate_and_freeze_middle_scores(self):
        self.batch(images_per_prompt=4)
        for i in range(8):
            self.publish(i)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.group_id = self.group["id"]
        ids = [c["id"] for c in self.candidates(self.p)["items"]]
        # Score in reverse generation order. Upper and lower ties both use the
        # smallest ordinal, so only positions 0 and 1 enter the training pool.
        self.score(self.p, 0, {ids[3]: 90, ids[2]: 10, ids[1]: 90, ids[0]: 10})
        plan = self.preview()
        self.assertEqual((plan["sample_count"], plan["pair_count"]), (2, 1))
        first = self.export(plan)
        _, row = self.selection(first)
        self.assertEqual((row["decision"]["chosen_id"], row["decision"]["rejected_id"]), (ids[1], ids[0]))
        self.assertEqual([s["candidate_id"] for s in row["scores"]], ids)
        self.assertEqual([s["score"] for s in row["scores"]], [10, 90, 10, 90])
        self.score(self.p, 1, {ids[2]: 45, ids[3]: 56})
        self.export(plan, status=409)
        second = self.export()
        self.assertTrue(second["reused"])
        self.assertNotEqual(first["version_id"], second["version_id"])
        self.assertEqual(self.pairs(first), self.pairs(second))
        self.assertEqual(self.export()["version_id"], second["version_id"])
        self.score(self.p, 2, {ids[2]: 100})
        third = self.export()
        self.assertFalse(third["reused"])
        self.assertEqual(self.selection(third)[1]["decision"]["chosen_id"], ids[2])

    def test_withdrawn_reward_decision_cannot_resurrect_an_older_pair(self):
        self.pair()
        self.review({"decision": "scored", "scores": [
            {"candidate_id": self.ids[0], "reward": 0.9},
            {"candidate_id": self.ids[1], "reward": 0.1},
        ]}, request_id="scores", expected_revision=1, kind="rewards")
        current = self.preview()
        self.assertEqual((current["scored_count"], current["legacy_count"]), (1, 0))
        self.assertEqual(self.pairs(self.export())[0]["chosen_id"], "000001")
        self.review({"decision": "withdrawn"}, request_id="removed", expected_revision=2, kind="rewards")
        self.assertEqual(self.preview()["pair_count"], 0)
        self.export(current, status=409)

    def test_duplicate_or_missing_images_are_not_exported_despite_complete_scores(self):
        self.batch()
        for i in range(4):
            self.publish(i, color=(12, 17, 0) if i < 2 else None)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.group_id = self.group["id"]
        rows = self.candidates()["items"]
        self.score(self.p, 0, {rows[0]["id"]: 0, rows[1]["id"]: 80})
        self.score(self.q, 0, {rows[2]["id"]: 0, rows[3]["id"]: 80})
        plan = self.preview()
        self.assertEqual((plan["incomplete_count"], plan["pair_count"]), (1, 1))
        with self.db:
            self.db.execute("UPDATE generated_images SET file_state='missing' WHERE id=?",
                            (rows[2]["generated_image_id"],))
        self.export(plan, status=409)
        self.assertEqual(self.preview()["pair_count"], 0)
        self.export(status=400)

    def test_repair_can_win_against_its_source_without_rewriting_original_images_or_versions(self):
        source, second = self.ids[:2]
        original = self.root / "generated" / self.spec["images"][0]["generated_image_id"] / "image.png"
        before = original.read_bytes()
        self.score(self.p, 0, {source: 12, second: 85})
        old_plan = self.preview()
        old = self.export(old_plan)
        old_snapshot = self.selection(old)
        self.assertNotIn("source_candidate_id", old_snapshot[1]["scores"][0])

        repaired = self.repair(source, 100, revision=1)
        self.export(old_plan, status=409)
        plan = self.preview()
        self.assertEqual((plan["scored_count"], plan["pair_count"], plan["sample_count"]), (1, 1, 2))
        result = self.export(plan)
        self.assertFalse(result["reused"])
        self.assertNotEqual(result["dataset"]["id"], old["dataset"]["id"])
        _, row = self.selection(result)
        self.assertEqual((row["decision"]["chosen_id"], row["decision"]["rejected_id"]), (repaired["id"], source))
        self.assertEqual([s["candidate_id"] for s in row["scores"]], [source, second, repaired["id"]])
        edit = row["scores"][-1]
        self.assertEqual((edit["source_candidate_id"], edit["score"], edit["source"]), (source, 100, "human"))
        repaired_file = self.root / "generated" / edit["generated_image_id"] / "image.png"
        self.assertNotEqual(repaired_file, original)
        self.assertEqual(sha(repaired_file.read_bytes()), edit["file_sha256"])
        folder = Path(result["dataset"]["mount_dir"])
        with tarfile.open(folder / "versions" / f"{result['version_id']}.tar", "r:") as archive:
            mapping = [json.loads(line) for line in archive.extractfile("export_items.jsonl")]
        self.assertNotIn("source_candidate_id", mapping[0])
        self.assertEqual(mapping[1]["source_candidate_id"], source)
        self.assertEqual(mapping[1]["candidate_id"], repaired["id"])
        self.assertEqual(self.pairs(result)[0]["chosen_id"], mapping[1]["sample_id"])
        view = build_diffsynth_sharded_csv_view(folder, 2)
        self.assertEqual(view.sample_count, 2)
        for rank, expected in enumerate([before, repaired_file.read_bytes()]):
            (sample,) = view.shards[rank]
            self.assertEqual(sample.prompt, self.group["params"]["prompts"][0]["text"])
            target = self.root / f"rank{rank}"
            extract_images([sample], target)
            self.assertEqual((target / sample.image).read_bytes(), expected)
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(self.selection(old), old_snapshot)
        self.assertEqual(self.pairs(old)[0]["chosen_id"], "000002")

    def test_non_selected_repair_reuses_cache_until_new_image_enters_the_pair(self):
        source, second = self.ids[:2]
        self.score(self.p, 0, {source: 15, second: 85})
        old = self.export()
        request = {"dataset_id": old["dataset"]["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"}}
        job = self.client.post(CACHE + "/train", json=request).json()
        cache_id = job["feature_cache"]["id"]
        self.event(job["precache_job"]["id"], 1, "job_finished", status="succeeded", cache_result={
            "feature_cache_id": cache_id, "item_count": 2, "total_bytes": 2000, "synced_nodes": ["spark-0", "spark-1"],
        }).raise_for_status()
        # An equal score at an extreme keeps the earlier generation.
        repaired = self.repair(source, 85, revision=1)
        tied = self.export()
        self.assertTrue(tied["reused"])
        self.assertNotEqual(tied["version_id"], old["version_id"])
        self.assertEqual(tied["dataset"]["id"], old["dataset"]["id"])
        self.assertEqual(self.pairs(tied), self.pairs(old))
        self.assertEqual(self.selection(tied)[1]["scores"][-1]["source_candidate_id"], source)
        self.assertTrue(self.client.post(CACHE + "/train", json=request).json()["reused"])

        self.score(self.p, 2, {repaired["id"]: 0})
        changed = self.export()
        self.assertFalse(changed["reused"])
        self.assertEqual(self.selection(changed)[1]["decision"]["rejected_id"], repaired["id"])
        request["dataset_id"] = changed["dataset"]["id"]
        fresh = self.client.post(CACHE + "/train", json=request).json()
        self.assertNotEqual(fresh["feature_cache"]["id"], cache_id)
        self.assertEqual(fresh["precache_job"]["total_count"], 2)

    def test_repair_needs_all_original_scores_and_its_own_verified_file(self):
        repaired = self.repair(self.ids[0], 95, revision=0)
        self.assertEqual(self.preview()["pair_count"], 0)
        self.score(self.p, 1, {self.ids[0]: 0})
        self.assertEqual(self.preview()["pair_count"], 0)
        self.score(self.p, 2, {self.ids[1]: 50})
        plan = self.preview()
        self.assertEqual(plan["pair_count"], 1)
        path = self.root / "generated" / repaired["generated_image_id"] / "image.png"
        path.write_bytes(b"changed after preview")
        self.export(plan, status=409)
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
