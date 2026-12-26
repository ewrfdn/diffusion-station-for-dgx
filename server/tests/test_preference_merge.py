"""Exercise merged DPO archives through the real HTTP routes and temporary fixture database."""

import json
import tarfile
from pathlib import Path
from unittest.mock import patch

from server.app.services.dataset_export import _manifest_revision
from server.tests.test_evaluations import CACHE, sha
from server.tests.test_preference_datasets import DATASETS, RL, VERSIONS, build_diffsynth_sharded_csv_view
from server.tests.test_preference_repairs import image_bytes
from server.tests.test_preferences import GROUPS, PreferenceFixture


class PreferenceMergeTest(PreferenceFixture):
    def group_with_scores(self, color, scores=(20, 80), *, weight=0.75):
        count = len(scores)
        self.batch(images_per_prompt=count, weights=[weight])
        for i in range(2 * count):
            self.publish(i, color=(color, 30, i))
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        group_id = self.group["id"]
        ids = [item["id"] for item in self.candidates(self.p)["items"]]
        self.score(group_id, dict(zip(ids, scores, strict=True)))
        return group_id, ids

    def score(self, group_id, values, revision=0):
        result = self.client.post(f"{GROUPS}/{group_id}/scores", json={
            "request_id": f"score-{revision}", "expected_revision": revision, "prompt_item_id": self.p,
            "scores": [{"candidate_id": cid, "score": value} for cid, value in values.items()],
        })
        self.assertEqual(result.status_code, 200, result.text)

    def preview(self, ids, status=200):
        result = self.client.post(RL + "/preview", json={"group_ids": ids})
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def export(self, ids, plan=None, status=201):
        result = self.client.post(RL + "/export", json={
            "group_ids": ids, "display_name": "合并测试",
            "selection_sha256": (plan or self.preview(ids))["selection_sha256"],
        })
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def pairs(self, result):
        response = self.client.get(f"{VERSIONS}/{result['version_id']}/pairs.jsonl")
        self.assertEqual(response.status_code, 200, response.text)
        return [json.loads(line) for line in response.content.splitlines()]

    def test_same_prompt_in_two_groups_keeps_separate_pairs_and_repair_provenance(self):
        first, (original,) = self.group_with_scores(1, (10,), weight=0.5)
        prompt_id = self.p
        repair = self.client.post(self.url + "/repairs", data={
            "prompt_item_id": prompt_id, "source_candidate_id": original, "score": "40",
            "request_id": "edit", "expected_revision": "1",
        }, files={"file": ("fix.png", image_bytes(), "image/png")})
        self.assertEqual(repair.status_code, 201, repair.text)
        second, (best, worst) = self.group_with_scores(2, (95, 75))
        self.assertEqual(self.p, prompt_id)
        expected = {first: (repair.json()["id"], original), second: (best, worst)}
        ids = sorted(expected)
        plan = self.preview(ids[::-1])
        self.assertEqual(plan, self.preview(ids))
        self.assertEqual(plan["group_ids"], ids)
        self.assertEqual((plan["prompt_count"], plan["incomplete_count"], plan["pair_count"], plan["sample_count"]),
                         (4, 2, 2, 4))
        saved = self.export(ids, plan)
        dataset = saved["dataset"]
        version, = dataset["preference_versions"]
        self.assertEqual((version["group_id"], version["group_ids"]), (ids[0], ids))
        self.assertIsNone(version["source_checkpoint_id"])
        self.assertIsNone(version["source_lora_name"])
        folder = Path(dataset["mount_dir"])
        with tarfile.open(folder / "versions" / (saved["version_id"] + ".tar"), "r:") as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            self.assertEqual(manifest["group_ids"], ids)
            self.assertEqual(manifest["files"]["selection.jsonl"], plan["selection_sha256"])
            for name, digest in manifest["files"].items():
                self.assertEqual(sha(archive.extractfile(name).read()), digest)
            source, *decisions = map(json.loads, archive.extractfile("selection.jsonl"))
            mapping = {row["sample_id"]: row for row in map(json.loads, archive.extractfile("export_items.jsonl"))}
        self.assertEqual({g["group_id"]: g["lora_weight"] for g in source["source"]["groups"]},
                         {first: 0.5, second: 0.75})
        pairs = self.pairs(saved)
        self.assertEqual(len({row["pair_id"] for row in pairs}), 2)
        self.assertEqual([p["source_group_id"] for p in pairs], ids)
        self.assertEqual(len({row["prompt_sha256"] for row in pairs}), 1)
        with tarfile.open(folder / "shards/shard_000.tar", "r:") as shard:
            for pair, decision in zip(pairs, decisions, strict=True):
                gid = pair["source_group_id"]
                self.assertEqual(pair["group_id"], ids[0])  # v1 Agent compatibility
                self.assertEqual((decision["group_id"], decision["prompt_item_id"]), (gid, prompt_id))
                self.assertEqual(decision["pair_id"], pair["pair_id"])
                for side, cid in zip(("chosen_id", "rejected_id"), expected[gid], strict=True):
                    sid = pair[side]
                    meta = json.load(shard.extractfile(sid + ".json"))
                    self.assertEqual((meta["group_id"], meta["pair_id"], meta["candidate_id"]),
                                     (gid, pair["pair_id"], cid))
                    self.assertEqual((mapping[sid]["source_group_id"], mapping[sid]["candidate_id"]), (gid, cid))
                    self.assertEqual(decision["decision"][side], cid)
                    if cid == repair.json()["id"]:
                        self.assertEqual(mapping[sid]["source_candidate_id"], original)
        view = build_diffsynth_sharded_csv_view(folder, 2)
        self.assertEqual({s.sample_id for shard in view.shards for s in shard}, mapping.keys())

    def test_reordering_and_rescoring_preserve_cache_until_group_membership_changes(self):
        a, _ = self.group_with_scores(1)
        b, (_, high) = self.group_with_scores(2)
        first = self.export([a, b])
        self.assertEqual(self.export([b, a])["version_id"], first["version_id"])
        dataset = first["dataset"]
        request = {"dataset_id": dataset["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"}}
        result = self.client.post(CACHE + "/train", json=request)
        self.assertEqual(result.status_code, 202, result.text)
        cache = result.json()["feature_cache"]
        self.event(result.json()["precache_job"]["id"], 1, "job_finished", status="succeeded", cache_result={
            "feature_cache_id": cache["id"], "item_count": 4, "total_bytes": 1024, "synced_nodes": ["spark-0"],
        }).raise_for_status()
        self.score(b, {high: 0}, revision=1)
        second = self.export([b, a])
        self.assertTrue(second["reused"])
        self.assertNotEqual(first["version_id"], second["version_id"])
        self.assertEqual(second["dataset"]["id"], dataset["id"])
        self.assertEqual(second["dataset"]["manifest_sha256"], dataset["manifest_sha256"])
        old = {p["source_group_id"]: p for p in self.pairs(first)}
        new = {p["source_group_id"]: p for p in self.pairs(second)}
        self.assertEqual(old[a], new[a])
        self.assertEqual(old[b]["chosen_id"], new[b]["rejected_id"])
        self.assertEqual(old[b]["rejected_id"], new[b]["chosen_id"])
        reused = self.client.post(CACHE + "/train", json=request).json()
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["feature_cache"]["id"], cache["id"])
        c, _ = self.group_with_scores(3)
        changed = self.export([a, c])
        self.assertFalse(changed["reused"])
        self.assertNotEqual(changed["dataset"]["manifest_sha256"], dataset["manifest_sha256"])
        fresh = self.client.post(CACHE + "/train", json={**request, "dataset_id": changed["dataset"]["id"]}).json()
        self.assertNotEqual(fresh["feature_cache"]["id"], cache["id"])

    def test_all_sources_protected_until_dataset_deleted(self):
        ids = [self.group_with_scores(color)[0] for color in (1, 2, 3)]
        dataset = self.export(ids)["dataset"]
        for gid in ids:
            self.assertEqual(self.client.delete(f"{GROUPS}/{gid}").status_code, 409)
        self.agent.delete_job.assert_not_called()
        self.client.delete(f"{DATASETS}/{dataset['id']}").raise_for_status()
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_version_groups").fetchone()[0], 0)
        for gid in ids:
            self.client.delete(f"{GROUPS}/{gid}").raise_for_status()
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_corrupt_merged_version_blocks_download_reuse_and_caching(self):
        ids = [self.group_with_scores(color)[0] for color in (1, 2)]
        saved = self.export(ids)
        dataset, version = saved["dataset"], saved["version_id"]
        archive = Path(dataset["mount_dir"]) / "versions" / (version + ".tar")
        with archive.open("r+b") as stream:
            stream.write(b"corrupt")
        self.assertEqual(self.client.get(f"{VERSIONS}/{version}/pairs.jsonl").status_code, 409)
        self.export(ids, status=409)
        request = {"dataset_id": dataset["id"], "model_id": "m", "resolution_profile": {"name": "720p_ar"}}
        self.agent.submit_precache_job.reset_mock()
        self.assertEqual(self.client.post(CACHE + "/train", json=request).status_code, 409)
        self.agent.submit_precache_job.assert_not_called()
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_versions").fetchone()[0], 1)

    def test_duplicate_conflicting_images_empty_groups_and_ambiguous_requests_rejected(self):
        a, _ = self.group_with_scores(1)
        b, _ = self.group_with_scores(1, (90, 10))
        tied, _ = self.group_with_scores(2, (50, 50))
        for ids in ([a, b], [a, tied]):
            with self.subTest(ids=ids):
                self.preview(ids, status=409)
        for payload in ({}, {"group_ids": []}, {"group_ids": [a, a]}, {"group_id": a, "group_ids": [b]}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post(RL + "/preview", json=payload).status_code, 422)
        legacy = self.client.post(RL + "/preview", json={"group_id": a}).json()
        self.assertEqual(self.preview([a]), legacy)
        self.assertEqual(self.preview([tied])["pair_count"], 0)

    def test_changed_model_revision_cannot_be_merged(self):
        a, _ = self.group_with_scores(1)
        with self.db:
            self.db.execute("UPDATE local_models SET revision_sha256='other' WHERE id='m'")
        self.cache(self.sid)
        self.body["val_cache_id"] = self.complete_cache()["feature_cache_id"]
        b, _ = self.group_with_scores(2)
        self.preview([a, b], status=409)

    def test_change_to_secondary_group_invalidates_preview_and_aborts_during_publish(self):
        sources = dict(self.group_with_scores(color) for color in (1, 2))
        ids = sorted(sources)
        gid = ids[-1]
        low, high = sources[gid]
        preview = self.preview(ids)
        self.score(gid, {low: 30}, revision=1)
        self.export(ids, preview, status=409)
        refreshed = self.preview(ids)

        def change_after_packing(entries):
            self.score(gid, {high: 0}, revision=2)
            return _manifest_revision(entries)

        with patch("server.app.services.dataset_export._manifest_revision", side_effect=change_after_packing):
            self.export(ids, refreshed, status=409)
        self.assertFalse(list(self.settings.train_data_root.rglob("*.tar")))
        for table in ("preference_versions", "preference_version_groups"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
