"""Import source pairs exactly once, then freeze only the active selection."""

import hashlib
import io
import json
import os
import random
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from server.app.services import rl_export_versions, rl_imports, rl_items
from server.tests.test_mask_dpo import API, MASK, RL, png, zip_of
from server.tests.test_preference_training import PreferenceTrainingFixture
from tools.split_mask_dpo import split

IMPORTS = RL + "/imports"


def part(n, masked=True, reverse=False, prompt=None, mask_value=128):
    item = {"prompt": prompt or f"样本 {n}", "chosen": "a.png", "rejected": "b.png"}
    files = {"a.png": png(n * 2), "b.png": png(n * 2 + 1)}
    if reverse:
        item["chosen"], item["rejected"] = item["rejected"], item["chosen"]
    if masked:
        item["mask"] = "m.png"
        files["m.png"] = png(mask_value, "L")
    files["pairs.jsonl"] = json.dumps(item, ensure_ascii=False)
    return zip_of(files)


class TestMaskDpoImports(PreferenceTrainingFixture):
    def start(self, target=None):
        body = {"collection_id": target} if target else {"display_name": "分批测试"}
        res = self.client.post(IMPORTS, json=body)
        self.assertEqual(res.status_code, 201, res.text)
        return IMPORTS + "/" + res.json()["id"]

    def send(self, url, raw, status=200, name="part.zip"):
        res = self.client.post(url + "/parts", files={"file": (name, raw, "application/zip")})
        self.assertEqual(res.status_code, status, res.text)
        return res.json()

    def commit(self, url, ids=None, status=201):
        if ids is None:
            ids = [p["id"] for p in self.client.get(url).json()["parts"]]
        res = self.client.post(url + "/commit", json={"part_ids": ids})
        self.assertEqual(res.status_code, status, res.text)
        return res.json()

    def export(self, source, status=201):
        r = self.client.post(f"{RL}/{source['id']}/export", json={
            "revision": source["revision"], "display_name": source["display_name"], "model_id": "m",
        })
        self.assertEqual(r.status_code, status, r.text)
        return r.json()

    def list_masks(self):
        return [d for d in self.client.get(API + "/datasets").json()["items"] if "mask_count" in d]

    def test_retry_unmasked_parts_order_and_one_training_cache(self):
        url = self.start()
        first = part(1, False)
        saved = self.send(url, first)
        self.assertEqual(saved["mask_count"], 0)
        self.send(url, b"broken", 422)
        with patch("server.app.services.mask_dpo_zip.MAX_BYTES", len(first)):
            self.assertEqual(self.send(url, first), saved)
            self.send(url, part(2), 413)
        self.assertEqual(self.list_masks(), [])
        second = self.send(url, part(2))
        self.assertEqual((second["pair_count"], second["mask_count"]), (2, 1))
        ids = [p["id"] for p in second["parts"]]
        self.commit(url, ids[:-1], 409)
        self.commit(url, ids + ids[:1], 409)
        source = self.commit(url, ids[::-1])
        self.assertEqual(self.commit(url, ids[::-1]), source)
        self.assertEqual(self.client.get(url).json()["result"], source)
        self.assertEqual(self.list_masks(), [])
        self.exported = self.export(source)
        self.send(url, part(3), 409)
        dataset, = self.list_masks()
        self.assertTrue(dataset["mask_is_latest"])
        self.assertEqual(dataset["mask_revision"], 1)
        self.assertEqual(dataset["sample_count"], 4)
        view = self.client.get(f"{MASK}/{dataset['id']}/pairs").json()
        self.assertEqual([r["prompt"] for r in view["items"]], ["样本 2", "样本 1"])
        self.assertEqual([r["has_mask"] for r in view["items"]], [True, False])
        self.prepare_cache()
        job = self.post_job(init_checkpoint_id=self.reference["id"])
        binding = job["spec"]["preference"]
        self.assertEqual((binding["pair_count"], binding["mask_count"]), (2, 1))

    def test_append_to_existing_deduplicates_with_source_and_preserves_old_cache(self):
        initial = self.start()
        self.send(initial, part(1))
        source = self.commit(initial)
        original = self.export(source)
        self.exported = original
        self.prepare_cache()
        old = original["dataset"]
        before = Path(old["mount_dir"]) / "manifest.json"
        old_manifest = before.read_bytes()
        url = self.start(source["id"])
        other = self.start(source["id"])
        self.send(other, part(3))
        self.assertEqual(self.send(url, part(1))["skipped"], 1)
        self.commit(url, status=422)
        for collision in [part(1, reverse=True), part(1, prompt="换词"), part(1, mask_value=12), part(1, False)]:
            self.send(url, collision, 409)
        stage = self.send(url, part(2, False))
        self.assertEqual((stage["base_count"], stage["pair_count"], stage["skipped"]), (1, 2, 1))
        added = self.commit(url)
        self.assertEqual(added["id"], source["id"])
        self.assertEqual(len(self.list_masks()), 1)
        self.export(source, 409)
        second = self.export(added)
        new = second["dataset"]
        self.assertNotEqual(old["id"], new["id"])
        self.assertEqual((new["mask_collection_id"], new["mask_revision"]), (source["id"], 2))
        self.assertEqual(new["display_name"], old["display_name"])
        self.assertEqual(len([d for d in self.list_masks() if d["mask_is_latest"]]), 1)
        self.assertEqual(self.client.post(IMPORTS, json={"dataset_id": old["id"]}).status_code, 422)
        self.commit(other, status=409)
        self.assertEqual(old_manifest, before.read_bytes())
        for dataset in (old, new):
            url0 = f"{MASK}/{dataset['id']}/pairs/p000001/"
            self.assertEqual(self.client.get(url0 + "chosen").content, png(2))
            self.assertEqual(self.client.get(url0 + "mask").content, png(128, "L"))
        self.post_job(status=409, init_checkpoint_id=self.reference["id"], target_nodes=["spark-0"],
                      preference_version_id=second["version_id"])
        old_job = self.post_job(init_checkpoint_id=self.reference["id"], target_nodes=["spark-0"])
        self.assertEqual(old_job["spec"]["preference"]["version_id"], original["version_id"])
        self.exported = second
        self.prepare_cache()
        job = self.post_job(init_checkpoint_id=self.reference["id"])
        self.assertEqual(job["spec"]["preference"]["version_id"], second["version_id"])
        self.assertEqual(job["spec"]["preference"]["mask_count"], 1)
        self.assertEqual(self.client.delete(API + "/datasets/" + old["id"]).status_code, 409)

    def test_other_writer_wins_between_build_and_publish(self):
        first = self.start()
        self.send(first, part(1))
        original = self.commit(first)
        left, right = self.start(original["id"]), self.start(original["id"])
        self.send(left, part(2))
        self.send(right, part(3))
        publish = rl_export_versions.publish

        def interleave(*args, **kwargs):
            self.commit(right)
            return publish(*args, **kwargs)

        with patch.object(rl_export_versions, "publish", interleave):
            self.export(original, 409)
        self.commit(left, status=409)
        self.assertEqual(self.client.get(left).json()["pair_count"], 2)
        self.assertFalse(self.list_masks())
        latest, = self.client.get(RL).json()["items"]
        pairs = self.client.get(f"{RL}/{latest['id']}/pairs").json()["items"]
        self.assertEqual([p["prompt"] for p in pairs], ["样本 1", "样本 3"])
        checked = self.client.post(left + "/recheck").json()
        self.assertEqual((checked["base_count"], checked["pair_count"]), (2, 3))
        self.assertEqual(self.commit(left)["pair_count"], 3)
        self.assertEqual(self.commit(left)["pair_count"], 3)

    def test_offline_splitter_preserves_nested_paths_and_content(self):
        base = self.settings.train_data_root
        base.mkdir(parents=True, exist_ok=True)
        source = base / "输入.zip"
        output = base / "分包"
        rng = random.Random(33)
        rows, files = [], {}
        for i in range(2):
            pair = {"prompt": f"风吹\n树叶 {i}", "chosen": f"正/{i}.png", "rejected": f"负/{i}.png"}
            for side in ("chosen", "rejected"):
                stream = io.BytesIO()
                Image.frombytes("RGB", (384, 384), rng.randbytes(384 * 384 * 3)).save(stream, "PNG")
                files[pair[side]] = stream.getvalue()
            if i == 1:
                pair["mask"] = "掩码.png"
                files[pair["mask"]] = png(96, "L", (384, 384))
            rows.append(pair)
        files["pairs.jsonl"] = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        source.write_bytes(zip_of(files, prefix="原始/"))
        chunks = split(source, output, 1)
        self.assertEqual(len(chunks), 2)
        with self.assertRaises(FileExistsError):
            split(source, output)
        url = self.start()
        for i, path in enumerate(chunks):
            self.assertLessEqual(path.stat().st_size, 1024**2)
            with zipfile.ZipFile(path) as archive:
                row = json.loads(archive.read("pairs.jsonl"))
                self.assertEqual(row["prompt"], rows[i]["prompt"])
                for role in ("chosen", "rejected", "mask"):
                    if role in rows[i]:
                        self.assertEqual(archive.read(row[role]), files[rows[i][role]])
            self.send(url, path.read_bytes(), name=path.name)
        dataset = self.export(self.commit(url))["dataset"]
        self.assertEqual((dataset["sample_count"], dataset["mask_count"]), (4, 1))

    def test_partial_failure_remove_abandon_and_expiry(self):
        url = self.start()
        self.send(url, part(1))
        self.send(url, part(1, prompt="换词"), 409)
        valid = self.send(url, part(2))
        a, b = valid["parts"]
        with patch.object(rl_items, "save_batch", side_effect=OSError()):
            self.commit(url, status=409)
        self.assertFalse(self.list_masks())
        after = self.client.delete(url + "/parts/" + a["id"]).json()
        self.assertEqual(after["parts"], [b])
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertEqual(self.client.get(url).status_code, 404)
        url = self.start()
        self.send(url, part(3))
        folder = self.settings.train_data_root / ".staging" / (rl_imports._PREFIX + url.rsplit("/", 1)[-1])
        os.utime(folder, (0, time.time() - 90000))
        self.assertEqual(self.client.get(url).status_code, 404)
        self.start()
        self.assertFalse(folder.exists())

    def test_incomplete_or_changed_upload_cannot_publish(self):
        self.assertEqual(self.client.post(IMPORTS, json={"collection_id": "d"}).status_code, 422)
        self.assertEqual(self.client.post(IMPORTS, json={"display_name": "  "}).status_code, 422)
        url = self.start()
        payload = part(4)
        self.send(url, payload)
        with patch("server.app.services.mask_dpo_zip.MAX_PAIRS", 1):
            self.send(url, part(5), 413)
        folder = self.settings.train_data_root / ".staging" / (rl_imports._PREFIX + url.rsplit("/", 1)[-1])
        (folder / (hashlib.sha256(payload).hexdigest()+".bin")).write_bytes(b"broken")
        self.commit(url, status=409)
        self.assertFalse(self.list_masks())
        self.assertEqual(self.client.get(url).json()["pair_count"], 1)
        self.assertEqual(self.client.get(RL).json()["items"], [])

    def test_466_pairs_import_page_trash_restore_download_and_export(self):
        def archive(start, stop):
            files, rows = {}, []
            for n in range(start, stop):
                row = {"prompt": f"测试 {n}\n完整提示词"}
                for side, channel in (("chosen", 23), ("rejected", 48)):
                    name = row[side] = f"{side}/{n}.png"
                    files[name] = png((n % 256, n // 256, channel), size=(32, 32))
                if n % 3:
                    name = row["mask"] = f"mask/{n}.png"
                    files[name] = png(128, "L", (32, 32))
                rows.append(json.dumps(row, ensure_ascii=False))
            return zip_of({**files, "pairs.jsonl": "\n".join(rows)}, "离线训练集/")

        url = self.start()
        for start, stop in [(1, 101), (101, 301), (301, 467)]:
            self.send(url, archive(start, stop))
        self.assertEqual(self.client.get(RL).json()["items"], [])
        source = self.commit(url)
        self.assertEqual((source["pair_count"], source["mask_count"]), (466, 311))
        self.assertEqual(self.list_masks(), [])
        self.assertEqual(self.db.execute("SELECT count(*) FROM rl_items").fetchone()[0], 466)
        root = f"{RL}/{source['id']}"
        pairs = root + "/pairs"
        self.assertEqual(len(self.client.get(pairs).json()["items"]), 10)
        self.assertEqual(len(self.client.get(pairs + "?offset=460").json()["items"]), 6)
        target = pairs + "/p000010"
        for _ in range(2):
            deleted = self.client.delete(target).json()
            self.assertEqual((deleted["pair_count"], deleted["trash_count"]), (465, 1))
        self.assertEqual(self.client.get(pairs).json()["items"][-1]["pair_id"], "p000011")
        trash, = self.client.get(pairs + "?deleted=true").json()["items"]
        self.assertEqual(trash["prompt"], "测试 10\n完整提示词")
        self.assertEqual(self.client.get(target + "/mask?thumbnail=true").headers["content-type"], "image/webp")
        self.assertEqual(self.client.get(target + "/chosen").content, png((10, 0, 23), size=(32, 32)))
        self.export(source, 409)
        output = self.export(deleted)
        self.assertEqual((output["dataset"]["sample_count"], output["dataset"]["mask_count"]), (930, 310))
        snapshot = f"{MASK}/{output['dataset']['id']}/pairs"
        self.assertEqual(self.client.get(snapshot).json()["items"][-1]["prompt"], "测试 11\n完整提示词")
        download = self.client.get(root + "/download")
        clone = self.client.post(RL + "/import", data={"display_name": "重新导入"},
                                 files={"file": ("again.zip", download.content)})
        self.assertEqual(clone.json()["pair_count"], 465)
        for _ in range(2):
            self.assertEqual(self.client.post(target + "/restore").json()["pair_count"], 466)
        self.assertEqual(self.client.get(pairs).json()["items"][-1]["pair_id"], "p000010")
        self.assertEqual(self.client.get(snapshot).json()["total"], 465)
        self.assertEqual(self.client.delete(snapshot + "/p000001").status_code, 404)

    def test_new_pair_edit_swap_trash_and_unmasked_training(self):
        source = self.client.post(RL, json={"display_name": "测试", "description": "训练数据"}).json()
        root = f"{RL}/{source['id']}"
        pairs = root + "/pairs"
        self.export(source, 422)
        files = {"chosen": ("a.png", png(3)), "rejected": ("b.png", png(4))}
        self.assertEqual(self.client.post(pairs, data={"prompt": "  "}, files=files).status_code, 422)
        for status in (201, 422):
            r = self.client.post(pairs, data={"prompt": "示例"}, files=files)
            self.assertEqual(r.status_code, status, r.text)
        item = pairs + "/p000001"
        edit = {"swap": True, "prompt": "新词", "revision": 1}
        changed = self.client.patch(item, json=edit).json()
        self.assertEqual(self.client.patch(item, json=edit).status_code, 409)
        self.assertEqual(self.client.get(item + "/chosen").content, png(4))
        self.assertEqual(self.client.get(pairs).json()["items"][0]["prompt"], "新词")
        self.exported = self.export(changed)
        self.assertEqual(self.exported["dataset"]["rl_export_type"], "flow_dpo")
        self.prepare_cache()
        self.client.delete(item).raise_for_status()
        self.client.delete(root).raise_for_status()
        self.assertEqual(self.client.post(item + "/restore").status_code, 409)
        self.assertEqual(self.client.get(pairs).status_code, 409)
        self.assertEqual(self.client.post(root + "/restore").json()["trash_count"], 1)
        self.assertEqual(self.client.post(item + "/restore").json()["pair_count"], 1)
        job = self.post_job(init_checkpoint_id=self.reference["id"], target_nodes=["spark-0"])
        self.assertNotIn("mask_count", job["spec"]["preference"])
        self.assertNotIn("dpo_mask_ratio", job["spec"]["training"])
        from train_agent.master.preference import _version_pairs
        from train_agent.models import TrainJobSpec

        spec = TrainJobSpec.model_validate(self.agent.submit_train_job.call_args.args[0])
        payload, _ = _version_pairs(Path(self.exported["dataset"]["mount_dir"]), spec)
        self.assertEqual(json.loads(payload)["pair_id"], "p000001")
        self.assertNotIn("mask_sha256", json.loads(payload))

    def test_collection_edit_and_filtered_addition_have_consistent_revisions(self):
        uid = self.start()
        self.send(uid, part(8))
        source = self.commit(uid)
        root = f"{RL}/{source['id']}"
        appended = self.start(source["id"])
        self.send(appended, part(9))
        self.send(appended, part(10))
        other = self.start(source["id"])
        self.send(other, part(9))
        self.commit(other)
        self.commit(appended, status=409)
        checked = self.client.post(appended + "/recheck").json()
        self.assertEqual((checked["skipped"], checked["pair_count"]), (1, 3))
        self.assertEqual(self.commit(appended)["pair_count"], 3)
        self.assertEqual(self.commit(appended)["pair_count"], 3)
        pairs = root + "/pairs"
        self.assertEqual([p["prompt"] for p in self.client.get(pairs).json()["items"]], ["样本 8", "样本 9", "样本 10"])
        self.client.delete(pairs + "/p000001").raise_for_status()
        corrected = self.start(source["id"])
        self.send(corrected, part(8, prompt="新词"))
        self.commit(corrected)
        self.assertEqual(self.client.post(pairs + "/p000001/restore").status_code, 409)
        self.assertEqual(self.client.get(pairs + "?deleted=true").json()["total"], 1)
        self.assertEqual(self.client.get(pairs).json()["items"][-1]["pair_id"], "p000004")
        result = self.client.patch(root, json={"display_name": "改名", "description": "说明"}).json()
        self.assertEqual((result["display_name"], result["description"]), ("改名", "说明"))
        self.assertFalse(self.list_masks())

    def test_direct_pair_and_import_reject_invalid_uploads(self):
        source = self.client.post(RL, json={"display_name": "样本"}).json()
        pairs = f"{RL}/{source['id']}/pairs"
        good = {"chosen": ("a.png", png(11)), "rejected": ("b.png", png(12))}
        for extra in ({"mask": ("m.png", png(0, "L"))}, {"extra": ("other.png", png(3))},
                      {"mask": ("m.jpg", png(5, "L"))}, {"chosen": ("a.png", png(12))}):
            r = self.client.post(pairs, data={"prompt": "测试"}, files={**good, **extra})
            self.assertEqual(r.status_code, 422, r.text)
        self.assertEqual(self.client.get(pairs).json()["total"], 0)
        files = [("file", ("a.zip", part(1))), ("file", ("b.zip", part(2)))]
        r = self.client.post(RL + "/import", data={"display_name": "测试"}, files=files)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(len(self.client.get(RL).json()["items"]), 1)
        self.assertFalse(self.list_masks())
