"""ZIP -> training cache -> frozen H3 contract, with an isolated database and no GPU."""

import io
import json
import stat
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from server.app.migrations import run_migrations
from server.tests.test_evaluations import sha
from server.tests.test_preference_training import JOBS, PreferenceTrainingFixture

API = "/api/training"
MASK = API + "/mask-dpo"
RL = API + "/rl-collections"


def png(color, mode="RGB", size=(256, 256), fmt="PNG"):
    stream = io.BytesIO()
    Image.new(mode, size, color).save(stream, format=fmt)
    return stream.getvalue()


def zip_of(files, prefix=""):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, raw in files.items():
            z.writestr(prefix + name if isinstance(name, str) else name, raw)
    return out.getvalue()


class MaskDpoTest(PreferenceTrainingFixture):
    def setUp(self):
        super().setUp()
        self.rows = [
            {"prompt": "风吹树叶\n落下", "chosen": "正/1.png", "rejected": "负/1.jpg", "mask": "m/1.png"},
            {"prompt": "天空", "chosen": "正/2.png", "rejected": "负/2.png"},
        ]
        self.files = {"正/1.png": png(1), "负/1.jpg": png((80, 50, 10), fmt="JPEG"),
                      "正/2.png": png(3), "负/2.png": png(4), "m/1.png": png(128, "L")}

    def upload(self, *, rows=None, prefix="", model="m", raw=None, **changes):
        lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in (self.rows if rows is None else rows))
        if raw is None:
            raw = zip_of({**self.files, "pairs.jsonl": lines, **changes}, prefix)
        result = self.client.post(RL + "/import", data={"display_name": "  手部  "},
                                  files={"file": ("pairs.zip", raw, "application/zip")})
        if result.status_code != 201:
            return result
        self.source = source = result.json()
        return self.client.post(f"{RL}/{source['id']}/export", json={
            "display_name": source["display_name"], "model_id": model, "revision": source["revision"],
        })

    def imported(self):
        response = self.upload(prefix="离线集/")
        self.assertEqual(response.status_code, 201, response.text)
        self.exported = response.json()
        self.ds = self.exported["dataset"]
        self.folder = Path(self.ds["mount_dir"])
        self.version = self.ds["preference_versions"][0]
        self.url = f"{MASK}/{self.ds['id']}/pairs"
        self.masks = self.folder / "versions" / (self.version["id"] + ".masks.tar")

    def test_zip_is_isolated_previewable_and_deletable(self):
        self.imported()
        self.assertEqual((self.ds["display_name"], self.ds["purpose"], self.ds["mask_count"],
                          self.ds["sample_count"]), ("手部", "preference", 1, 4))
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_groups").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_versions").fetchone()[0], 0)
        self.assertIn(self.ds, self.client.get(API + "/datasets").json()["items"])
        self.assertEqual(self.client.get(self.url + "?offset=1&limit=1").json(), {
            "total": 2, "items": [{"pair_id": "p000002", "prompt": "天空", "has_mask": False,
                                   "width": 256, "height": 256}],
        })
        for i, row in enumerate(self.rows, 1):
            for role in ("chosen", "rejected", "mask"):
                response = self.client.get(f"{self.url}/p{i:06d}/{role}")
                if role not in row:
                    self.assertEqual(response.status_code, 404)
                else:
                    self.assertEqual(response.content, self.files[row[role]])
        self.assertEqual(self.client.get(self.url + "/p000000/chosen").status_code, 404)
        self.assertEqual(self.client.get(MASK + "/ds/pairs").status_code, 404)
        self.client.delete(API + "/datasets/" + self.ds["id"]).raise_for_status()
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.db.execute("SELECT count(*) FROM rl_export_versions").fetchone()[0], 0)

    def test_model_is_protected_before_caching(self):
        model = self.repo.local_models.get("m")
        folder = self.settings.train_model_root / "mask-only"
        folder.mkdir()
        self.repo.local_models.create({**model, "id": "mask-only", "mount_dir": str(folder)})
        result = self.upload(model="mask-only")
        result.raise_for_status()
        url = API + "/models/mask-only"
        self.assertEqual(self.client.delete(url).status_code, 409)
        self.assertTrue(folder.is_dir())
        self.client.delete(API + "/datasets/" + result.json()["dataset"]["id"]).raise_for_status()
        self.client.delete(url).raise_for_status()

    def test_mixed_pairs_build_cache_and_validate_training_and_resume(self):
        from train_agent.master.preference import _mask_index, _version_pairs
        from train_agent.models import TrainJobSpec
        from train_agent.plugins.dataset_views import build_diffsynth_sharded_csv_view

        self.imported()
        self.prepare_cache()
        self.post_job(status=409)  # Imported data cannot imply a reference checkpoint.
        self.request["init_checkpoint_id"] = self.reference["id"]
        for invalid in (-0.01, 1.01, True, "0.2", None):
            self.post_job(status=422, training={"objective": "flow_dpo", "dpo_mask_ratio": invalid})
        self.post_job(status=422, preference_version_id=None, training={"dpo_mask_ratio": 1})
        self.post_job(status=409, preference_version_id=None, training={})
        self.agent.submit_train_job.assert_not_called()
        job = self.post_job()
        spec = TrainJobSpec.model_validate(self.agent.submit_train_job.call_args.args[0])
        self.assertEqual(spec.training.dpo_mask_ratio, 0.8)
        self.assertEqual(spec.preference.mask_count, 1)
        self.assertEqual(spec.preference.masks_sha256, sha(self.masks.read_bytes()))
        view = build_diffsynth_sharded_csv_view(self.folder, 1)
        self.assertEqual([r.prompt for r in view.shards[0]], [self.rows[i//2]["prompt"] for i in range(4)])
        payload, _ = _version_pairs(self.folder, spec)
        url = f"{API}/preference/versions/{self.version['id']}/pairs.jsonl"
        self.assertEqual(self.client.get(url).content, payload)
        a, b = map(json.loads, payload.splitlines())
        self.assertNotIn("mask_sha256", b)
        self.assertEqual(a["mask_sha256"], sha(self.files["m/1.png"]))
        self.assertEqual((a["chosen_id"], a["rejected_id"]), ("000001", "000002"))
        self.assertEqual(list(_mask_index(self.masks, payload, 1, spec.preference.masks_sha256)), ["p000001"])
        for ratio in (0, 0.35, 1):
            submitted = self.post_job(training={"objective": "flow_dpo", "dpo_mask_ratio": ratio})
            self.assertEqual(submitted["spec"]["training"]["dpo_mask_ratio"], ratio)
        self.assertEqual(self.client.delete(API + "/datasets/" + self.ds["id"]).status_code, 409)
        self.masks.write_bytes(b"bad")
        self.assertEqual(self.client.get(self.url + "/p000001/mask").status_code, 409)
        self.post_job(status=409)
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=2, latest_resume_state_dir="step_000002")
        self.assertEqual(self.client.post(JOBS + "/" + job["id"] + "/resume", json={}).status_code, 409)
        self.agent.resume_job.assert_not_called()

    def test_bad_packages_never_publish(self):
        link = zipfile.ZipInfo("link.png")
        link.external_attr = stat.S_IFLNK << 16
        rows = self.rows
        cases = [
            {"raw": b"broken"}, {"raw": zip_of({link: b"target"})}, {"model": "missing"},
            {"../a.png": b""}, {"M/1.png": b""}, {"extra.png": png(6)},
            {"pairs.jsonl": '{"prompt":"a","prompt":"b"}'}, {"pairs.jsonl": b"\xff"},
            {"m/1.png": png(1)}, {"m/1.png": png(0, "L")}, {"m/1.png": png(255, "L", (63, 63))},
            {"正/2.png": png(1)}, {"正/2.png": png(3, size=(255, 256))}, {"负/2.png": b"broken"},
            {"负/2.png": png((5, 7, 9, 120), "RGBA")},
            {"rows": [rows[0], {**rows[1], "mask": "missing.png"}]},
            {"rows": [rows[0], {**rows[1], "prompt": "  "}]},
            {"rows": [rows[0], {**rows[1], "rejected": rows[0]["chosen"]}]},
        ]
        for opts in cases:
            with self.subTest(fields=list(opts)):
                res = self.upload(**opts)
                self.assertIn(res.status_code, (400, 422), res.text)
        with patch("server.app.services.mask_dpo_zip.MAX_BYTES", 128):
            self.assertEqual(self.upload().status_code, 413)
        with patch("server.app.services.rl_export_versions.write_archive", side_effect=OSError()):
            self.assertEqual(self.upload().status_code, 409)
        self.assertFalse(list(self.settings.train_data_root.glob("ds_*")))
        self.assertEqual(self.db.execute("SELECT count(*) FROM rl_export_versions").fetchone()[0], 0)

    def test_upgrade_preserves_existing_database(self):
        self.imported()
        # Simulate a v23 database with an existing, previously imported archive.
        v = self.version
        with self.db:
            self.db.execute("DROP TABLE rl_export_versions")
            self.db.execute("DROP TABLE rl_items")
            self.db.execute("DROP TABLE rl_collections")
            self.db.execute("DELETE FROM schema_migration WHERE name >= '0023_mask_dpo_collections'")
            self.db.execute("UPDATE exported_datasets SET filter_rules_json='{}' WHERE id=?", (self.ds["id"],))
            self.db.execute("""
                CREATE TABLE mask_dpo_collections AS
                SELECT :id AS id,:dataset_id AS dataset_id,:group_id AS group_id,:model_id AS model_id,
                       :model_revision_sha256 AS model_revision_sha256,:pair_count AS pair_count,
                       :mask_count AS mask_count,:pairs_sha256 AS pairs_sha256,
                       :archive_sha256 AS archive_sha256,:masks_sha256 AS masks_sha256
            """, v)
        # Missing parents must roll back both the DDL and the migration marker.
        with self.db:
            self.db.execute("UPDATE mask_dpo_collections SET dataset_id='missing'")
        with self.assertRaisesRegex(RuntimeError, "Could not migrate"):
            run_migrations(self.repo.db_path)
        self.assertEqual(self.db.execute("SELECT count(*) FROM mask_dpo_collections").fetchone()[0], 1)
        self.assertFalse(self.db.execute("SELECT name FROM schema_migration WHERE name='0024_rl_collections'").fetchone())
        with self.db:
            self.db.execute("UPDATE mask_dpo_collections SET dataset_id=?", (self.ds["id"],))
        run_migrations(self.repo.db_path)
        run_migrations(self.repo.db_path)
        restored = self.repo.exported_datasets.get(self.ds["id"])
        self.assertIsNone(restored["rl_collection_id"])
        self.assertEqual(restored["preference_versions"][0]["archive_sha256"], v["archive_sha256"])
        self.assertEqual(self.client.get(self.url + "/p000001/chosen").content, self.files["正/1.png"])
        self.assertEqual(self.client.get(RL).json()["items"], [])
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())
        self.prepare_cache()
        self.post_job(init_checkpoint_id=self.reference["id"])
