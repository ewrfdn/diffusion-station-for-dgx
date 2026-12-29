"""End-to-end import and editing with real files, SQLite and authenticated HTTP."""

import json
import stat
from io import BytesIO
from urllib.parse import quote
from zipfile import ZipFile, ZipInfo

from PIL import Image

from server.app.services.images import managed_root
from server.tests.test_evaluations import LARGE_SEED, EvaluationFixture, item
from server.tests.test_shared_images import png

API = "/api/training/val-prompt-sets"


def case(mode="t2i", images=None, **extra):
    row = {"schema_version": 1, "mode": mode, "prompt_text": "图 1 的圆环", **extra}
    if images is not None:
        row["images"] = images
    return row


def package(files):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, data in files:
            archive.writestr(name, json.dumps(data, ensure_ascii=False) if isinstance(data, dict) else data)
    return output.getvalue()


class ValidationArchiveTest(EvaluationFixture):
    def upload(self, files, **data):
        return self.client.post(API + "/import", data=data, files={
            "file": ("圆环.zip", files if isinstance(files, bytes) else package(files), "application/zip"),
        })

    def download(self, group):
        response = self.client.get(f"{API}/{group['id']}/export")
        self.assertEqual(response.status_code, 200, response.content[:300])
        self.assertIn(quote(group["name"]), response.headers["content-disposition"])
        self.assertEqual(len(response.content), int(response.headers["content-length"]))
        return self.enterContext(ZipFile(BytesIO(response.content)))

    def test_image_round_trip_preview_reuse_and_history(self):
        red, blue = png("red"), png("blue")
        a, b = "images/红.png", "images/b.png"
        files = [
            ("10.json", case("reference", [b, a], seed=str(LARGE_SEED), label="双图", use_trigger=True)),
            ("2.json", case("reference", [a], collection={"name": "原组", "description": "说明"})),
            ("1.json", case("edit", [a])), (a, red), (b, blue), ("images/unused.png", png("green")),
        ]
        result = self.upload(files, preview=True)
        self.assertEqual(result.status_code, 200, result.text)
        preview = result.json()
        self.assertEqual([preview[k] for k in ("item_count", "reference_count", "new_count", "reused_count")],
                         [3, 4, 2, 0])
        self.assertEqual([i["filename"] for i in preview["items"]], ["1.json", "2.json", "10.json"])
        self.assertEqual([i["use_trigger"] for i in preview["items"]], [False, False, True])
        self.assertEqual(preview["unused_images"], ["images/unused.png"])
        self.assertFalse(self.db.execute("SELECT id FROM images").fetchone())
        response = self.upload(files)
        self.assertEqual(response.status_code, 201, response.text)
        group = response.json()
        self.assertEqual(group["kind"], "image")
        self.assertEqual(group["name"], "原组")
        self.assertEqual(self.upload(files).status_code, 409)
        self.assertTrue(self.upload(files, preview=True).json()["name_conflict"])
        rows = group["items"]
        self.assertEqual([i["mode"] for i in rows], ["edit", "reference", "reference"])
        self.assertEqual(rows[2]["seed_text"], str(LARGE_SEED))
        self.assertEqual(rows[0]["images"][0]["image_id"], rows[2]["images"][1]["image_id"])
        url = f"/api/images/{rows[2]['id']}/inputs/0?type=validation"
        self.assertEqual(self.client.get(url).content, blue)
        self.assertEqual(self.client.get(url + "&variant=thumbnail").headers["content-type"], "image/webp")
        archive = self.download(group)
        self.assertEqual(archive.namelist(), ["0001.json", "0002.json", "0003.json", a, b])
        self.assertEqual(archive.read(a), red)
        self.assertEqual(json.loads(archive.read("0001.json"))["collection"]["description"], "说明")
        self.assertEqual(json.loads(archive.read("0003.json")), files[0][1])
        copy = self.upload(archive.fp.getvalue(), name="副本")
        self.assertEqual(copy.status_code, 201, copy.text)
        self.assertEqual([i["use_trigger"] for i in copy.json()["items"]], [False, False, True])
        self.assertEqual(self.upload(files, preview=True).json()["reused_count"], 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM images").fetchone()[0], 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM val_prompt_item_images").fetchone()[0], 8)
        self.assertEqual(self.client.delete(f"{API}/{group['id']}").status_code, 200)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.download(copy.json()).read(b), blue)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.agent.submit_precache_job.assert_not_called()

    def test_text_prompt_ratio_round_trip(self):
        response = self.upload([("1.json", case(aspect_ratio="9:16")), ("2.json", case())], name="比例")
        self.assertEqual(response.status_code, 201, response.text)
        group = response.json()
        self.assertEqual([row["aspect_ratio"] for row in group["items"]], ["9:16", "auto"])
        archive = self.download(group)
        self.assertEqual(json.loads(archive.read("0001.json"))["aspect_ratio"], "9:16")
        self.assertNotIn("aspect_ratio", json.loads(archive.read("0002.json")))
        self.assertEqual(self.upload([("1.json", case(aspect_ratio="0:1"))]).status_code, 422)

    def test_text_only_has_no_directory_and_no_manifest(self):
        archive = self.download(self.repo.val_prompt_sets.get(self.sid))
        self.assertEqual(archive.namelist(), ["0001.json", "0002.json"])
        self.assertEqual(json.loads(archive.read("0001.json")), {
            "schema_version": 1, "mode": "t2i", "collection": {"name": "A", "description": ""},
            **item(seed=str(LARGE_SEED)), "use_trigger": False,
        })
        response = self.upload([("唯一.json", case())])
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["name"], "圆环")
        self.assertEqual(response.json()["items"][0]["seed_text"], "42")
        self.assertIs(response.json()["items"][0]["use_trigger"], False)
        active = self.upload([("1.json", case(use_trigger=True))], name="纯净集").json()
        exported = json.loads(self.download(active).read("0001.json"))
        self.assertIs(exported["use_trigger"], True)
        self.assertEqual(exported["prompt_text"], "图 1 的圆环")
        self.assertNotIn("trigger_word", exported)
        self.assertEqual(self.upload(archive.fp.getvalue(), name="B").json()["items"][0]["seed_text"], str(LARGE_SEED))

    def test_archive_accepts_4096_ordered_prompts_and_rejects_one_more(self):
        rows = [(f"{i}.json", case(prompt_text=f"场景 {i}")) for i in range(4096)]
        too_many = self.upload([*rows, ("4096.json", case())])
        self.assertEqual(too_many.status_code, 422)
        response = self.upload(rows[::-1])
        self.assertEqual(response.status_code, 201, response.text[:200])
        group = response.json()
        self.assertEqual(len(group["items"]), 4096)
        self.assertEqual(group["items"][-1]["prompt_text"], "场景 4095")
        archive = self.download(group)
        self.assertEqual(json.loads(archive.read("4096.json"))["prompt_text"], "场景 4095")

    def test_large_stored_png_roundtrip_and_same_bytes_under_distinct_names(self):
        # A single stored file can exceed the 8 MiB central directory limit.
        content = BytesIO()
        Image.new("RGBA", (1536, 1536), (1, 23, 45, 67)).save(content, "PNG", compress_level=0)
        a, b = "images/one.png", "images/two.png"
        files = [("1.json", case("reference", [a, b])), (a, content.getvalue()), (b, content.getvalue())]
        response = self.upload(files)
        self.assertEqual(response.status_code, 201, response.text)
        archive = self.download(response.json())
        self.assertEqual(archive.namelist(), ["0001.json", a])
        self.assertEqual(json.loads(archive.read("0001.json"))["images"], [a, a])
        self.assertEqual(archive.read(a), content.getvalue())

    def test_invalid_files_are_atomic(self):
        a = "images/a.png"
        valid = ("1.json", case("edit", [a]))
        link = ZipInfo(a)
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        data = png("blue")
        for files in (
            b"broken", [], [("1.json", case()), ("images/", b"")],
            [valid], [valid, (a, data), ("2.json", case())],
            [valid, (a, data), ("images/A.png", data)], [valid, (a, b"broken")], [valid, (link, data)],
            [valid, (a, data), ("../bad.json", case())], [("a.json", '{"mode":"edit","mode":"t2i"}')],
            [("a.json", case(collection={"name": "A"})), ("b.json", case(collection={"name": "B"}))],
            [("a.json", case("edit", [a, a])), (a, data)], [("a.json", case("reference", []))],
            [("a.json", case("reference", ["https://example.invalid/a.png"]))],
            [("a.json", case(seed=42))], [("a.json", case(seed=str(2**63)))], [("a.json", case(seed="01"))],
            [("a.json", case(images=[]))], [("a.json", case(schema_version=True))],
            [("a.json", case(prompt_text=" "))], [("a.json", case(unknown=True))],
            [("a.json", case(use_trigger=1))], [("a.json", case(use_trigger="false"))],
            [("a.json", case("edit", ["images/a.jpg"])), ("images/a.jpg", data)],
        ):
            response = self.upload(files)
            self.assertIn(response.status_code, (400, 422), response.text)
        self.assertFalse(self.db.execute("SELECT id FROM images").fetchone())
        self.assertEqual(len(self.repo.val_prompt_sets.list()), 1)
        self.assertFalse(list(managed_root(self.settings.db_path).rglob("*.png")))

    def test_save_as_reuses_only_pinned_images_and_keeps_original_unchanged(self):
        a = "images/a.png"
        original = self.upload([("1.json", case("edit", [a], prompt_text="旧词，换色")), (a, png("red"))]).json()
        other = self.upload([("1.json", case("edit", [a])), (a, png("blue"))], name="其他").json()
        item = original["items"][0]
        pin = {"image_id": item["images"][0]["image_id"]}
        row = {"mode": "edit", "prompt_text": "换色", "use_trigger": True, "images": [pin]}
        body = {"name": "通用", "source_set_id": original["id"], "source_revision": original["revision"],
                "items": [row]}
        for change, status in (
            ({"source_revision": "0" * 64}, 409),
            ({"source_set_id": None}, 422),
            ({"items": [{**row, "id": item["id"]}]}, 422),
            ({"items": [{**row, "images": [{"image_id": other["items"][0]["images"][0]["image_id"]}]}]}, 422),
        ):
            response = self.client.post(API + "/image", data={"data": json.dumps({**body, **change})})
            self.assertEqual(response.status_code, status, response.text)
        response = self.client.post(API + "/image", data={"data": json.dumps(body)})
        self.assertEqual(response.status_code, 201, response.text)
        copied = response.json()["items"][0]
        self.assertIs(copied["use_trigger"], True)
        self.assertEqual(copied["prompt_text"], "换色")
        self.assertNotEqual(copied["id"], item["id"])
        self.assertEqual(copied["images"], item["images"])
        groups = self.client.get(API).json()["items"]
        self.assertEqual(next(g for g in groups if g["id"] == original["id"]), original)

    def test_image_editor_accepts_full_collection_with_large_metadata(self):
        row = {"mode": "edit", "prompt_text": "落日和海面" * 20, "images": [{"upload": 0}]}
        data = json.dumps({"name": "大集合", "items": [row] * 4096}, ensure_ascii=False)
        self.assertGreater(len(data.encode()), 1024**2)
        files = {"files": ("sea.png", png("blue"))}
        response = self.client.post(API + "/image", data={"data": data}, files=files)
        self.assertEqual(response.status_code, 201, response.text[:200])
        items = response.json()["items"]
        self.assertEqual(len({r["id"] for r in items}), 4096)
        self.assertEqual(items[-1]["images"], items[0]["images"])
        self.assertEqual(items[-1]["prompt_text"], row["prompt_text"])

    def test_editor_reorder_revision_names_and_rollback(self):
        rows = [
            {"mode": "edit", "prompt_text": "换色", "images": [{"upload": 0}], "use_trigger": True},
            {"mode": "reference", "prompt_text": "两图", "images": [{"upload": 0}, {"upload": 1}]},
        ]
        files = [("files", ("x.png", png("red"))), ("files", ("X.png", png("blue")))]
        response = self.client.post(API + "/image", data={"data": json.dumps({"name": "图", "items": rows})}, files=files)
        self.assertEqual(response.status_code, 201, response.text)
        group = response.json()
        self.assertIs(group["items"][0]["use_trigger"], True)
        rows[0].pop("use_trigger")  # A legacy editor resaves both rows by ID.
        archive = self.download(group)
        self.assertEqual(archive.namelist()[-2:], ["images/x.png", "images/X-2.png"])
        self.assertEqual(archive.read("images/X-2.png"), png("blue"))
        url = f"{API}/{group['id']}"
        self.assertEqual(self.client.put(url, json={"name": "图", "items": [item()]}).status_code, 409)
        self.assertEqual(self.client.patch(url + "/items", json={"items": [item()]}).status_code, 422)
        for row, original in zip(rows, group["items"]):
            row.update(id=original["id"], images=[{"image_id": r["image_id"]} for r in reversed(original["images"])])
        data = {"name": "图", "revision": group["revision"], "items": rows[::-1]}
        body = {"data": json.dumps(data)}
        result = self.client.put(url + "/image", data=body)
        self.assertEqual(result.status_code, 200, result.text)
        updated = result.json()
        self.assertEqual([r["use_trigger"] for r in updated["items"]], [False, True])
        self.assertEqual([r["id"] for r in updated["items"]], [r["id"] for r in rows[::-1]])
        self.assertEqual(updated["items"][0]["images"][0]["original_name"], "X.png")
        self.assertEqual(self.client.put(url + "/image", data=body).status_code, 409)
        data.update(revision=updated["revision"])
        data["items"][0]["images"] = [{"upload": 0}, {"image_id": 999999}]
        bad = self.client.put(url + "/image", data={"data": json.dumps(data)}, files={"files": ("z.png", png("green"))})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(len(list(managed_root(self.settings.db_path).rglob("*.png"))), 2)
        self.assertEqual(self.download(updated).read("images/X.png"), png("blue"))
        for file in managed_root(self.settings.db_path).rglob("*.png"):
            file.write_bytes(png("pink"))
        self.assertEqual(self.client.get(url + "/export").status_code, 409)
