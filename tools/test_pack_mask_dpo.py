import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from server.app.services.mask_dpo_zip import open_pairs, read_image
from tools.pack_mask_dpo import pack


class PackMaskDpoTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "selected.zip"
        self.report = self.root / "defingerprint/report.json"
        self.sources, self.rows = [], []
        for n, tier in [(14, "B"), (2, "A")]:
            cid = f"pc_{n:032x}"
            orig = self.root / "originals" / f"{cid}.png"
            clean = self.report.parent / "clean" / orig.name
            mask = self.report.parent / "mask_gray" / orig.name
            for path in (orig, clean, mask):
                path.parent.mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (32, 32), (n, 0, 0)).save(orig)
            Image.new("RGB", (32, 32), (0, 0, n)).save(clean)
            Image.new("L", (32, 32), 180).save(mask)
            self.sources.append({
                "candidate_id": cid, "source_candidate_id": cid, "prompt_number": n, "status": "repaired",
                "original_path": f"originals/{orig.name}", "file_sha256": hashlib.sha256(orig.read_bytes()).hexdigest(),
                "prompt_text": f"style，完整提示词 {n}", "width": 32, "height": 32,
            })
            self.rows.append({
                "n": n, "id": cid, "orig": f"../originals/{orig.name}", "tier": tier,
                "clean": f"clean/{orig.name}", "mask_gray": f"mask_gray/{orig.name}",
                "mask": {"mask_frac": 1.0},
                "clean_sha256": hashlib.sha256(clean.read_bytes()).hexdigest(),
            })
        self.save()

    def save(self):
        (self.root / "manifest.json").write_text(json.dumps({"items": self.sources}), encoding="utf-8")
        self.report.write_text(json.dumps({"items": self.rows}), encoding="utf-8")

    def test_roundtrip_preserves_directions_and_final_prompt(self):
        self.assertEqual(pack(self.root, self.out, numbers=[2, 14]), 2)
        with self.out.open("rb") as stream, open_pairs(stream, self.out.name) as (archive, pairs):
            seen = set()
            for pair, row in zip(pairs, reversed(self.rows), strict=True):
                self.assertEqual(pair["prompt"], f"style，完整提示词 {row['n']}")
                for role, key in (("chosen", "clean"), ("rejected", "orig"), ("mask", "mask_gray")):
                    raw, _ = read_image(archive, pair, role, seen)
                    self.assertEqual(raw, (self.report.parent / row[key]).read_bytes())

    def test_tier_strict_override_and_exclusive_output(self):
        override = self.root / "mask_train"
        override.mkdir()
        with self.assertRaises(FileNotFoundError):
            pack(self.root, self.out, tier="A", mask_dir=override)
        path = override / f"{self.rows[1]['id']}.png"
        Image.new("L", (32, 32), 76).save(path)
        self.assertEqual(pack(self.root, self.out, tier="A", mask_dir=override), 1)
        with self.out.open("rb") as stream, open_pairs(stream, self.out.name) as (archive, pairs):
            self.assertEqual(archive.read(pairs[0]["mask"]), path.read_bytes())
        before = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            pack(self.root, self.out, tier="B")
        self.assertEqual(before, self.out.read_bytes())

    def test_bad_selection_or_wrong_file_leaves_no_archive(self):
        for numbers in ([], [2, 2], [15]):
            with self.assertRaises(ValueError):
                pack(self.root, self.out, numbers=numbers)
        for field, invalid in (("n", 1), ("clean", "../repaired/wrong.png"), ("mask_gray", "masks/view.webp"),
                               ("mask", {"mask_frac": 0.2}), ("clean_sha256", "broken")):
            with self.subTest(field=field):
                old = self.rows[0][field]
                self.rows[0][field] = invalid
                self.save()
                with self.assertRaises(ValueError):
                    pack(self.root, self.out, tier="B")
                self.rows[0][field] = old
                self.assertFalse(self.out.exists())

    def test_corrupt_input_and_invalid_masks(self):
        row = self.rows[0]
        path = self.report.parent / row["mask_gray"]
        for bad in (Image.new("L", (16, 32), 128), Image.new("L", (32, 32)), Image.new("RGB", (32, 32))):
            bad.save(path)
            with self.assertRaises(ValueError):
                pack(self.root, self.out, numbers=[2, 14])
            self.assertFalse(self.out.exists())
        (self.report.parent / row["orig"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pack(self.root, self.out, numbers=[14])
        self.assertFalse(self.out.exists())
