"""Small CPU fixtures for the cache-only DiffSynth adapter. No model downloads."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DOCKER = Path(__file__).resolve().parents[1] / "docker"
sys.path[:0] = [str(DOCKER / part) for part in ("common", "diffsynth")]

import entrypoint
import val_precache
from model_adapter import get_model_adapter
from qwen_image_21 import (
    FEATURE_VERSION,
    QwenImage21Cache,
    validate_features,
    validate_prompt,
)

HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("torch", "PIL", "diffsynth"))


class QwenCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.spec = {
            "model_id": "q", "model_profile_id": "qwen_image_21", "world_size": 2, "node_rank": 0,
            "components": {"text_encoder_subpath": "text_encoder", "vae_subpath": "vae"},
            "feature_version": FEATURE_VERSION, "cache_root_dir": str(self.root),
            "resolution_profile": {"mode": "max_pixels", "max_pixels": 1048576, "align_multiple": 32},
            "dataset_base_path": str(self.root), "dataset_metadata_path": str(self.root / "input.csv"),
            "encode_empty_prompt": True, "output_shard_dir": str(self.root / "shard_0"),
        }

    def test_no_training_precision_or_wrong_format_fallback(self):
        for change in ({"text_encoder_precision": "fp8"}, {"feature_version": "old"},
                       {"encoder_config": {"encoding_version": "minimax_h3_prompt_v2"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                get_model_adapter({**self.spec, **change})
        with self.assertRaisesRegex(TypeError, "cache-only"):
            entrypoint._run_train_dit(self.spec, self.root / "job.json", self.root)
        self.assertFalse(any(self.root.iterdir()))

    @unittest.skipUnless(HAS_RUNTIME, "requires DiffSynth and torch")
    def test_only_encoder_weights_loaded_and_prompt_preserves_empty_mask(self):
        import torch
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline

        for name in ("processor", "text_encoder"):
            (self.root / name).mkdir()
        for name in ("model-2.safetensors", "model-1.safetensors"):
            (self.root / "text_encoder" / name).touch()
        adapter = get_model_adapter(self.spec)
        with patch.object(QwenImage21Pipeline, "from_pretrained") as load:
            adapter._load(self.root, with_vae=False)
            configs = load.call_args.kwargs["model_configs"]
            self.assertEqual(len(configs), 1)
            self.assertEqual([Path(p).name for p in configs[0].path], ["model-1.safetensors", "model-2.safetensors"])
            self.assertEqual(str(load.call_args.kwargs["processor_config"].path), str(self.root / "processor"))
        with self.assertRaises(FileNotFoundError):
            adapter._load(self.root, with_vae=True)
        item = {"prompt_embeds": torch.ones(1, 4, 4096, dtype=torch.bfloat16),
                "prompt_embeds_mask": None, "edit_image_pad_mask": torch.zeros(1, 4, dtype=torch.bool)}
        validate_prompt(item)
        for change in ({"prompt_embeds_mask": torch.ones(1, 2, dtype=torch.long)},
                       {"edit_image_pad_mask": torch.ones(1, 4, dtype=torch.bool)},
                       {"prompt_embeds": torch.full_like(item["prompt_embeds"], float("nan"))}):
            with self.assertRaises(ValueError):
                validate_prompt({**item, **change})

    @unittest.skipUnless(HAS_RUNTIME, "requires DiffSynth and torch")
    def test_1080p_dynamic_aligns_both_orientations_and_keeps_smaller_images(self):
        from PIL import Image
        from qwen_image_21 import _image_reader

        path = DOCKER.parent / "src/train_agent/plugins/models/qwen_image_21.toml"
        presets = tomllib.loads(path.read_text(encoding="utf-8"))["resolution_presets"]
        reader = _image_reader(self.root, next(p for p in presets if p["name"] == "1080p_ar"))
        for size, expected in (
            ((1920, 1080), (1920, 1056)), ((1080, 1920), (1056, 1920)),
            ((3840, 2160), (1920, 1056)), ((1024, 768), (1024, 768)),
        ):
            with self.subTest(size=size):
                Image.new("RGB", size).save(self.root / "sample.png")
                self.assertEqual(reader("sample.png").size, expected)

    @unittest.skipUnless(HAS_RUNTIME, "requires DiffSynth and torch")
    def test_shard_and_prompts_use_same_text_and_keep_alpha(self):
        import torch
        from PIL import Image

        alpha = []
        loaded = []
        text = "山间,blue\n河水"

        def load(adapter, root, *, with_vae):
            loaded.append(with_vae)

            def encode(image):
                alpha.append(image.getpixel((0, 0))[3])
                return torch.ones(1, 64, image.height // 16, image.width // 16, dtype=torch.bfloat16)

            def prompt(pipe, prompt, edit_image):
                length = len(prompt) + 1
                return {"prompt_embeds": torch.ones(1, length, 4096, dtype=torch.bfloat16),
                            "prompt_embeds_mask": None, "edit_image_pad_mask": torch.zeros(1, length, dtype=torch.bool)}

            adapter.pipe = SimpleNamespace(scheduler=SimpleNamespace(training=True), load_models_to_device=lambda _: None,
                                           vae=SimpleNamespace(encode=encode), preprocess_image=lambda x: x)
            adapter.embedder = SimpleNamespace(process=prompt)

        with (self.root / "input.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "prompt", "sample_id"])
            for n, (mode, color) in enumerate((("RGB", (20, 60, 80)), ("RGBA", (20, 60, 80, 93)))):
                Image.new(mode, (385, 291), color).save(self.root / f"{n}.png")
                writer.writerow([f"{n}.png", text, n])

        with (patch.object(QwenImage21Cache, "_load", load),
              patch.dict(sys.modules, {"diffsynth_h3_train": None, "h3_image_generator": None})):
            self.assertEqual(entrypoint._run_precache_train(self.spec, self.root / "job.json", self.root), 0)
            rows = val_precache._encode_prompts_with_diffsynth({
                **self.spec, "prompts": [{"index": 3, "seed": 0, "text": text}, {"index": 7, "text": ""}],
            })
        self.assertEqual(loaded, [True, False])
        self.assertEqual(alpha, [255, 93])
        self.assertEqual(rows[0]["seed"], 0)
        for n in range(2):
            sample = torch.load(self.root / f"shard_0/0/{n}.pth", weights_only=True)
            validate_features(sample)
            self.assertEqual(sample[0]["input_latents"].shape, (1, 64, 18, 24))
            self.assertTrue(torch.equal(rows[0]["prompt_embeds"], sample[1]["prompt_embeds"]))
            with self.assertRaisesRegex(ValueError, "latents"):
                validate_features(({**sample[0], "input_latents": torch.zeros(1, 24, 18, 24)}, *sample[1:]))
        empty, = torch.load(self.root / "empty_prompt_embed.pt", weights_only=True)
        self.assertTrue(torch.equal(empty["prompt_embeds"], rows[1]["prompt_embeds"]))
        cfg = json.loads((self.root / "effective_config.json").read_text())
        self.assertEqual(cfg["feature_version"], FEATURE_VERSION)
