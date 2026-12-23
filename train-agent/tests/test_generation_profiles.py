"""Exercise the staged prompt and generation protocol without importing H3 or PyTorch."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "docker/common")]

import image_generation
from contract_sdk import sha256_file, write_json_atomic
from train_agent.plugins.backends import eval_runner, val_cache


class TinyContext(image_generation.GenerationContext):
    model_profile_id = "tiny"

    def validate_prompt(self, data):
        if data["tokens"] != [42] or data["mask"] is not None:
            raise ValueError("Invalid tiny prompt")

    def sample_image(self, params, tensors):
        self.validate_prompt(tensors)
        return SimpleNamespace(size=(32, 32), save=lambda path, format: path.write_text(str(params["seed"])))


class TestGenerationProfiles(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pipe = Mock(units=[])
        adapter = eval_runner.EvaluationAdapter("tiny_renderer", "tiny_v1", "tiny.")
        self.loader = Mock(return_value=pipe)
        self.enterContext(patch.dict(eval_runner.ADAPTERS, tiny=adapter))
        self.enterContext(patch.dict(val_cache.PROMPT_FORMATS, tiny=("tokens_v1", ("tokens", "mask"))))
        self.enterContext(patch.dict(sys.modules, {
            "h3_image_generator": None, "diffsynth.pipelines.minimax_h3_image": None, "val_cache": val_cache,
            "val_precache": SimpleNamespace(_encode_prompts_with_diffsynth=lambda s: [
                dict(prompt, tokens=[42], mask=None) for prompt in s["prompts"]
            ]),
            "torch": SimpleNamespace(
                bfloat16="bf16", inference_mode=nullcontext, OutOfMemoryError=MemoryError,
                save=lambda data, f: f.write(json.dumps(data).encode()),
                load=lambda path, **kw: json.loads(path.read_bytes()),
            ),
            "tiny_renderer": SimpleNamespace(GenerationContext=TinyContext, load_pipeline=self.loader,
                                             load_round=image_generation.load_round,
                                             generate_round=image_generation.generate_round),
        }))
        self.encoder = {"model_profile_id": "tiny", "encoding_version": "tokens_v1"}
        key = val_cache.digest({"kind": "val_embedding_v2", "text": "tiny", "encoder": self.encoder})
        prompt = {"index": 0, "seed": 42, "text": "tiny", "label": "test", "encoding_key": key}
        prompts = [prompt, {**prompt, "index": 1, "seed": 100}]
        cache_key = val_cache.manifest_key("set", "model", prompts, self.encoder)
        self.cache = self.workspace / "val-cache" / ("vc2_" + cache_key[5:29])
        folder = val_cache.entry_dir(self.cache.parent, key)
        folder.mkdir(parents=True)
        val_cache.encode_missing({"prompts": [prompt], "val_cache_dir": str(self.cache),
                                  "model_profile_id": "tiny", "encoder_config": self.encoder})
        self.receipt = json.loads((folder / ".verified").read_bytes())
        self.entry = val_cache.verify_entry(self.cache.parent, self.receipt)
        write_json_atomic(self.cache / "manifest.json", {
            "version": 2, "feature_cache_id": self.cache.name, "cache_key": cache_key, "model_id": "model",
            "val_prompt_set_id": "set", "prompts": prompts, "encoder_config": self.encoder, "embeddings": [self.receipt],
        })
        (self.cache / ".verified").write_text(sha256_file(self.cache / "manifest.json"))
        asset = self.workspace / "asset.safetensors"
        asset.write_bytes(b"weights")
        self.spec = {
            "model_id": "model", "model_profile_id": "tiny", "components": {}, "prompts": prompts,
            "lora_sha256": sha256_file(asset), "lora_weight": 0.0, "val_cache_id": self.cache.name,
            "width": 32, "height": 32, "cfg_scale": 2, "inference_steps": 3,
        }

    def run_eval(self):
        write_json_atomic(self.workspace / "output/run_spec.json", self.spec)
        with patch.object(eval_runner.os, "umask"):
            eval_runner.main(self.workspace)

    def test_non_h3_shared_cache_and_independent_evaluation(self):
        rows = val_cache.load_cached_prompts(self.cache, "tiny")
        self.assertEqual([item["seed"] for item in rows], [42, 100])
        self.assertEqual(set(json.loads(self.entry.read_bytes())), {"encoding_key", "tokens", "mask"})
        self.run_eval()
        self.assertEqual((self.workspace / "output/prompt_01.png").read_text(), "100")

    def test_non_h3_round_reads_assigned_condition(self):
        self.spec["generation_round_id"] = "round"
        directory = self.workspace / "generation/rounds/round"
        params = {"seed": "100", "positive_prompt": "tiny", "width": 32, "height": 32,
                  "cfg_scale": 2, "steps": 3, "lora_weight": 0.0}
        gid = "gi_" + "1" * 32
        item = {"generated_image_id": gid, "retry_count": 0, "prompt_index": 1, "params_sha256": val_cache.digest(params)}
        write_json_atomic(directory / "plan.json", {"round_id": "round", "images": [item]})
        target = directory / "input" / gid
        write_json_atomic(target / "params.json", {
            "version": 1, "round_id": "round", **item, "params": params,
            "prompt_cache": {"file": "prompt.pth", "encoding_key": self.receipt["encoding_key"],
                             "sha256": self.receipt["file_sha256"]},
        })
        (target / "prompt.pth").write_bytes(self.entry.read_bytes())
        self.run_eval()
        self.assertEqual((directory / "output" / gid / "image.png").read_text(), "100")

    def test_wrong_model_encoding_and_unknown_dispatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "encoding"):
            val_cache.load_cached_prompts(self.cache, "minimax_h3_image")
        with self.assertRaisesRegex(ValueError, "encoding"):
            val_cache.prompt_fields("tiny", {**self.encoder, "encoding_version": "old"})
        with self.assertRaisesRegex(ValueError, "Legacy"):
            val_cache.load_cached_prompts(self.cache.parent / "vc_legacy", "tiny")
        self.spec["model_profile_id"] = "unregistered"
        with self.assertRaisesRegex(ValueError, "No evaluation implementation"):
            self.run_eval()
        self.loader.assert_not_called()
