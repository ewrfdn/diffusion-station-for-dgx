"""Immutable image validation inputs, without a GPU, torch or a running worker."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_train_agent import _make_config
from test_val_cache import FakeTorch
from train_agent.generation_inputs import (
    inputs_dir,
    prepare_round,
    stage_inputs,
    verify_inputs,
)
from train_agent.master.val_cache import publish_manifest
from train_agent.models import PrecacheJobSpec, ValidationPromptItemSpec, ValidationSpec
from train_agent.plugins.backends import val_cache


class ImageValidation(unittest.TestCase):
    def setUp(self):
        self.cfg = _make_config(Path(self.enterContext(tempfile.TemporaryDirectory())).resolve())
        self.root = self.cfg.paths.val_cache_root
        self.config = {
            "model_profile_id": "minimax_h3_image", "encoding_version": "minimax_h3_prompt_v2",
            "text_encoder_precision": "bf16", "model_revision_sha256": "rev", "backend_id": "diffsynth_studio",
            "image_conditioning": {"version": 1, "width": 512, "height": 512, "negative_prompt": None},
        }
        self.files = {hashlib.sha256(b).hexdigest(): b for b in (b"first", b"second")}
        self.fields = {"mode": "reference", "image_sha256s": list(self.files)}
        self.item = {"text": "pattern", "label": "", "index": 0, "seed": 42, **self.fields}
        self.key = self.item["encoding_key"] = val_cache.digest({
            "kind": "val_image_embedding_v1", "text": "pattern", "encoder": self.config, **self.fields,
        })
        self.cache_key = val_cache.manifest_key("set", "m", [self.item], self.config)
        self.cid = "vc2_" + self.cache_key[5:29]
        self.spec = PrecacheJobSpec(
            job_id="precache", feature_cache_id=self.cid, cache_type="val_prompt", backend_id="diffsynth_studio",
            model_profile_id="minimax_h3_image", model_id="m", model_revision_sha256="rev",
            target_nodes=["spark-0"], val_prompt_set_id="set", prompts=[self.item], encoder_config=self.config,
            trainer_image={"id": "img", "image_ref": "test:v1", "expected_digest": "sha256:img"},
            callback_url="http://test.invalid",
        )

    def test_training_routes_image_inputs_without_changing_legacy_payload(self):
        legacy = ValidationSpec(enabled=True, val_cache_id="vc_old")
        self.assertFalse(legacy.uses_rounds)
        self.assertNotIn("image_conditioning", legacy.model_dump())
        binding = {"val_cache_id": self.cid, "width": 512, "height": 512,
                   "image_conditioning": self.config["image_conditioning"]}
        visual = ValidationSpec(**binding)
        self.assertTrue(visual.uses_rounds)
        self.assertFalse(visual.parallel_generation)
        self.assertEqual(ValidationSpec.model_validate_json(visual.model_dump_json()), visual)
        for change in ({"enabled": False}, {"val_cache_id": "vc_old"}, {"height": 256}, {"cfg_scale": 2},
                       {"image_conditioning": {}}, {"image_conditioning": {**binding["image_conditioning"], "extra": 1}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ValidationSpec.model_validate({**binding, **change})

    def test_reject_invalid_input_modes_and_mixed_manifests(self):
        self.assertEqual(self.spec.prompts[0].model_dump(), self.item)
        for change in ({"mode": "edit"}, {"mode": None}, {"image_sha256s": []}, {"image_sha256s": ["../bad"]}):
            with self.assertRaises(ValueError):
                ValidationPromptItemSpec.model_validate({**self.item, **change})
        text = ValidationPromptItemSpec(index=0, text="p", encoding_key="1" * 64).model_dump()
        self.assertNotIn("mode", text)
        self.assertNotIn("image_sha256s", text)
        with self.assertRaises(ValueError):
            PrecacheJobSpec.model_validate({**self.spec.model_dump(), "prompts": [text]})
        with self.assertRaisesRegex(ValueError, "encoding key"):
            val_cache.manifest_key("set", "m", [{**self.item, "image_sha256s": list(reversed(self.files))}], self.config)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            val_cache.check_sampling(self.config["image_conditioning"], 768, 512, 1, "")

    def encode_images(self, spec, reader):
        self.assertEqual(spec["prompts"][0]["image_sha256s"], list(self.files))
        return [dict(self.item, prompt_embeds="visual", text_token_tags=[1, 2])]

    def test_staged_inputs_are_deduplicated_and_verified_at_destination(self):
        directory = self.root / self.cid
        (directory / "inputs").mkdir(parents=True)
        for digest, data in self.files.items():
            (directory / "inputs" / digest).write_bytes(data)
        entry = val_cache.entry_dir(self.root, self.key)
        entry.mkdir(parents=True)
        with patch.dict(sys.modules, {"torch": FakeTorch, "image_prompt_encoder": self}):
            val_cache.encode_missing({**self.spec.model_dump(), "val_cache_dir": str(directory)})
        receipt = json.loads((entry / ".verified").read_bytes())
        publish_manifest(directory, self.spec, self.cache_key, [receipt])
        token = "eval_image:r0"
        info = stage_inputs(self.cfg, token, self.cid, "m")
        inputs = inputs_dir(self.cfg, token) / "cache" / self.cid / "inputs"
        self.assertEqual({p.name: p.read_bytes() for p in inputs.iterdir()}, self.files)
        params = {"positive_prompt": "pattern", "seed": "42", "image_conditioning_version": 1, **self.fields}
        image = {"generated_image_id": "gi_" + "1" * 32, "prompt_index": 0, "retry_count": 0,
                 "params": params, "params_sha256": val_cache.digest(params)}
        plan = {"round_id": "round_a", "run_token": token, "images": [image],
                "val_cache_id": self.cid, "node_id": self.cfg.node_id}
        prepare_round(self.cfg, plan)
        params["image_sha256s"] = list(reversed(self.files))
        image["params_sha256"] = val_cache.digest(params)
        with self.assertRaisesRegex(ValueError, "image validation snapshot"):
            prepare_round(self.cfg, {**plan, "round_id": "round_b"})
        src = inputs / next(iter(self.files))
        src.unlink()
        src.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            verify_inputs(self.cfg, info)

    def test_qwen_negative_condition_is_per_image(self):
        config = {**self.config, "model_profile_id": "qwen_image_21", "encoding_version": "qwen_image_21_prompt_v1"}
        fields = val_cache.prompt_fields("qwen_image_21", config)
        self.assertNotIn("negative_condition", fields)
        config["image_conditioning"]["negative_prompt"] = ""
        self.assertIn("negative_condition", val_cache.prompt_fields("qwen_image_21", config))
        with self.assertRaisesRegex(ValueError, "negative condition"):
            val_cache.check_sampling(config["image_conditioning"], 512, 512, 3, "wrong")
