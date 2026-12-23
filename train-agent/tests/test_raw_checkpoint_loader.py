"""Exercise the staged H3 evaluation loader without requiring a GPU or a live Agent."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
# The Master stages this script by itself. It must import without the agent package.
module_spec = spec_from_file_location(
    "staged_eval_runner", ROOT / "src/train_agent/plugins/backends/eval_runner.py"
)
runner = module_from_spec(module_spec)
module_spec.loader.exec_module(runner)

CHECKPOINT = {"job_id": "train_saved", "step": 25, "rank": 2, "alpha": 3.0}
METADATA = {
    "lora_rank": "2",
    "lora_alpha": "3",
    "model_profile_id": "minimax_h3_image",
    "format_version": "diffsynth_h3_v1",
    "master_weight_dtype": "float32",
}


class Scalar(float):
    """Numeric hook double for host installations without the container's ML dependencies."""

    dtype = "bf16"

    def __new__(cls, value, shape=()):
        obj = super().__new__(cls, value)
        obj.shape = shape
        obj.ndim = len(shape)
        return obj

    def is_floating_point(self):
        return True

    def to(self, _):
        return self

    def __mul__(self, other):
        return Scalar(float(self) * other)


class Linear:
    weight = object()
    in_features = out_features = 1

    def __init__(self):
        self.register_forward_hook = Mock()


def pair(name, suffix=".default.weight"):
    return {name + ".lora_A" + suffix: Scalar(3, (2, 1)), name + ".lora_B" + suffix: Scalar(4, (1, 2))}


class RawCheckpointLoaderTest(unittest.TestCase):
    def setUp(self):
        self.layer = Linear()
        self.dit = SimpleNamespace(named_modules=lambda: [("block", self.layer), ("other", Linear())])
        self.metadata = METADATA.copy()
        self.tensors = pair("block")
        file = SimpleNamespace(
            keys=lambda: list(self.tensors),
            get_tensor=lambda key: self.tensors[key],
            metadata=lambda: self.metadata,
        )
        self.open = Mock(return_value=nullcontext(file))
        modules = {
            "torch": SimpleNamespace(nn=SimpleNamespace(Linear=Linear)),
            "torch.nn.functional": SimpleNamespace(linear=lambda x, w: Scalar(x * w)),
            "safetensors": SimpleNamespace(safe_open=self.open),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def attach(self, **overrides):
        runner.attach_checkpoint_lora(self.dit, Path("asset.safetensors"), 0.5, {**CHECKPOINT, **overrides})

    def test_zero_strength_does_not_open_or_attach_weights(self):
        runner.attach_checkpoint_lora(self.dit, Path("missing"), 0, CHECKPOINT)
        runner.attach_published_lora(self.dit, Path("missing"), 0)
        self.open.assert_not_called()
        self.layer.register_forward_hook.assert_not_called()

    def test_trainer_and_wrapped_peft_names_scale_the_same_delta(self):
        for prefix in ("", "pipe.dit.", "base_model.model.", "module.transformer.", "base_model.model.dit."):
            for suffix in (".default.weight", ".weight"):
                with self.subTest(prefix=prefix, suffix=suffix):
                    self.tensors = pair(prefix + "block", suffix)
                    self.layer.register_forward_hook.reset_mock()
                    self.attach()
                    self.layer.register_forward_hook.assert_called_once()
                    hook = self.layer.register_forward_hook.call_args.args[0]
                    self.assertEqual(hook(self.layer, (Scalar(2),), Scalar(1)), 1 + 2 * 3 * 4 * 0.5 * 3 / 2)

    def test_unknown_unpaired_or_ambiguous_tensors_do_not_install_partial_hooks(self):
        for tensors in (
            {},
            {"block.lora_A.default.weight": Scalar(3, (2, 1))},
            {"block.lora_A.weight": Scalar(3, (2, 1)), "block.lora_B.default.weight": Scalar(4, (1, 2))},
            {**pair("block"), **pair("unknown")},
            {**pair("block"), **pair("dit.block")},
            {**pair("block"), "block.alpha": Scalar(3)},
            pair("block", ".untrained.weight"),
            {**pair("block"), **pair("other"), "other.lora_B.default.weight": Scalar(4, (2, 2))},
            {**pair("block"), "block.lora_A.default.weight": Scalar(3, (1, 1))},
            {**pair("block"), "block.lora_B.default.weight": Scalar(4, (1, 2, 1))},
        ):
            with self.subTest(keys=list(tensors)):
                self.tensors = tensors
                with self.assertRaises(ValueError):
                    self.attach()
                self.layer.register_forward_hook.assert_not_called()

    def test_reject_rank_alpha_and_metadata_disagreements(self):
        for change in ({"rank": True}, {"rank": 0}, {"alpha": -1}, {"alpha": float("nan")}, {"alpha": 2.0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.attach(**change)
        for metadata in (
            {},
            {**METADATA, "lora_rank": "1"},
            {**METADATA, "lora_alpha": "nan"},
            {**METADATA, "model_profile_id": "other"},
            {**METADATA, "format_version": "unknown"},
            {**METADATA, "comfyui_converted": "true"},
        ):
            self.metadata = metadata
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                self.attach()
        self.layer.register_forward_hook.assert_not_called()

    def test_published_weights_must_match_the_selected_profile(self):
        for field in ("model_profile_id", "format_version"):
            self.metadata = {**METADATA, field: "other", "comfyui_converted": "true"}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "profile or format"):
                runner.attach_published_lora(self.dit, Path("asset.safetensors"), 0.5)
        self.layer.register_forward_hook.assert_not_called()

    def test_non_legacy_profile_needs_explicit_format_without_h3_registered(self):
        adapter = runner.EvaluationAdapter("tiny_renderer", "tiny_v1", "tiny.")
        with patch.dict(runner.ADAPTERS, {"tiny": adapter}, clear=True):
            self.metadata["model_profile_id"] = "tiny"
            self.metadata.pop("format_version")
            path = Path("asset.safetensors")
            with self.assertRaisesRegex(ValueError, "profile or format"):
                runner.attach_checkpoint_lora(self.dit, path, 0.5, CHECKPOINT, profile_id="tiny")
            self.layer.register_forward_hook.assert_not_called()
            self.metadata["format_version"] = "tiny_v1"
            runner.attach_checkpoint_lora(self.dit, path, 0.5, CHECKPOINT, profile_id="tiny")
            self.layer.register_forward_hook.assert_called_once()


class StagedEntryPointTest(unittest.TestCase):
    def test_ordinary_and_batch_use_the_same_read_only_checkpoint_loader(self):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        asset = workspace / "asset.safetensors"
        asset.write_bytes(b"training checkpoint")
        output = workspace / "output"
        output.mkdir()
        spec = {
            "checkpoint": CHECKPOINT,
            "job_id": "eval_example",
            "model_id": "h3",
            "prompts": [],
            "lora_weight": 0.75,
            "lora_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
            "components": {"dit_subpath": "dit", "pdd_fused_heads_subpath": "pdd", "vae_subpath": "vae"},
            "val_cache_id": "vc2_test",
            "width": 512,
            "height": 512,
            "cfg_scale": 1.0,
            "inference_steps": 6,
        }
        pipe = Mock()
        plan = Mock(images=[{}])
        modules = {
            "torch": SimpleNamespace(bfloat16="bf16", inference_mode=nullcontext),
            "contract_sdk": SimpleNamespace(
                sha256_file=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            ),
            "h3_image_generator": SimpleNamespace(
                load_pipeline=Mock(return_value=pipe), GenerationContext=Mock(),
                load_round=Mock(return_value=plan), generate_round=Mock(),
            ),
            "val_cache": SimpleNamespace(load_cached_prompts=Mock(return_value=[])),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(runner.os, "umask"),
            patch.object(runner, "attach_checkpoint_lora") as native,
            patch.object(runner, "attach_published_lora") as published,
            patch.object(runner, "render_batch"),
        ):
            for options in ({}, {"type": "batch", "generation_round_id": "gr_test", "images_per_prompt": 2}):
                (output / "run_spec.json").write_text(json.dumps({**spec, **options}), encoding="utf-8")
                runner.main(workspace)
                native.assert_called_once_with(pipe.dit, asset, 0.75, CHECKPOINT, profile_id="minimax_h3_image")
                native.reset_mock()
                published.assert_not_called()
            spec.pop("checkpoint")
            (output / "run_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            runner.main(workspace)
            published.assert_called_once_with(pipe.dit, asset, 0.75, profile_id="minimax_h3_image")
            native.assert_not_called()

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires PyTorch and safetensors")
    def test_actual_trainer_save_and_published_weights_match_on_cpu(self):
        import torch
        from safetensors.torch import save_file

        with patch.object(
            sys, "path", [str(ROOT / "docker/common"), str(ROOT / "docker/diffsynth"), *sys.path]
        ):
            from diffsynth_h3_train import _save_lora_safetensors

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        raw, published = folder / "step_000025.safetensors", folder / "published.safetensors"
        down = torch.tensor([[1.0, 2.0, -1.0], [3.0, 0.0, 1.0]])
        up = torch.tensor([[2.0, 1.0], [-1.0, 3.0]])
        trained = torch.nn.Module()
        trained.block = torch.nn.Module()
        for key, matrix in (("lora_A", down), ("lora_B", up)):
            adapter = torch.nn.Linear(matrix.shape[1], matrix.shape[0], bias=False)
            adapter.weight = torch.nn.Parameter(matrix.clone())
            setattr(trained.block, key, torch.nn.ModuleDict({"default": adapter}))
        train_spec = {"model_profile_id": "minimax_h3_image", "lora": {"rank": 2, "alpha": 3.0}}
        _save_lora_safetensors(trained, raw, train_spec, dtype=torch.bfloat16)
        save_file(
            {
                "diffusion_model.block.lora_down.weight": down,
                "diffusion_model.block.lora_up.weight": up,
                "diffusion_model.block.alpha": torch.tensor(3.0),
            },
            str(published),
        )
        originals = {file.name: file.read_bytes() for file in folder.iterdir()}
        model = torch.nn.Module()
        model.block = torch.nn.Linear(3, 2)
        other = torch.nn.Module()
        other.block = torch.nn.Linear(3, 2)
        other.load_state_dict(model.state_dict())
        base = model.block.weight.detach().clone()
        x = torch.tensor([[[2.0, 1.0, -1.0], [0.0, -2.0, 1.0]]])
        with torch.inference_mode():
            expected = model.block(x) + (x @ down.T @ up.T) * (0.5 * 3.0 / 2)
            runner.attach_checkpoint_lora(model, raw, 0.5, CHECKPOINT)
            runner.attach_published_lora(other, published, 0.5)
            torch.testing.assert_close(model.block(x), expected)
            torch.testing.assert_close(other.block(x), expected)
            torch.testing.assert_close(model.block.weight, base)
        self.assertEqual({file.name: file.read_bytes() for file in folder.iterdir()}, originals)
