"""Exercise the staged and image-resident entry points without CUDA, model files or torch."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / sub) for sub in ("src", "docker/common", "docker/diffsynth")]

import diffsynth_h3_train as train
import h3_image_generator as generator
from contract_sdk import sha256_file, write_json_atomic
from train_agent.generation_inputs import (
    inputs_dir,
    prepare_round,
    run_dir,
    stage_inputs,
)
from train_agent.plugins.backends import eval_runner, val_cache


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestH3Generation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.root = self.workspace / "generation"
        self.rid = "gr_test"
        self.directory = self.root / "rounds" / self.rid
        self.params = {
            "positive_prompt": "雨中的街道", "seed": "9007199254740993", "steps": 6,
            "cfg_scale": 1.0, "width": 512, "height": 256, "lora_weight": 0.0,
        }
        self.item = {"generated_image_id": "gi_" + "a" * 32, "retry_count": 2, "prompt_index": 7,
                     "params_sha256": val_cache.digest(self.params)}
        self.directory.mkdir(parents=True)
        self.input = self.directory / "input" / self.item["generated_image_id"]
        self.output = self.directory / "output" / self.item["generated_image_id"]
        self.plan = {"round_id": self.rid, "images": [self.item]}
        write_json_atomic(self.directory / "plan.json", self.plan)
        self.cache = self.root / "cache" / "vc_legacy"
        self.cache.mkdir(parents=True)
        (self.cache / "embeddings.pt").write_bytes(b"cached prompts")
        self.payload = {
            "version": 1, "round_id": self.rid, **self.item, "params": self.params,
            "prompt_cache": {"file": "prompt.pth", "encoding_key": None, "sha256": None},
        }
        write_json_atomic(self.input / "params.json", self.payload)
        self.torch = MagicMock()
        self.torch.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        embeds, tags = MagicMock(ndim=2), MagicMock(ndim=1)
        embeds.is_floating_point.return_value = True
        tags.is_floating_point.return_value = tags.is_complex.return_value = False
        self.prompt = {"index": 7, "text": self.params["positive_prompt"], "seed": int(self.params["seed"]),
                       "prompt_embeds": embeds, "text_token_tags": tags}
        self.pair = None

        def load(path, *, map_location, weights_only):
            self.assertEqual(map_location, "cpu")
            self.assertIs(weights_only, True)
            return [self.prompt] if path.name == "embeddings.pt" else self.pair

        def save(data, path):
            self.pair = data
            path.write_bytes(b"one prompt")

        self.torch.load.side_effect = load
        self.torch.save.side_effect = save
        self.pipe = MagicMock()
        self.pipe.units = ["prompt encoder", 1]
        self.pipe.unit_runner.side_effect = lambda unit, pipe, *args: args
        self.pipe.in_iteration_models = ["dit"]
        self.pipe.scheduler.timesteps = [MagicMock() for _ in range(6)]
        image = MagicMock(size=(1024, 512))
        image.resize.return_value = SimpleNamespace(
            size=(512, 256), save=lambda path, format: path.write_bytes(b"rendered file"),
        )
        self.pipe.decode_latents.return_value = image
        self.h3 = SimpleNamespace(
            MiniMaxH3ImagePipeline=SimpleNamespace(from_pretrained=Mock(return_value=self.pipe)),
            ModelConfig=dict, MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH=4, MINIMAX_H3_IMAGE_MIN_GENERATION_AREA=1024,
            MiniMaxH3ImageUnit_PromptEmbedder=str, MiniMaxH3ImageUnit_InputImageEmbedder=str,
        )
        self.context = generator.GenerationContext(self.pipe, self.pipe.units, "cuda", "bf16", {})
        modules = {"torch": self.torch, "val_cache": val_cache, "PIL": MagicMock(),
                   "diffsynth.pipelines.minimax_h3_image": self.h3}
        self.enterContext(patch.dict(sys.modules, modules))

    def run_round(self):
        plan = generator.load_round(self.root, self.rid)
        generator.generate_round(self.context, plan, self.cache)
        return read(self.output / "result.json")

    def override_seed(self, seed, steps=6):
        self.params.update(cache_seed=self.params["seed"], seed=str(seed), steps=steps)
        self.item["params_sha256"] = val_cache.digest(self.params)
        self.payload.update(self.item)
        write_json_atomic(self.directory / "plan.json", self.plan)
        write_json_atomic(self.input / "params.json", self.payload)

    def run_eval_entry(self, **options):
        self.override_seed(2**63 - 1, steps=12)
        self.pipe.scheduler.timesteps = [MagicMock() for _ in range(12)]
        (self.workspace / "asset.safetensors").write_bytes(b"asset")
        models = self.workspace / "models" / "h3" / "files"
        models.mkdir(parents=True)
        files = {name: name for name in ("dit_subpath", "pdd_fused_heads_subpath", "vae_subpath")}
        for name in files:
            (models / name).touch()
        spec = {
            "generation_round_id": self.rid, "components": files, "model_id": "h3",
            "lora_sha256": sha256_file(self.workspace / "asset.safetensors"),
            "val_cache_id": self.cache.name, "lora_weight": 0.0,
            "inference_steps": 12, "cfg_scale": 1.0, "width": 512, "height": 256,
            **options,
        }
        (self.workspace / "val-cache").mkdir()
        self.cache.rename(self.workspace / "val-cache" / self.cache.name)
        write_json_atomic(self.workspace / "output" / "run_spec.json", spec)
        with patch.object(eval_runner.os, "umask"):
            eval_runner.main(self.workspace)
        self.assertEqual(read(self.directory / "round.done.json"), {"round_id": self.rid})
        return read(self.output / "result.json")

    def test_batch_eval_resolves_original_prompt_and_reports_sparse_slot(self):
        self.use_v2()
        # Only candidate 1 for cached prompt 7 was assigned to this node.
        self.item["prompt_index"] = 29
        self.params["source"] = {"run_id": "eval_batch", "prompt_index": 7, "ordinal": 1,
                                 "prompt_item_id": "p7", "candidate_id": "c29", "group_id": "g"}
        got = self.run_eval_entry(type="batch", images_per_prompt=4, job_id="eval_batch")
        self.assertEqual((got["status"], got["prompt_index"], got["retry_count"]), ("succeeded", 29, 2))
        self.assertEqual(self.pipe.unit_runner.call_args.args[2]["seed"], 2**63 - 1)
        self.torch.save.assert_not_called()

    def test_batch_uses_owner_dimensions_instead_of_dispatch_slot(self):
        self.use_v2()
        self.item["prompt_index"] = 29
        self.params.update(width=256, height=512)
        self.params["source"] = {"run_id": "eval_batch", "prompt_index": 7, "ordinal": 1,
                                 "prompt_item_id": "p7", "candidate_id": "c29", "group_id": "g"}
        self.pipe.decode_latents.return_value.resize.return_value.size = (256, 512)
        result = self.run_eval_entry(type="batch", images_per_prompt=4, job_id="eval_batch",
                                     prompt_sizes={"7": [256, 512]})
        self.assertEqual((result["status"], result["width"], result["height"]), ("succeeded", 256, 512))
        args = self.pipe.unit_runner.call_args.args[2]
        self.assertEqual((args["width"], args["height"]), (256, 512))

    def test_prompt_dimensions_cannot_be_changed_in_an_assigned_image(self):
        self.use_v2()
        self.context.settings["prompt_sizes"] = {"7": [256, 512]}
        self.assertIn("Unexpected value for width", self.run_round()["error_detail"])
        self.pipe.unit_runner.assert_not_called()

    def test_batch_eval_accepts_one_original_per_prompt(self):
        self.use_v2()
        self.params["source"] = {"run_id": "eval_batch", "prompt_index": 7, "ordinal": 0,
                                 "prompt_item_id": "p7", "candidate_id": "c7", "group_id": "g"}
        got = self.run_eval_entry(type="batch", images_per_prompt=1, job_id="eval_batch")
        self.assertEqual((got["status"], got["prompt_index"], got["retry_count"]), ("succeeded", 7, 2))
        self.assertEqual(self.pipe.unit_runner.call_args.args[2]["seed"], 2**63 - 1)

    def test_single_candidate_must_still_occupy_the_assigned_slot(self):
        self.use_v2()
        self.params["source"] = {"run_id": "eval_batch", "prompt_index": 7, "ordinal": 1,
                                 "prompt_item_id": "p7", "candidate_id": "c7", "group_id": "g"}
        got = self.run_eval_entry(type="batch", images_per_prompt=1, job_id="eval_batch")
        self.assertIn("assigned batch position", got["error_detail"])
        self.pipe.unit_runner.assert_not_called()

    def test_eval_entry_uses_only_assigned_prompt_and_restores_requested_size(self):
        got = self.run_eval_entry()
        self.assertEqual(got, {
            **self.item, "round_id": self.rid, "status": "succeeded", "elapsed_ms": got["elapsed_ms"],
            "file_sha256": sha256_file(self.output / "image.png"), "file_size_bytes": len(b"rendered file"),
            "width": 512, "height": 256,
        })
        self.assertEqual(set(self.pair), {"encoding_key", "prompt_embeds", "text_token_tags"})
        self.assertTrue((self.input / "prompt.pth").is_file())
        self.pipe.scheduler.set_timesteps.assert_called_once_with(12, distilled=True)
        self.assertEqual(self.pipe.cfg_guided_model_fn.call_count, 12)
        shared = self.pipe.unit_runner.call_args.args[2]
        self.assertEqual((shared["seed"], shared["rand_device"]), (2**63 - 1, "cpu"))
        self.assertEqual(self.prompt["seed"], 9007199254740993)
        self.pipe.decode_latents.return_value.resize.assert_called_once()

    def use_v2(self):
        encoder = {"model_revision_sha256": "c" * 64}
        key = val_cache.digest({"kind": "val_embedding_v2", "text": self.prompt["text"], "encoder": encoder})
        prompts = [{**{k: self.prompt[k] for k in ("index", "text", "seed")}, "label": "", "encoding_key": key}]
        prompts.append({**prompts[0], "index": 11, "seed": 2026})
        cache_key = val_cache.manifest_key("test", "h3", prompts, encoder)
        self.cache = self.root / "cache" / ("vc2_" + cache_key[5:29])
        pth = self.input / "prompt.pth"
        pth.write_bytes(b"reused v2 entry")
        sha = sha256_file(pth)
        self.pair = {"encoding_key": key, **{k: self.prompt[k] for k in ("prompt_embeds", "text_token_tags")}}
        manifest = {
            "version": 2, "feature_cache_id": self.cache.name, "model_id": "h3", "val_prompt_set_id": "test",
            "cache_key": cache_key, "encoder_config": encoder, "prompts": prompts,
            "embeddings": [{"encoding_key": key, "file_sha256": sha, "file_bytes": pth.stat().st_size}],
        }
        write_json_atomic(self.cache / "manifest.json", manifest)
        (self.cache / ".verified").write_text(sha256_file(self.cache / "manifest.json"))
        self.payload["prompt_cache"].update(encoding_key=key, sha256=sha)
        write_json_atomic(self.input / "params.json", self.payload)

    def test_v2_does_not_load_other_vectors(self):
        self.use_v2()
        result = self.run_round()
        self.assertEqual(result["status"], "succeeded")
        self.torch.load.assert_called_once_with(self.input / "prompt.pth", map_location="cpu", weights_only=True)
        self.torch.save.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.run_round()

    def test_eval_reuses_v2_prompt_with_zero_seed(self):
        self.use_v2()
        self.override_seed(0)
        self.context.allow_seed_override = True
        self.assertEqual(self.run_round()["status"], "succeeded")
        self.assertEqual(self.pipe.unit_runner.call_args.args[2]["seed"], 0)
        self.torch.save.assert_not_called()

    def test_override_still_rejects_mismatched_cache(self):
        self.override_seed(123)
        self.context.allow_seed_override = True
        self.prompt["seed"] = 123
        self.assertIn("snapshot", self.run_round()["error_detail"])
        self.pipe.unit_runner.assert_not_called()

    def test_training_rejects_seed_override(self):
        self.override_seed(123)
        self.assertIn("cannot override", self.run_round()["error_detail"])
        self.pipe.unit_runner.assert_not_called()

    def test_bad_input_does_not_block_other_images(self):
        self.use_v2()
        second = {**self.item, "generated_image_id": "gi_" + "b" * 32}
        self.plan["images"].append(second)
        write_json_atomic(self.directory / "plan.json", self.plan)
        second_input = self.input.with_name(second["generated_image_id"])
        write_json_atomic(second_input / "params.json", {**self.payload, **second})
        (second_input / "prompt.pth").write_bytes((self.input / "prompt.pth").read_bytes())
        self.payload["prompt_cache"]["file"] = "../prompt.pth"
        write_json_atomic(self.input / "params.json", self.payload)
        self.assertEqual(self.run_round()["status"], "failed")
        other = read(self.output.with_name(second["generated_image_id"]) / "result.json")
        self.assertEqual(other["status"], "succeeded")
        self.pipe.decode_latents.assert_called_once()

    def test_bad_vector_fails_one_item_without_publishing_png(self):
        self.use_v2()
        (self.input / "prompt.pth").write_bytes(b"corrupt")
        self.assertIn("SHA-256", self.run_round()["error_detail"])
        self.assertFalse((self.output / "image.png").exists())
        self.torch.load.assert_not_called()

    def test_wrong_legacy_seed_rejected(self):
        self.prompt["seed"] = 123
        self.assertIn("snapshot", self.run_round()["error_detail"])
        self.torch.save.assert_not_called()

    def test_parameter_tampering_and_bad_identity(self):
        self.params["steps"] = 16
        write_json_atomic(self.input / "params.json", self.payload)
        self.assertEqual(self.run_round()["status"], "failed")
        self.pipe.cfg_guided_model_fn.assert_not_called()
        with self.assertRaises(ValueError):
            generator.load_round(self.root, "../bad")
        self.plan["images"].append(self.item)
        write_json_atomic(self.directory / "plan.json", self.plan)
        with self.assertRaises(ValueError):
            generator.load_round(self.root, self.rid)

    def test_cuda_failure_is_fatal(self):
        self.pipe.decode_latents.side_effect = RuntimeError("CUDA error")
        with self.assertRaisesRegex(RuntimeError, "CUDA error"):
            self.run_round()
        self.assertFalse((self.output / "result.json").exists())

    def train_round(self, rank=0, dist=None):
        train._parallel_validation(
            root=self.root, step=42, total=42, reason="final", rank=rank, world_size=2 if dist else 1,
            dist=dist, spec={"validation": {"val_cache_id": self.cache.name}},
            prepare_model=lambda: nullcontext(self.context),
        )

    def test_training_writes_request_before_generation(self):
        self.use_v2()
        request = self.root / "requests" / "step_000042.json"

        def respond(_delay):
            self.assertEqual(read(request), {"step": 42, "total_steps": 42, "reason": "final"})
            self.pipe.decode_latents.assert_not_called()
            write_json_atomic(self.root / "decisions" / request.name, {
                "action": "generate", "round_id": self.rid, "step": 42,
            })

        with patch.object(train.time, "sleep", side_effect=respond):
            self.train_round()
        self.assertEqual(read(self.output / "result.json")["status"], "succeeded")
        self.assertEqual(read(self.directory / "round.done.json")["round_id"], self.rid)

    def test_worker_with_empty_assignment_participates_without_inference(self):
        write_json_atomic(self.directory / "plan.json", {"round_id": self.rid, "images": []})
        dist = Mock()
        dist.broadcast_object_list.side_effect = lambda obj, src: obj.__setitem__(0, ("generate", self.rid))
        self.train_round(rank=1, dist=dist)
        self.assertEqual(dist.all_gather_object.call_count, 2)
        self.assertFalse((self.root / "requests").exists())
        self.assertTrue((self.directory / "round.done.json").is_file())
        self.pipe.decode_latents.assert_not_called()
        self.torch.load.assert_not_called()

    def test_two_training_ranks_consume_host_plans_and_rejoin_before_next_step(self):
        self.use_v2()
        key = self.pair["encoding_key"]
        entry = val_cache.entry_dir(self.cache.parent, key)
        receipt = read(self.cache / "manifest.json")["embeddings"][0]
        write_json_atomic(entry / ".verified", receipt)
        (entry / (receipt["file_sha256"] + ".pt")).write_bytes(b"reused v2 entry")
        token = "train_fixture:r1"
        mailboxes = [Queue(), Queue()]
        roots = []
        for rank in range(2):
            cfg = SimpleNamespace(node_id=f"spark-{rank}", paths=SimpleNamespace(
                work_root=self.workspace / f"machine{rank}", val_cache_root=self.cache.parent,
            ))
            stage_inputs(cfg, token, self.cache.name, "h3")
            item = {**self.item, "params": self.params, "generated_image_id": f"gi_{rank:032x}"}
            if rank == 1:
                item.update(params={**self.params, "seed": "2026"}, prompt_index=11)
                item["params_sha256"] = val_cache.digest(item["params"])
            prepare_round(cfg, {
                "run_token": token, "round_id": self.rid, "node_id": cfg.node_id,
                "val_cache_id": self.cache.name, "images": [item],
            })
            # Emulate the container's separate read-only cache mount.
            root = run_dir(cfg, token)
            (inputs_dir(cfg, token) / "cache").rename(root / "cache")
            roots.append(root)
        write_json_atomic(roots[0] / "decisions" / "step_000042.json", {
            "action": "generate", "round_id": self.rid, "step": 42,
        })

        def run(rank):
            def broadcast(obj, src):
                if rank == src:
                    mailboxes[1].put(obj[0])
                else:
                    obj[0] = mailboxes[rank].get(timeout=5)

            def exchange(output, error):
                mailboxes[1 - rank].put(error)
                output[rank] = error
                output[1 - rank] = mailboxes[rank].get(timeout=5)

            train._parallel_validation(
                root=roots[rank], step=42, total=42, reason="final", rank=rank, world_size=2,
                dist=SimpleNamespace(broadcast_object_list=broadcast, all_gather_object=exchange),
                spec={"validation": {"val_cache_id": self.cache.name}},
                prepare_model=lambda: nullcontext(self.context),
            )
            self.assertTrue(all((root / "rounds" / self.rid / "round.done.json").is_file() for root in roots))

        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(run, range(2)))
        self.assertEqual(self.pipe.decode_latents.call_count, 2)
        self.assertEqual({c.args[2]["seed"] for c in self.pipe.unit_runner.call_args_list}, {9007199254740993, 2026})
        for rank, root in enumerate(roots):
            result, = (root / "rounds" / self.rid / "output").glob("*/result.json")
            self.assertEqual(read(result)["generated_image_id"], f"gi_{rank:032x}")
            self.assertEqual(read(result)["status"], "succeeded")
            self.assertEqual((root / "requests" / "step_000042.json").exists(), rank == 0)

    def test_decision_fencing_skip_abort_and_timeout(self):
        decision = self.root / "decisions" / "step_000042.json"
        write_json_atomic(decision, {"action": "skip", "step": 42})
        self.train_round()
        for action, step in (("abort", 42), ("generate", 41), ("unknown", 42)):
            write_json_atomic(decision, {"action": action, "step": step, "round_id": self.rid})
            with self.assertRaises(RuntimeError):
                self.train_round()
        decision.unlink()
        with self.assertRaisesRegex(RuntimeError, "No decision"):
            train._request_validation(self.root, 42, 42, "final", 0, None, timeout=0)
        self.pipe.decode_latents.assert_not_called()

    def test_validation_schedule(self):
        reason = train._validation_reason
        self.assertEqual(reason(0, 42, 21, True, resumed=False), "initial")
        self.assertIsNone(reason(0, 42, 21, False, resumed=False))
        self.assertIsNone(reason(17, 42, 21, True, resumed=True))
        self.assertEqual(reason(21, 42, 21, True, resumed=False), "periodic")
        self.assertEqual(reason(42, 42, 21, True, resumed=False), "final")
        self.assertEqual(reason(42, 42, 21, True, resumed=True), "resume")

    def test_failed_validation_restores_training_state(self):
        wrapper, vae, scheduler = self.pipe.dit, self.pipe.vae, self.pipe.scheduler
        unwrapped = Mock(training=True)
        adapter = MagicMock()
        numpy = MagicMock()
        state = random.getstate()
        spec = {"validation": {}, "model_id": "h3", "components": {"vae_subpath": "vae"}}
        self.h3.MiniMaxH3ImagePipeline.from_pretrained.return_value = MagicMock()
        with (
            patch.dict(sys.modules, {"numpy": numpy}),
            patch.object(train, "resolve_weight_paths", return_value="vae"),
            self.assertRaisesRegex(RuntimeError, "failed validation"),
            train._validation_context(self.pipe, unwrapped, [], spec, adapter),
        ):
            self.assertIs(self.pipe.dit, unwrapped)
            self.assertIsNot(self.pipe.scheduler, scheduler)
            random.random()
            raise RuntimeError("failed validation")
        self.assertEqual(random.getstate(), state)
        self.assertIs(self.pipe.dit, wrapper)
        self.assertIs(self.pipe.vae, vae)
        self.assertIs(self.pipe.scheduler, scheduler)
        unwrapped.train.assert_called_once_with(True)
        adapter.disabled.return_value.__exit__.assert_called_once()
        self.torch.random.fork_rng.return_value.__exit__.assert_called_once()
        numpy.random.set_state.assert_called_once()
