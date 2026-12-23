#!/usr/bin/env python3
"""Outer container launcher for DiffSynth-Studio (Container Runtime Contract v1).

Responsibilities:
- Read and validate /workspace/output/run_spec.json
- Write /workspace/output/effective_config.json (no silent downgrades)
- Dispatch:
    * precache_train -> registered feature encoder + empty_prompt_embed.pt
    * precache_val   -> /opt/h3_runner/val_precache.py (Spark-0 only)
    * train_dit      -> launch the common training loop with the registered model
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from contract_sdk import write_json_atomic
from model_adapter import get_model_adapter, get_training_adapter


def _runtime_config(spec: dict) -> dict:
    # Only copy public, reproducibility-related fields. In particular, never copy credentials.
    return {key: spec[key] for key in (
        "contract_version", "backend_id", "image_digest", "model_id", "model_profile_id",
        "model_revision_sha256", "model_precision", "text_encoder_precision",
        "upstream_commit", "cache_schema_version", "checkpoint_format", "feature_cache_id",
        "train_cache_dir", "train_cache_key", "feature_version", "cache_key", "train_cache_item_count",
        "resolution_profile", "resume_from_step", "init_checkpoint_id", "init_checkpoint_sha256",
    ) if key in spec}


def _render_accelerate_yaml(spec: dict[str, Any], output_dir: Path) -> Path:
    import yaml

    node_rank = int(spec["node_rank"])
    world_size = int(spec["world_size"])
    cfg: dict[str, Any] = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "MULTI_GPU" if world_size > 1 else "NO",
        "num_machines": world_size,
        "num_processes": world_size,
        "machine_rank": node_rank,
        "main_process_ip": str(spec["master_addr"]),
        "main_process_port": int(spec["master_port"]),
        "rdzv_backend": "static",
        "same_network": True,
        "mixed_precision": "no",
    }
    yaml_path = output_dir / f"accelerate_rank{node_rank}.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def _feature_command(adapter, model_root: Path) -> list[str]:
    spec = adapter.spec
    res = spec["resolution_profile"]
    cmd = [
        sys.executable,
        adapter.feature_script,
        "--dataset_base_path",
        spec["dataset_base_path"],
        "--dataset_metadata_path",
        spec["dataset_metadata_path"],
        "--data_file_keys",
        "image",
        "--dataset_repeat",
        "1",
        *adapter.feature_args(model_root),
        "--output_path",
        spec["output_shard_dir"],
        "--task",
        "sft:data_process",
    ]
    # Strictly avoid passing --height/--width when mode="max_pixels" (prevents fixed center crop)
    if res["mode"] == "max_pixels":
        cmd.extend(["--max_pixels", str(int(res["max_pixels"])), "--min_pixels", "65536"])
    else:
        cmd.extend(["--width", str(int(res["width"])), "--height", str(int(res["height"]))])

    return cmd


def _run_precache_train(spec: dict[str, Any], spec_path: Path, output_dir: Path) -> int:
    model_id = spec["model_id"]
    model_root = Path(f"/workspace/models/{model_id}/files")
    adapter = get_model_adapter(spec)
    node_rank = int(spec.get("node_rank", 0))
    cmd = _feature_command(adapter, model_root) if adapter.feature_script else None
    effective = {
        **_runtime_config(spec),
        "task_type": "precache_train",
        "run_spec_path": str(spec_path),
        "resolution_profile": spec["resolution_profile"],
        "node_rank": node_rank,
        "world_size": spec["world_size"],
        "encode_empty_prompt": bool(spec.get("encode_empty_prompt")),
        "encoder": type(adapter).__name__,
        "command": cmd,
    }
    write_json_atomic(output_dir / f"effective_config_rank{node_rank}.json", effective)
    if node_rank == 0:
        write_json_atomic(output_dir / "effective_config.json", effective)

    Path(spec["output_shard_dir"]).mkdir(parents=True, exist_ok=True)
    if cmd is None:
        adapter.encode_features(model_root)
        return 0
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode

    # On Spark-0 (rank 0), also encode a single empty prompt "" for training-time caption_dropout
    if spec.get("encode_empty_prompt"):
        empty_spec = {
            "feature_cache_id": spec["feature_cache_id"],
            "model_id": model_id,
            "model_profile_id": spec["model_profile_id"],
            "text_encoder_precision": spec.get("text_encoder_precision", "bf16"),
            "components": spec["components"],
            "prompts": [{"index": 0, "label": "__empty__", "text": "", "seed": 0}],
            "val_cache_dir": spec["cache_root_dir"],
            "output_filename": "empty_prompt_embed.pt",
            "write_verified": False,
        }
        empty_spec_path = output_dir / "empty_prompt_spec.json"
        write_json_atomic(empty_spec_path, empty_spec)
        proc2 = subprocess.run(
            [sys.executable, "/opt/h3_runner/val_precache.py", "--run_spec", str(empty_spec_path)],
            check=False,
        )
        if proc2.returncode != 0:
            return proc2.returncode
    return 0


def _run_precache_val(spec: dict[str, Any], spec_path: Path, output_dir: Path) -> int:
    get_model_adapter(spec)
    write_json_atomic(
        output_dir / "effective_config.json",
        {
            **_runtime_config(spec),
            "task_type": "precache_val",
            "run_spec_path": str(spec_path),
            "feature_cache_id": spec["feature_cache_id"],
            "model_id": spec["model_id"],
            "prompt_count": len(spec.get("prompts", [])),
            "text_encoder_precision": spec.get("text_encoder_precision", "bf16"),
        },
    )
    os.execvp(
        sys.executable,
        [sys.executable, "/opt/h3_runner/val_precache.py", "--run_spec", str(spec_path)],
    )
    return 0


def _run_train_dit(spec: dict[str, Any], spec_path: Path, output_dir: Path) -> int:
    adapter = get_training_adapter(spec)
    init_lora = spec.get("init_lora_path")
    if init_lora and not Path(init_lora).is_file():
        print(f"FATAL: init_lora_path not visible inside container: {init_lora}", file=sys.stderr)
        return 2
    training_adapter = spec.get("training_adapter_path")
    if training_adapter and not Path(training_adapter).is_file():
        print(f"FATAL: training_adapter_path not visible inside container: {training_adapter}", file=sys.stderr)
        return 2

    node_rank = int(spec["node_rank"])
    yaml_path = _render_accelerate_yaml(spec, output_dir)
    effective = {
        **_runtime_config(spec),
        "checkpoint_format": adapter.format_version,
        "task_type": "train_dit",
        "run_spec_path": str(spec_path),
        "job_id": spec["job_id"],
        "node_rank": node_rank,
        "world_size": spec["world_size"],
        "accelerate_config": str(yaml_path),
        "rdzv_backend": "static",
        "step_counting": "optimizer_step",
        "lora": spec["lora"],
        "training": spec["training"],
        "validation": spec["validation"],
        "init_lora_path": init_lora,
        "training_adapter_path": training_adapter,
        "resume_mode": spec.get("resume_mode", "none"),
        "resume_state_dir": spec.get("resume_state_dir"),
        "pg_timeout_seconds": spec.get("pg_timeout_seconds", 1800),
    }
    if spec.get("preference") is not None:
        effective["preference"] = spec["preference"]
        effective["init_checkpoint_sha256"] = spec.get("init_checkpoint_sha256")
    write_json_atomic(output_dir / f"effective_config_rank{node_rank}.json", effective)
    if node_rank == 0:
        write_json_atomic(output_dir / "effective_config.json", effective)

    launch_cmd = [
        "accelerate",
        "launch",
        "--config_file",
        str(yaml_path),
        "/opt/h3_runner/training_loop.py",
        "--run_spec",
        str(spec_path),
    ]
    os.execvp("accelerate", launch_cmd)
    return 0


def main() -> int:
    os.umask(0o022)
    parser = argparse.ArgumentParser(description="DiffSynth-Studio Container Runtime Contract v1 Entrypoint")
    parser.add_argument("--run_spec", required=True, help="Path to /workspace/output/run_spec*.json")
    args = parser.parse_args()

    spec_path = Path(args.run_spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    output_dir = spec_path.parent
    task_type = spec.get("task_type")

    if task_type == "precache_train":
        return _run_precache_train(spec, spec_path, output_dir)
    if task_type == "precache_val":
        return _run_precache_val(spec, spec_path, output_dir)
    if task_type == "train_dit":
        return _run_train_dit(spec, spec_path, output_dir)

    print(f"FATAL: unsupported task_type in run_spec.json: {task_type!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
