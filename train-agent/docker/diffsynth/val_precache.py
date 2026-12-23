#!/usr/bin/env python3
"""Encode validation or empty training prompts using the selected model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from contract_sdk import write_json_atomic
from model_adapter import get_model_adapter


def _encode_prompts_with_diffsynth(spec: dict[str, Any]) -> list[dict[str, Any]]:
    # This entry point is also imported by the staged, per-prompt v2 cache writer.
    return get_model_adapter(spec).encode_prompts()


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode validation prompts into Master-only embeddings.pt")
    parser.add_argument("--run_spec", required=True)
    args = parser.parse_args()

    spec = json.loads(Path(args.run_spec).read_text(encoding="utf-8"))
    out_dir = Path(spec["val_cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    output_filename = spec.get("output_filename", "embeddings.pt")

    try:
        import torch

        encoded_items = _encode_prompts_with_diffsynth(spec)
        embed_path = out_dir / output_filename
        tmp_embed = embed_path.with_suffix(".pt.tmp")
        torch.save(encoded_items, tmp_embed)
        tmp_embed.replace(embed_path)

        if spec.get("write_verified", True):
            prompts_canonical = json.dumps(spec["prompts"], ensure_ascii=False, sort_keys=True)
            prompts_sha256 = hashlib.sha256(prompts_canonical.encode("utf-8")).hexdigest()
            (out_dir / "id.txt").write_text(f"{spec['feature_cache_id']}\n", encoding="utf-8")
            write_json_atomic(
                out_dir / "prompts.json",
                {
                    "feature_cache_id": spec["feature_cache_id"],
                    "val_prompt_set_id": spec.get("val_prompt_set_id"),
                    "model_id": spec["model_id"],
                    "prompts_sha256": prompts_sha256,
                    "prompts": spec["prompts"],
                },
            )
            (out_dir / ".verified").write_text(f"{prompts_sha256}\n", encoding="utf-8")
        return 0
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print(f"OOM during val_precache: {exc}", file=sys.stderr)
            return 42
        print(f"ERROR during val_precache: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
