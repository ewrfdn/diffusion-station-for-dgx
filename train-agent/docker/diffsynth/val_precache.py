#!/usr/bin/env python3
"""Master-only validation prompt text-encoder precache (Qwen3-VL-32B, no VAE, no resolution binding).

Aligned with DiffSynth-Studio 2.2.4 MiniMaxH3ImagePipeline + MiniMaxH3ImageUnit_PromptEmbedder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from contract_sdk import resolve_weight_paths, write_json_atomic


def _encode_prompts_with_diffsynth(spec: dict[str, Any]) -> list[dict[str, Any]]:
    import torch
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MiniMaxH3ImagePipeline,
        MiniMaxH3ImageUnit_PromptEmbedder,
        ModelConfig,
    )

    model_root = Path(f"/workspace/models/{spec['model_id']}/files")
    comps = spec["components"]
    text_encoder_dir = model_root / comps["text_encoder_subpath"]
    processor_dir = model_root / "processor"
    precision = spec.get("text_encoder_precision", "bf16")
    torch_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device="cuda",
        model_configs=[ModelConfig(path=resolve_weight_paths(text_encoder_dir))],
        processor_config=ModelConfig(path=str(processor_dir)),
    )
    embedder = MiniMaxH3ImageUnit_PromptEmbedder()

    encoded: list[dict[str, Any]] = []
    with torch.inference_mode():
        for item in spec["prompts"]:
            out = embedder.process(
                pipe,
                prompt=item["text"],
                vision_images=None,
                max_sequence_length=MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
            )
            encoded.append(
                {
                    "index": int(item["index"]),
                    "label": item.get("label", ""),
                    "text": item["text"],
                    "seed": int(item.get("seed", 42)),
                    "prompt_embeds": out["prompt_embeds"].detach().to("cpu", dtype=torch.bfloat16),
                    "text_token_tags": out["text_token_tags"].detach().to("cpu"),
                }
            )
    return encoded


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
    except Exception as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print(f"OOM during val_precache: {exc}", file=sys.stderr)
            return 42
        print(f"ERROR during val_precache: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
