#!/usr/bin/env python3
"""Master-only validation prompt text-encoder precache (Qwen3-VL-32B, no VAE, no resolution binding)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from contract_sdk import write_json_atomic


def _encode_prompts_with_diffsynth(spec: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    model_root = Path(f"/workspace/models/{spec['model_id']}/files")
    comps = spec["components"]
    text_encoder_dir = model_root / comps["text_encoder_subpath"]
    precision = spec.get("text_encoder_precision", "bf16")
    torch_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    # Prefer DiffSynth-Studio's native H3 text encoder loader to guarantee identical Layer-50 hidden states
    try:
        from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig

        pipe = MiniMaxH3ImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device="cuda",
            model_configs=[ModelConfig(path=str(text_encoder_dir))],
        )
        encoded: list[dict[str, Any]] = []
        with torch.inference_mode():
            for item in spec["prompts"]:
                prompt_embeds = pipe.encode_prompt(item["text"])
                if isinstance(prompt_embeds, torch.Tensor):
                    tensor_cpu = prompt_embeds.detach().to("cpu", dtype=torch.bfloat16)
                elif isinstance(prompt_embeds, dict):
                    tensor_cpu = {
                        k: v.detach().to("cpu", dtype=torch.bfloat16) if isinstance(v, torch.Tensor) else v
                        for k, v in prompt_embeds.items()
                    }
                else:
                    tensor_cpu = prompt_embeds
                encoded.append(
                    {
                        "index": item["index"],
                        "label": item.get("label", ""),
                        "text": item["text"],
                        "seed": item.get("seed", 42),
                        "embeds": tensor_cpu,
                    }
                )
        return encoded
    except ImportError as exc:
        raise RuntimeError(
            "DiffSynth-Studio MiniMaxH3ImagePipeline is unavailable in this image. "
            "Verify Phase 0 image build and pinned DIFFSYNTH_COMMIT."
        ) from exc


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
