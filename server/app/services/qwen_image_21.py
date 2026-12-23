"""Validate local Qwen-Image-2.1 bundles without importing GPU libraries."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.paths import is_link

PROFILE_ID = "qwen_image_21"
# The P3 image inherits the P2 encoder. Only accept this alias after the Agent has
# checked the selected image's digest and its encoder_digest label on the nodes.
P2_ENCODER = "sha256:8fb98c803bab672f562268cff9e5ba2e6da959f7a69ff94b327635f849b14d38"


def encoder_digest(image_digest: str, reported: str | None) -> str:
    if reported is None or reported == image_digest:
        return image_digest
    if reported != P2_ENCODER:
        raise ServiceError(409, "镜像的 Qwen 验证词编码版本未经确认，请检查 Agent 和镜像标签")
    return reported


_COMPONENTS = {
    "transformer": "QwenImage21Transformer2DModel",
    "text_encoder": "Qwen3VLForConditionalGeneration",
    "vae": "AutoencoderKLQwenImage21",
    "processor": "Qwen3VLProcessor",
}
# Standard and Turbo share the component classes. Reject known Turbo shards even
# when a snapshot is renamed. Source: Qwen/Qwen-Image-2.1-Turbo/transformer on HF.
TURBO_SHARDS = {
    "6cccd922767f01694461bdcf1f34ea7b771f3442e4d5e338ea9aa55277431cc0",
    "69f53ebb063d2f606bdaff7e22e0e2144f28d978d73dc75e6e4293fc5982eab5",
}


def _file(path: Path, root: Path) -> Path:
    """Dereference an in-tree link or a standard Hugging Face snapshot blob."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        snapshot = next((d for d in (root, *root.parents) if d.parent.name == "snapshots"), None)
        if snapshot is None or resolved.parent != snapshot.parent.parent / "blobs":
            raise ServiceError(400, f"模型文件链接超出本地模型或快照范围：{path.name}")
    if not resolved.is_file() or not resolved.stat().st_size:
        raise ServiceError(400, f"Qwen-Image-2.1 文件为空或类型错误：{path.name}")
    return resolved


def sources(mode: str, paths: dict[str, str]) -> Iterator[tuple[Path, Path]]:
    """Select runtime files, not download caches, extra models or training outputs."""
    if mode == "bundle_dir":
        if not paths.get("root", "").strip():
            raise ServiceError(400, "整包模式必须提供 source_paths.root 目录路径")
        root = Path(paths["root"]).expanduser().resolve(strict=True)
        directories = {name: root / name for name in _COMPONENTS}
        index = root / "model_index.json"
    else:
        if missing := [name for name in _COMPONENTS if not paths.get(name, "").strip()]:
            raise ServiceError(400, f"Qwen-Image-2.1 缺少组件：{', '.join(missing)}")
        directories = {k: Path(paths[k]).expanduser().resolve(strict=True) for k in _COMPONENTS}
        root = directories["transformer"].parent
        supplied = paths.get("model_index") or paths.get("model_index.json")
        index = Path(supplied).expanduser().absolute() if supplied else root / "model_index.json"
    if any("qwen-image-2.1-turbo" in str(d).lower() for d in directories.values()):
        raise ServiceError(400, "请选择 Qwen-Image-2.1 标准版，当前不支持 Turbo")
    yield Path("model_index.json"), _file(index, index.parent)
    for name in ("README.md", "LICENSE", "NOTICE"):
        if (root / name).is_file():
            yield Path(name), _file(root / name, root)
    if not is_link(root / "scheduler") and (root / "scheduler/scheduler_config.json").is_file():
        yield Path("scheduler/scheduler_config.json"), _file(root / "scheduler/scheduler_config.json", root)
    for name, directory in directories.items():
        if is_link(directory) or not directory.is_dir():
            raise ServiceError(400, f"Qwen-Image-2.1 缺少真实组件目录：{name}")
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".") or path.is_dir():
                continue
            if name == "processor":
                include = path.suffix in {".jinja", ".json", ".txt", ".model"}
            else:
                include = path.name in {"config.json", "generation_config.json"} or path.name.endswith(
                    (".safetensors.index.json", ".safetensors")
                )
            if include:
                yield Path(name) / path.name, _file(path, directory)


def _config(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ServiceError(400, f"Qwen-Image-2.1 配置缺失或无效：{path.parent.name}/{path.name}") from exc
    if not isinstance(data, dict):
        raise ServiceError(400, f"Qwen-Image-2.1 配置无效：{path.parent.name}/{path.name}")
    return data


def _weights(directory: Path) -> None:
    """Check each index entry and reject pointers, truncated archives and unindexed shards."""
    files = {p.name: p for p in directory.glob("*.safetensors")}
    indices = list(directory.glob("*.safetensors.index.json"))
    sharded = len(files) > 1 or any(re.search(r"-\d+-of-\d+\.", name) for name in files)
    if not files or len(indices) > 1 or (sharded and not indices):
        raise ServiceError(400, f"{directory.name} 缺少权重或分片索引不完整")
    weights = _config(indices[0]).get("weight_map") if indices else None
    if indices and (not isinstance(weights, dict) or not all(isinstance(n, str) for n in weights.values())
                    or set(weights.values()) != set(files)):
        raise ServiceError(400, f"{directory.name} 分片文件与权重索引不一致")
    for name, path in files.items():
        try:
            with path.open("rb") as src:
                length = int.from_bytes(src.read(8), "little")
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError
                header = json.loads(src.read(length))
            header.pop("__metadata__", None)
            if not header or (weights and set(header) != {k for k, v in weights.items() if v == name}):
                raise ValueError
            end = 0
            for start, stop in sorted(info["data_offsets"] for info in header.values()):
                if start != end or stop < start:
                    raise ValueError
                end = stop
            if not end or 8 + length + end != path.stat().st_size:
                raise ValueError
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            raise ServiceError(400, f"{directory.name}/{name} 权重不完整或内容与索引不一致") from exc


def validate_bundle(files: Path) -> None:
    """Validate what will be visible inside the container, before publishing the mount."""
    index = _config(files / "model_index.json")
    if index.get("_class_name") != "QwenImage21Pipeline":
        raise ServiceError(400, "model_index.json 与 Qwen-Image-2.1 标准版不匹配")
    for name, expected in _COMPONENTS.items():
        component = index.get(name)
        if not isinstance(component, list) or len(component) != 2 or component[1] != expected:
            raise ServiceError(400, f"model_index.json 中 {name} 应为 {expected}")
    dit = _config(files / "transformer/config.json")
    if (dit.get("_class_name") != _COMPONENTS["transformer"] or dit.get("num_layers") != 32
            or dit.get("in_channels") != 64 or dit.get("context_in_dim", 4096) != 4096):
        raise ServiceError(400, "transformer 与 Qwen-Image-2.1 32 层 DiT 不匹配")
    vae = _config(files / "vae/config.json")
    if (vae.get("_class_name") != _COMPONENTS["vae"] or vae.get("z_dim") != 64
            or vae.get("in_channels") != 4 or vae.get("out_channels") != 4):
        raise ServiceError(400, "vae 与 Qwen-Image-2.1 的 64 通道 RGBA VAE 不匹配")
    encoder = _config(files / "text_encoder/config.json")
    text = encoder.get("text_config")
    if (encoder.get("model_type") != "qwen3_vl" or not isinstance(text, dict)
            or text.get("hidden_size") != 4096 or text.get("num_hidden_layers") != 36):
        raise ServiceError(400, "text_encoder 与 Qwen3-VL-8B 不匹配")
    processor = files / "processor"
    tokenizer = _config(processor / "tokenizer_config.json")
    if _config(processor / "preprocessor_config.json").get("processor_class") != _COMPONENTS["processor"]:
        raise ServiceError(400, "processor 与 Qwen3-VL 不匹配")
    if not (processor / "tokenizer.json").is_file() and not all(
        (processor / f).is_file() for f in ("vocab.json", "merges.txt")
    ):
        raise ServiceError(400, "processor 缺少 tokenizer.json 或 vocab.json 与 merges.txt")
    if not tokenizer.get("chat_template") and not (processor / "chat_template.jinja").is_file():
        raise ServiceError(400, "processor 缺少 chat_template")
    for name in ("transformer", "text_encoder", "vae"):
        _weights(files / name)
