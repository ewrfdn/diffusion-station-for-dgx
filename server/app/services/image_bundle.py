"""Select local runtime components and validate safetensors archives without GPU dependencies."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.paths import is_link


def _file(path: Path, root: Path) -> Path:
    """Dereference an in-tree link or a standard Hugging Face snapshot blob."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        snapshot = next((d for d in (root, *root.parents) if d.parent.name == "snapshots"), None)
        if snapshot is None or resolved.parent != snapshot.parent.parent / "blobs":
            raise ServiceError(400, f"模型文件链接超出本地模型或快照范围：{path.name}")
    if not resolved.is_file() or not resolved.stat().st_size:
        raise ServiceError(400, f"模型文件为空或类型错误：{path.name}")
    return resolved


def component_sources(
    mode: str, paths: dict[str, str], components: dict[str, str], name_label: str,
) -> Iterator[tuple[Path, Path]]:
    """Select runtime files, not download caches, extra models or training outputs."""
    if mode == "bundle_dir":
        if not paths.get("root", "").strip():
            raise ServiceError(400, "整包模式必须提供 source_paths.root 目录路径")
        root = Path(paths["root"]).expanduser().resolve(strict=True)
        directories = {name: root / name for name in components}
        index = root / "model_index.json"
    else:
        if missing := [name for name in components if not paths.get(name, "").strip()]:
            raise ServiceError(400, f"{name_label} 缺少组件：{', '.join(missing)}")
        directories = {k: Path(paths[k]).expanduser().resolve(strict=True) for k in components}
        root = directories["transformer"].parent
        supplied = paths.get("model_index") or paths.get("model_index.json")
        index = Path(supplied).expanduser().absolute() if supplied else root / "model_index.json"
    if name_label == "Qwen-Image-2.1" and any("qwen-image-2.1-turbo" in str(d).lower() for d in directories.values()):
        raise ServiceError(400, "请选择 Qwen-Image-2.1 标准版，当前不支持 Turbo")
    yield Path("model_index.json"), _file(index, index.parent)
    for name in ("README.md", "LICENSE", "NOTICE"):
        if (root / name).is_file():
            yield Path(name), _file(root / name, root)
    if not is_link(root / "scheduler") and (root / "scheduler/scheduler_config.json").is_file():
        yield Path("scheduler/scheduler_config.json"), _file(root / "scheduler/scheduler_config.json", root)
    for name, directory in directories.items():
        if is_link(directory) or not directory.is_dir():
            raise ServiceError(400, f"{name_label} 缺少真实组件目录：{name}")
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".") or path.is_dir():
                continue
            if name in ("processor", "tokenizer"):
                include = path.suffix in {".jinja", ".json", ".txt", ".model"}
            else:
                include = path.name in {"config.json", "generation_config.json"} or path.name.endswith(
                    (".safetensors.index.json", ".safetensors")
                )
            if include:
                yield Path(name) / path.name, _file(path, directory)


def read_config(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ServiceError(400, f"模型配置缺失或无效：{path.parent.name}/{path.name}") from exc
    if not isinstance(data, dict):
        raise ServiceError(400, f"模型配置无效：{path.parent.name}/{path.name}")
    return data


def validate_weights(directory: Path) -> None:
    """Check each index entry and reject pointers, truncated archives and unindexed shards."""
    files = {p.name: p for p in directory.glob("*.safetensors")}
    indices = list(directory.glob("*.safetensors.index.json"))
    sharded = len(files) > 1 or any(re.search(r"-\d+-of-\d+\.", name) for name in files)
    if not files or len(indices) > 1 or (sharded and not indices):
        raise ServiceError(400, f"{directory.name} 缺少权重或分片索引不完整")
    weights = read_config(indices[0]).get("weight_map") if indices else None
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
