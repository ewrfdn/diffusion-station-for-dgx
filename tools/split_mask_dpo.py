"""Split a Mask DPO dataset into independent ZIPs without splitting any image pair."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.app.services.mask_dpo_zip import open_pairs, read_image
from server.app.utils.errors import ServiceError


def _part_size(name, length):
    # Stored ZIP without extras or ZIP64: local header + directory entry + two copies of the name.
    return 30 + 46 + len(name.encode()) * 2 + length


def split(source: Path, output: Path, max_mib: int = 90) -> list[Path]:
    if not 1 <= max_mib <= 1024:
        raise ValueError("分包大小请填 1 到 1024 MiB")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"目标目录已经存在，请换一个新目录：{output}")
    limit = max_mib * 1024**2
    overhead = 22 + _part_size("pairs.jsonl", 0)
    with source.open("rb") as f, open_pairs(f, source.name, require_mask=False) as (archive, pairs):
        groups, items, size = [], [], overhead
        for pair in pairs:
            # Keep the relative paths intact, including any nested folders with repeated basenames.
            names = {role: pair[role].filename for role in ("chosen", "rejected", "mask") if role in pair}
            line = (json.dumps({"prompt": pair["prompt"], **names}, ensure_ascii=False) + "\n").encode()
            extra = len(line) + sum(_part_size(name, pair[role].file_size) for role, name in names.items())
            if extra + overhead > limit:
                raise ValueError(f"{pair['pair_id']} 超过单包上限，请调大 --max-mib")
            if size + extra > limit:
                groups.append(items)
                items, size = [], overhead
            items.append((pair, names, line))
            size += extra
        groups.append(items)
        files, seen = [], set()
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "parts"
            stage.mkdir()
            for i, group in enumerate(groups, 1):
                name = f"{source.stem}-part-{i:03d}-of-{len(groups):03d}.zip"
                with ZipFile(stage / name, "x") as z:
                    for pair, names, _ in group:
                        for role, path in names.items():
                            raw, _ext = read_image(archive, pair, role, seen)
                            z.writestr(path, raw)
                    z.writestr("pairs.jsonl", b"".join(line for _, _, line in group))
                if (stage / name).stat().st_size > limit:
                    raise ValueError(f"{name} 超过单包上限")
                files.append(output / name)
            stage.rename(output)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="把可导入的离线 RL 配对 ZIP 拆成若干小 ZIP，保持原配对顺序。")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="新建的分包目录")
    parser.add_argument("--max-mib", type=int, default=90)
    try:
        paths = split(**vars(parser.parse_args()))
    except (OSError, ValueError, ServiceError) as exc:
        parser.error(str(exc))
    print(f"已生成 {len(paths)} 个 ZIP，保存在 {paths[0].parent}")
