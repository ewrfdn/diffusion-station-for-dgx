"""Pack selected offline repairs into a Mask DPO ZIP. Requires Python 3.10+ and Pillow."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

MAX_FILE = 16 * 1024**2
MAX_ZIP = 8 * 1024**3


def _index(path: Path, field: str) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))["items"]
    index = {row[field]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"{path.name} 中有重复的 {field}")
    return index


def _png(path: Path, size: tuple[int, int], *, expected: str | None, seen: set[bytes] | None = None,
         coverage: float | None = None) -> bytes:
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError(f"请使用不超过 16 MiB 的真实 PNG 文件：{path}")
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 校验失败：{path}")
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as im:
        if (im.size != size or im.width * im.height > 4096**2 or max(im.size) > 8192
                or im.is_animated or im.getexif().get(274, 1) != 1):
            raise ValueError(f"图片尺寸、方向或帧数不符合要求：{path}")
        im.load()
        if seen is None:
            if im.mode != "L" or "transparency" in im.info or im.getextrema()[1] == 0:
                raise ValueError(f"Mask 必须是非全黑的 8 位单通道灰度 PNG：{path}")
            # Original reports have no mask hash but record the nonzero fraction to four places.
            if coverage is not None and abs(1 - im.histogram()[0] / (im.width * im.height) - coverage) > 0.000051:
                raise ValueError(f"Mask 覆盖率与报告不一致，训练专用遮罩请通过 --mask-dir 指定：{path}")
        elif im.mode != "RGB" or "transparency" in im.info:
            raise ValueError(f"原图和 clean 必须是不透明 RGB PNG：{path}")
        else:
            digest = hashlib.sha256(im.tobytes()).digest()
            if digest in seen:
                raise ValueError(f"图片像素重复：{path}")
            seen.add(digest)
    return raw


def _pair(root: Path, row: dict, source: dict, mask_dir: Path | None,
          seen: set[bytes]) -> tuple[str, dict[str, bytes]]:
    number, cid = row["n"], row["id"]
    if (not re.fullmatch(r"pc_[0-9a-f]{32}", cid) or source["prompt_number"] != number
            or source["source_candidate_id"] != cid or source["status"] != "repaired"
            or source["original_path"] != f"originals/{cid}.png" or row["orig"] != f"../originals/{cid}.png"
            or row["clean"] != f"clean/{cid}.png" or row["mask_gray"] != f"mask_gray/{cid}.png"):
        raise ValueError(f"第 {number} 对的候选 ID、编号、状态或文件路径不匹配")
    prompt = source["prompt_text"]
    if not isinstance(prompt, str) or not prompt.strip() or "\0" in prompt or len(prompt.encode()) > 65536:
        raise ValueError(f"第 {number} 对缺少有效的最终提示词 prompt_text")
    if not source["file_sha256"] or not row["clean_sha256"]:
        raise ValueError(f"第 {number} 对缺少原图或 clean 的 SHA-256")
    size = source["width"], source["height"]
    base = root / "defingerprint"
    return prompt, {
        "chosen": _png(base / row["clean"], size, seen=seen, expected=row["clean_sha256"]),
        "rejected": _png(root / source["original_path"], size, seen=seen, expected=source["file_sha256"]),
        "mask": _png((mask_dir or base / "mask_gray") / f"{cid}.png", size,
                     expected=None if mask_dir else row.get("mask_gray_sha256"),
                     coverage=None if mask_dir else row.get("mask", {}).get("mask_frac")),
    }


def pack(root: Path, output: Path, *, numbers: list[int] | None = None,
         tier: str | None = None, mask_dir: Path | None = None) -> int:
    """Use only one explicit selection. No fallback when an override mask is missing."""
    if (numbers is None) == (tier is None):
        raise ValueError("请指定编号列表或一个档位")
    if output.suffix.lower() != ".zip" or len(output.name) > 255:
        raise ValueError("输出文件名需以 .zip 结尾且不超过 255 个字符")
    root = root.resolve(strict=True)
    if mask_dir:
        mask_dir = mask_dir.resolve(strict=True)
    sources = _index(root / "manifest.json", "candidate_id")
    report = _index(root / "defingerprint" / "report.json", "n")
    if numbers is None:
        numbers = sorted(n for n, row in report.items() if row["tier"] == tier)
    if (len(set(numbers)) != len(numbers) or not 1 <= len(numbers) <= 4096
            or any(type(n) is not int or n < 1 for n in numbers)):
        raise ValueError("请选择 1–4096 个不重复的原始编号")
    if missing := set(numbers) - report.keys():
        raise ValueError(f"去指纹报告中没有编号 {sorted(missing)}")

    lines, seen = [], set()
    # Exclusive creation protects existing files. Discard an incomplete ZIP on any error.
    with output.open("xb") as stream:
        try:
            with ZipFile(stream, "w") as archive:
                for n in numbers:
                    row = report[n]
                    prompt, files = _pair(root, row, sources[row["id"]], mask_dir, seen)
                    entry = {"prompt": prompt}
                    for role, data in files.items():
                        entry[role] = f"{role}/{n:06d}.png"
                        archive.writestr(entry[role], data)
                    lines.append(json.dumps(entry, ensure_ascii=False))
                    if stream.tell() > MAX_ZIP:
                        raise ValueError("ZIP 超过 8 GiB，请分批打包")
                manifest = ("\n".join(lines) + "\n").encode()
                if len(manifest) > MAX_FILE:
                    raise ValueError("pairs.jsonl 超过 16 MiB，请分批打包")
                archive.writestr("pairs.jsonl", manifest)
            if stream.tell() > MAX_ZIP:
                raise ValueError("ZIP 超过 8 GiB，请分批打包")
        except BaseException:
            stream.close()
            output.unlink(missing_ok=True)
            raise
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="从去指纹结果打包 Mask DPO 集合，正图 clean、负图 originals。")
    parser.add_argument("root", type=Path, help="含 manifest.json 与 defingerprint/ 的素材组目录")
    parser.add_argument("output", type=Path, help="新建的 .zip 路径，不覆盖已有文件")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--numbers", nargs="+", type=int, help="按原始编号选取，例如 --numbers 2 14 59")
    selection.add_argument("--tier", choices=["A", "B", "C"], help="选择整个档位，打包前请先复核")
    parser.add_argument("--mask-dir", type=Path, help="替代 mask_gray 的目录，需有所有选中项的 <候选ID>.png")
    args = parser.parse_args()
    try:
        count = pack(**vars(args))
    except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    print(f"已打包 {count} 对到 {args.output}")


if __name__ == "__main__":
    main()
