"""Validation image identity and transfer to the Master's per-manifest work directory."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.paths import is_link
from .images import ImageConflict, managed_path, managed_root
from .qwen_image_21 import PROFILE_ID as QWEN_PROFILE
from .training_profiles import LEGACY, check_sampling


def require_support(agent):
    status = agent.get_cluster_status()
    if not isinstance(status, dict) or status.get("supports_image_validation") is not True:
        raise ServiceError(409, "训练端尚不支持图像验证，请升级 Train Agent")


def config_for(profile, precision, sampling):
    if precision != "bf16" or profile.id not in (LEGACY.id, QWEN_PROFILE):
        raise ServiceError(422, "图像验证需要 H3 或 Qwen-Image-2.1 的 BF16 编码器")
    if sampling is None or sampling.width is None or sampling.height is None:
        raise ServiceError(422, "图像验证缓存需要指定目标宽度和高度")
    cfg = sampling.cfg_scale if sampling.cfg_scale is not None else profile.defaults.validation_cfg
    negative = sampling.negative_prompt or ""
    check_sampling(profile, sampling.width, sampling.height, 1, cfg, negative_prompt=negative)
    return {
        "version": 1, "width": sampling.width, "height": sampling.height,
        "negative_prompt": negative if cfg > 1 else None,
    }


def fields(prompt):
    if "image_sha256s" not in prompt:
        return {}
    return {"mode": prompt["mode"], "image_sha256s": prompt["image_sha256s"]}


def snapshot(item, *, image: bool):
    refs = item.get("images", [])
    if not image and not refs and item.get("mode", "t2i") == "t2i":
        return {}
    mode = item.get("mode")
    if (not image or mode not in ("edit", "reference") or not refs
            or (mode == "edit" and len(refs) != 1)
            or any(r["position"] != pos for pos, r in enumerate(refs))):
        raise ServiceError(409, "验证条目与集合类型或图片数量、顺序不符，请检查输入图片")
    return {"mode": mode, "image_sha256s": [r["file_sha256"] for r in refs]}


def check_pins(db, cache):
    expected = [(p["index"], pos, digest) for p in cache["prompts_snapshot"]
                for pos, digest in enumerate(p.get("image_sha256s", []))]
    rows = db.execute(
        """SELECT r.prompt_index, r.position, i.file_sha256, i.managed_relpath FROM val_prompt_cache_images r
           JOIN images i ON i.id=r.image_id WHERE r.feature_cache_id=? ORDER BY r.prompt_index,r.position""",
        (cache["id"],),
    ).fetchall()
    if expected != [r[:3] for r in rows]:
        raise ServiceError(409, "缓存快照与输入图片不匹配，无法继续")
    return {r[2]: r[3] for r in rows}


def stage(training, cache):
    """Copy each original once. No writable hard links from the encoder into the image catalog."""
    with training._connect() as db:
        images = check_pins(db, cache)
    target = Path(cache["mount_dir"]) / "inputs"
    try:
        if target.resolve() != target or any(is_link(p) for p in (target, target.parent, target.parent.parent)):
            raise ImageConflict("缓存目录不可包含链接")
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target) as folder:
            for digest, rel in images.items():
                if not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ImageConflict("无效的图片摘要")
                dest = target / digest
                if is_link(dest):
                    raise ImageConflict("图像缓存不可包含链接")
                if dest.is_file() and file_hash(dest) == digest:
                    continue
                tmp = Path(folder) / digest
                shutil.copyfile(managed_path(managed_root(training.db_path), rel or ""), tmp)
                if file_hash(tmp) != digest:
                    raise ImageConflict("图像内容与原图不一致")
                os.replace(tmp, dest)
    except (OSError, RuntimeError, ImageConflict) as exc:
        raise ServiceError(409, "无法准备验证输入图片，请检查原图、文件摘要和缓存目录") from exc


def intact(directory: Path, prompts: list[dict]) -> bool:
    for digest in {d for p in prompts for d in p.get("image_sha256s", [])}:
        if not re.fullmatch("[0-9a-f]{64}", digest):
            return False
        path = directory / "inputs" / digest
        if path.resolve() != path or is_link(path) or file_hash(path) != digest:
            return False
    return True
