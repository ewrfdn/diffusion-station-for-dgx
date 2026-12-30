from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import struct
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Settings
from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.json_fields import decode_json_fields
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from . import native_lora
from .base_service import TrainingTableService
from .image_profiles import MOSS_PROFILE, QWEN_PROFILE
from .lora_checkpoints import checkpoint_file, checkpoint_parameters
from .training_profiles import LEGACY

if TYPE_CHECKING:
    from .training import TrainingService

logger = logging.getLogger("uvicorn.error")

DEFAULT_STRIP_PREFIXES = ("pipe.dit.", "transformer.", "base_model.model.", "dit.")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_slug(name: str, version: str) -> str:
    raw = f"{name}_{version}".strip()
    slug = _SLUG_RE.sub("_", raw).strip("._-")
    return slug or "lora_asset"


def _normalize_lora_tensor_key(
    key: str,
    *,
    key_prefix: str = "diffusion_model.",
    strip_prefixes: tuple[str, ...] = DEFAULT_STRIP_PREFIXES,
    down_suffix: str = "lora_down.weight",
    up_suffix: str = "lora_up.weight",
    alpha_suffix: str = "alpha",
) -> tuple[str, str | None, str]:
    """Map DiffSynth/PEFT LoRA key to ComfyUI canonical key.

    Returns: (mapped_key, module_base_or_none, role['down'|'up'|'alpha'|'other'])
    """
    cleaned = key
    changed = True
    while changed:
        changed = False
        for prefix in strip_prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True

    if key_prefix and not cleaned.startswith(key_prefix):
        cleaned = f"{key_prefix}{cleaned}"

    for cand in (".lora_A.default.weight", ".lora_A.weight", ".lora_down.weight"):
        if cleaned.endswith(cand):
            base = cleaned[: -len(cand)]
            return f"{base}.{down_suffix}", base, "down"
    for cand in (".lora_B.default.weight", ".lora_B.weight", ".lora_up.weight"):
        if cleaned.endswith(cand):
            base = cleaned[: -len(cand)]
            return f"{base}.{up_suffix}", base, "up"
    for cand in (".alpha", f".{alpha_suffix}"):
        if cleaned.endswith(cand):
            base = cleaned[: -len(cand)]
            return f"{base}.{alpha_suffix}", base, "alpha"
    return cleaned, None, "other"


def convert_lora_safetensors_for_comfyui(
    src_path: Path,
    dst_path: Path,
    *,
    rank: int,
    alpha: float,
    model_profile_id: str,
    format_spec: dict[str, Any] | None = None,
    checkpoint_format: str | None = None,
    provenance: dict | None = None,
) -> dict[str, Any]:
    """Pure-Python streaming safetensors converter (P0-4: zero PyTorch dependency on server/).

    1. Remaps PEFT/DiffSynth LoRA tensor keys to ComfyUI format.
    2. Explicitly writes FP32 scalar `<module>.alpha` tensor (= alpha) for every down/up LoRA pair,
       eliminating ComfyUI's silent `alpha = rank` fallback (2x strength bug when rank=64, alpha=32).
    3. Runs post-write static verification asserting complete down/up/alpha triples.
    """
    fmt = format_spec or {}
    key_prefix = str(fmt.get("key_prefix", "diffusion_model."))
    strip_prefixes = tuple(fmt.get("strip_prefixes") or DEFAULT_STRIP_PREFIXES)
    down_suffix = str(fmt.get("down_suffix", "lora_down.weight"))
    up_suffix = str(fmt.get("up_suffix", "lora_up.weight"))
    alpha_suffix = str(fmt.get("alpha_suffix", "alpha"))
    write_alpha = bool(fmt.get("write_alpha_tensors", True))
    qwen = model_profile_id == QWEN_PROFILE
    extra_metadata = {}
    if qwen:
        if ((key_prefix, down_suffix, up_suffix, alpha_suffix) !=
                ("transformer.", "lora_down.weight", "lora_up.weight", "alpha")
                or not write_alpha or checkpoint_format != native_lora.QWEN_FORMAT):
            raise ServiceError(409, "Qwen 的原生权重或 ComfyUI 发布格式不兼容")
        strip_prefixes = ()  # Strict native keys start with transformer_blocks, no wrapper.
        extra_metadata = native_lora.validate(src_path, rank, alpha, expected=provenance)
        if provenance:
            extra_metadata.update({k: v for k, v in provenance.items() if k != "target_modules"})
        extra_metadata.update({
            "base_model_url": "https://huggingface.co/Qwen/Qwen-Image-2.1",
            "base_model_license_url": "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE",
        })

    with src_path.open("rb") as src_f:
        raw_len = src_f.read(8)
        if len(raw_len) != 8:
            raise ServiceError(400, f"无效的 safetensors 文件（头部不足 8 字节）：{src_path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 128 * 1024 * 1024:
            raise ServiceError(400, f"无效的 safetensors 头部长度：{header_len}")
        header = json.loads(src_f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        orig_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
        if orig_meta.get("model_profile_id", model_profile_id) != model_profile_id:
            raise ServiceError(409, "Checkpoint 元数据中的模型与训练任务不一致")
        # Historical H3 images can predate explicit format metadata.
        version = orig_meta.get("format_version", LEGACY.capabilities.checkpoint_format if model_profile_id == LEGACY.id else None)
        if checkpoint_format and version != checkpoint_format:
            raise ServiceError(409, "Checkpoint 格式版本与训练任务不一致")
        new_metadata = {
            **{str(k): str(v) for k, v in orig_meta.items()},
            **extra_metadata,
            "lora_rank": str(rank),
            "lora_alpha": str(alpha),
            "model_profile_id": model_profile_id,
            "comfyui_converted": "true",
        }

        tensors_to_write: list[tuple[str, str, list[int], bytes]] = []
        down_bases: set[str] = set()
        up_bases: set[str] = set()
        alpha_bases: set[str] = set()

        for orig_key, info in header.items():
            if orig_key == "__metadata__":
                continue
            start_off, end_off = info["data_offsets"]
            src_f.seek(data_offset + start_off)
            raw_bytes = src_f.read(end_off - start_off)
            mapped_key, base, role = _normalize_lora_tensor_key(
                orig_key,
                key_prefix=key_prefix,
                strip_prefixes=strip_prefixes,
                down_suffix=down_suffix,
                up_suffix=up_suffix,
                alpha_suffix=alpha_suffix,
            )
            if role == "down" and base:
                down_bases.add(base)
            elif role == "up" and base:
                up_bases.add(base)
            elif role == "alpha" and base:
                # Overwrite any existing alpha tensor with authoritative target alpha
                alpha_bases.add(base)
                raw_bytes = struct.pack("<f", float(alpha))
                info = {"dtype": "F32", "shape": []}
            tensors_to_write.append((mapped_key, str(info["dtype"]), list(info["shape"]), raw_bytes))

    paired_bases = down_bases & up_bases
    if not paired_bases:
        raise ServiceError(400, "源 Checkpoint 中未检测到有效的 LoRA down/up 权重对，无法发布")

    if write_alpha:
        alpha_bytes = struct.pack("<f", float(alpha))
        for base in sorted(paired_bases):
            if base not in alpha_bases:
                tensors_to_write.append((f"{base}.{alpha_suffix}", "F32", [], alpha_bytes))
                alpha_bases.add(base)

    # Sort keys deterministically and assemble safetensors binary layout
    tensors_to_write.sort(key=lambda item: item[0])
    out_header: dict[str, Any] = {"__metadata__": new_metadata}
    cursor = 0
    for key, dtype, shape, payload in tensors_to_write:
        if key in out_header:
            raise ServiceError(409, f"LoRA 转换后的权重键重复：{key}")
        end = cursor + len(payload)
        out_header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, end]}
        cursor = end

    header_bytes = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if qwen:
        header_bytes += b" " * (-len(header_bytes) % 8)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".safetensors.tmp")
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(header_bytes)))
            out_f.write(header_bytes)
            for _, _, _, payload in tensors_to_write:
                out_f.write(payload)
            out_f.flush()
            os.fsync(out_f.fileno())
        if qwen:
            native_lora.validate(tmp_path, rank, alpha, published=True, expected=provenance)
        os.replace(tmp_path, dst_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Mandatory post-write static completeness verification
    verify_result = verify_comfyui_lora_safetensors(
        dst_path,
        expected_alpha=float(alpha) if write_alpha else None,
        down_suffix=down_suffix,
        up_suffix=up_suffix,
        alpha_suffix=alpha_suffix,
    )
    return {
        **verify_result,
        "file_size_bytes": dst_path.stat().st_size,
        "sha256": file_hash(dst_path),
    }


def verify_comfyui_lora_safetensors(
    path: Path,
    *,
    expected_alpha: float | None,
    down_suffix: str = "lora_down.weight",
    up_suffix: str = "lora_up.weight",
    alpha_suffix: str = "alpha",
) -> dict[str, Any]:
    """Static verification reading back the converted safetensors and validating every down/up/alpha triple."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        downs: set[str] = set()
        ups: set[str] = set()
        alphas: dict[str, float] = {}

        for key, info in header.items():
            if key == "__metadata__":
                continue
            if key.endswith(f".{down_suffix}"):
                downs.add(key[: -(len(down_suffix) + 1)])
            elif key.endswith(f".{up_suffix}"):
                ups.add(key[: -(len(up_suffix) + 1)])
            elif key.endswith(f".{alpha_suffix}"):
                base = key[: -(len(alpha_suffix) + 1)]
                s_off, e_off = info["data_offsets"]
                f.seek(data_offset + s_off)
                raw = f.read(e_off - s_off)
                val = struct.unpack("<f", raw)[0] if info["dtype"] == "F32" else float("nan")
                alphas[base] = val

    if downs != ups or not downs:
        raise ServiceError(500, f"转换后的 LoRA 校验失败：down({len(downs)}) 与 up({len(ups)}) 数量不匹配")
    if expected_alpha is not None:
        missing_alpha = downs - set(alphas.keys())
        if missing_alpha:
            raise ServiceError(500, f"转换后的 LoRA 缺少 .alpha 张量（共缺 {len(missing_alpha)} 层）")
        for base, val in alphas.items():
            if abs(val - expected_alpha) > 1e-4:
                raise ServiceError(500, f"层 {base} 的 .alpha 校验异常：期望 {expected_alpha}，实际 {val}")

    return {
        "layer_pairs": len(downs),
        "alpha_verified": expected_alpha is not None,
        "metadata": header.get("__metadata__", {}),
    }


class LoraAssetService:
    """Publishes checkpoints into formal ComfyUI-verified LoRA assets and manages checkpoint pruning."""

    def __init__(self, settings: Settings, training: TrainingService) -> None:
        self.settings = settings
        self.training = training

    def _job_directory(self, job_id: str, step: int) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or step < 0:
            raise ServiceError(409, "无效的 Checkpoint 归属")
        return self.settings.train_work_root.resolve() / "jobs" / job_id

    def _publication_marker(self, job_id: str, step: int) -> Path:
        """The Agent checks this directory before deleting, clipping or resuming jobs."""
        directory = self._job_directory(job_id, step) / ".published-checkpoints"
        marker = directory / f"{step}.lock"
        if marker.resolve() != marker or is_link(directory) or is_link(marker):
            raise ServiceError(409, "Checkpoint 保护路径不安全")
        directory.mkdir(exist_ok=True)
        return marker

    def restore_publication_markers(self, job_id: str | None = None) -> None:
        """Rebuild missing Agent markers for pre-upgrade publications on the shared volume."""
        for owner, step in self.training.lora_checkpoints.published_steps(job_id):
            try:
                marker = self._publication_marker(owner, step)
                if not marker.is_file():
                    marker.touch(exist_ok=False)
            except (OSError, RuntimeError, ServiceError) as exc:
                # An unavailable mount blocks this job's resume, not the rest of the workbench.
                if job_id is not None:
                    raise ServiceError(409, "无法恢复已发布 Checkpoint 的保护标记，已阻止续训") from exc
                logger.warning("Cannot restore published checkpoint marker for %s step %s", owner, step, exc_info=True)

    def publish_from_checkpoint(
        self,
        *,
        checkpoint_id: str,
        name: str,
        version: str = "v1",
        trigger_word: str | None = None,
        recommended_weight: float = 0.85,
        cover_sample_id: str | None = None,
        tags: list[str] | None = None,
        notes: str = "",
        link_to_comfyui: bool = False,
        comfyui_format_spec: dict[str, Any] | None = None,
        resolve_format: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        with self.training.resource_lock, ExitStack() as rollback:
            ckpt = self.training.lora_checkpoints.get(checkpoint_id)
            if not ckpt:
                raise ServiceError(404, "指定的 Checkpoint 不存在")
            if ckpt["published_once"]:
                raise ServiceError(409, "该 Checkpoint 已发布过 LoRA，不能重复发布")
            if ckpt["is_pruned"]:
                raise ServiceError(400, "该 Checkpoint 磁盘文件已被清理，无法发布")
            job = self.training.train_jobs.get(ckpt["job_id"])
            if not job:
                raise ServiceError(404, "关联训练任务不存在")
            if job["model_profile_id"] == MOSS_PROFILE:
                raise ServiceError(409, "MOSS-Image-Base 暂不支持发布到 ComfyUI，请直接使用原生 Checkpoint 评测")
            if job["retry_count"] and job["status"] in ("queued", "running"):
                raise ServiceError(409, "正在原地续训，请等待任务结束后再发布")
            src_file = checkpoint_file(self.settings.train_work_root, ckpt)
            if not src_file.is_file():
                raise ServiceError(404, f"Checkpoint 权重文件不存在：{src_file}")
            if job["spec"].get("comfyui_lora_format"):
                comfyui_format_spec = job["spec"]["comfyui_lora_format"]
            elif resolve_format:
                comfyui_format_spec = resolve_format(job["model_profile_id"])
            if not comfyui_format_spec and job["model_profile_id"] != LEGACY.id:
                raise ServiceError(409, "该模型缺少可用的 LoRA 发布格式")

            rank, alpha = checkpoint_parameters(job)
            provenance = None
            if job["model_profile_id"] == QWEN_PROFILE:
                model = self.training.local_models.get(job["model_id"])
                provenance = native_lora.provenance(job, ckpt)
                if (not model or model["model_profile_id"] != QWEN_PROFILE
                        or model["revision_sha256"] != provenance["model_revision_sha256"]):
                    raise ServiceError(409, "Qwen 基座版本与原训练任务不一致")

            resolved_trigger = trigger_word
            if resolved_trigger is None:
                ds = self.training.exported_datasets.get(job["dataset_id"])
                resolved_trigger = ds["trigger_word"] if ds else ""

            asset_id = make_id("lora")
            slug = _safe_slug(name, version)
            dest_dir = self.settings.lora_assets_root / asset_id
            dest_file = dest_dir / f"{slug}.safetensors"

            # The marker covers the Agent's destructive operations before the DB commit.
            marker = self._publication_marker(job["id"], ckpt["step"])
            try:
                marker.touch(exist_ok=False)
            except FileExistsError as exc:
                raise ServiceError(409, "该 Checkpoint 已受发布保护，请核对发布记录") from exc
            rollback.callback(marker.unlink, missing_ok=True)
            source_stat = src_file.stat()
            if source_stat.st_size != ckpt["file_size_bytes"] or file_hash(src_file) != ckpt["sha256"]:
                raise ServiceError(409, "Checkpoint 文件与记录不一致，无法发布")
            dest_dir.mkdir(parents=True, exist_ok=False)
            rollback.callback(dest_dir.rmdir)
            rollback.callback(dest_file.unlink, missing_ok=True)

            # Mandatory P0-4 format conversion & .alpha injection + post-write static verification
            convert_meta = convert_lora_safetensors_for_comfyui(
                src_file,
                dest_file,
                rank=rank,
                alpha=alpha,
                model_profile_id=job["model_profile_id"],
                format_spec=comfyui_format_spec,
                checkpoint_format=job["spec"].get("checkpoint_format"),
                provenance=provenance,
            )
            after = src_file.stat()
            if (not os.path.samestat(source_stat, after) or source_stat.st_size != after.st_size
                    or source_stat.st_mtime_ns != after.st_mtime_ns):
                raise ServiceError(409, "Checkpoint 文件与记录不一致，无法发布")

            comfyui_link_path: str | None = None
            if link_to_comfyui:
                comfyui_link_path = self._create_comfyui_link(dest_file, dest_file.name)
                rollback.callback(Path(comfyui_link_path).unlink, missing_ok=True)

            try:
                asset = self.training.lora_assets.create(
                    {
                        "id": asset_id,
                        "name": name,
                        "version": version,
                        "trigger_word": resolved_trigger,
                        "base_model_id": job["model_id"],
                        "model_profile_id": job["model_profile_id"],
                        "source_job_id": job["id"],
                        "source_checkpoint_id": ckpt["id"],
                        "dataset_id": job["dataset_id"],
                        "rank": rank,
                        "alpha": alpha,
                        "recommended_weight": recommended_weight,
                        "file_path": str(dest_file),
                        "comfyui_link_path": comfyui_link_path,
                        "file_size_bytes": convert_meta["file_size_bytes"],
                        "sha256": convert_meta["sha256"],
                        "cover_sample_id": cover_sample_id,
                        "tags": tags or [],
                        "notes": notes,
                        "status": "active",
                    }
                )
            except sqlite3.IntegrityError as exc:
                raise ServiceError(409, "Checkpoint 发布冲突，请检查已有发布记录和封面") from exc
            rollback.pop_all()
            return {**asset, "verification": convert_meta}

    def _create_comfyui_link(self, archive_file: Path, filename: str) -> str:
        if self.settings.comfyui_loras_dir is None:
            raise ServiceError(400, "尚未配置 COMFYUI_LORAS_DIR，无法硬链接推送到 ComfyUI")
        target_dir = self.settings.comfyui_loras_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        link_path = target_dir / filename
        try:
            try:
                os.link(archive_file, link_path)
            except FileExistsError:
                raise
            except OSError:
                # Cross-volume exports may require a copy. Never replace an existing user file.
                with archive_file.open("rb") as src, link_path.open("xb") as target:
                    try:
                        shutil.copyfileobj(src, target)
                        target.flush()
                    except OSError:
                        target.close()
                        link_path.unlink(missing_ok=True)
                        raise
        except FileExistsError as exc:
            raise ServiceError(409, "ComfyUI 目标文件已存在，请更换名称或版本") from exc
        return str(link_path)

    def toggle_comfyui_link(self, asset_id: str, enable: bool) -> dict[str, Any]:
        asset = self.training.lora_assets.get(asset_id)
        if not asset:
            raise ServiceError.not_found("LoRA 资产")
        if enable:
            src = Path(asset["file_path"])
            if not src.is_file():
                raise ServiceError(404, "归档权重文件已缺失")
            if asset["comfyui_link_path"] and Path(asset["comfyui_link_path"]).is_file():
                return asset
            link_path = self._create_comfyui_link(src, src.name)
            return self.training.lora_assets.update(asset_id, {"comfyui_link_path": link_path})  # type: ignore[return-value]
        old_link = asset.get("comfyui_link_path")
        if old_link:
            Path(old_link).unlink(missing_ok=True)
        return self.training.lora_assets.update(asset_id, {"comfyui_link_path": None})  # type: ignore[return-value]

    def prune_unselected_checkpoints(self, job_id: str, keep_checkpoint_ids: list[str] | None = None) -> dict[str, Any]:
        with self.training.resource_lock:
            keep = set(keep_checkpoint_ids or [])
            checkpoints = self.training.lora_checkpoints.list(job_id)
            keep.update(c["id"] for c in checkpoints if c["published_once"])
            keep.update(self.training.lora_checkpoints.in_use(job_id, pruning=True))
            pruned_ids: list[str] = []
            freed_bytes = 0
            selected = [
                (c["id"], checkpoint_file(self.settings.train_work_root, c)) for c in checkpoints
                if not c["is_pruned"] and c["id"] not in keep
            ]
            for checkpoint_id, fpath in selected:
                if fpath.is_file():
                    freed_bytes += fpath.stat().st_size
                    fpath.unlink(missing_ok=True)
                pruned_ids.append(checkpoint_id)

            self.training.lora_checkpoints.mark_pruned(pruned_ids)
            return {"pruned_count": len(pruned_ids), "freed_bytes": freed_bytes, "kept_ids": sorted(keep)}

    def delete_assets_for_job(self, job_id: str) -> tuple[list[str], int]:
        """Cascade-delete all formal LoRA assets (ComfyUI links + archived files + DB rows) produced by a train job."""
        self.training.lora_checkpoints.check_protection(job_id)
        assets = self.training.lora_assets.list_by_job(job_id)
        deleted_ids: list[str] = []
        freed_bytes = 0
        assets_root = self.settings.lora_assets_root.resolve()

        for asset in assets:
            comfy_link = asset.get("comfyui_link_path")
            if comfy_link:
                try:
                    Path(comfy_link).unlink(missing_ok=True)
                except OSError:
                    pass

            file_path = Path(asset["file_path"])
            asset_dir = file_path.parent
            try:
                resolved_dir = asset_dir.resolve()
                if resolved_dir.parent == assets_root and resolved_dir.is_dir():
                    for item in resolved_dir.rglob("*"):
                        if item.is_file() or item.is_symlink():
                            try:
                                freed_bytes += item.lstat().st_size
                            except OSError:
                                pass
                    shutil.rmtree(resolved_dir, ignore_errors=True)
                elif file_path.is_file():
                    freed_bytes += file_path.stat().st_size
                    file_path.unlink(missing_ok=True)
            except OSError:
                pass

            self.training.lora_assets.delete(asset["id"])
            deleted_ids.append(asset["id"])

        return deleted_ids, freed_bytes


class LoraAssetDataService(TrainingTableService):
    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute(
                """
                INSERT INTO lora_assets (
                    id, name, version, trigger_word, base_model_id, model_profile_id,
                    source_job_id, source_checkpoint_id, dataset_id, rank, alpha,
                    recommended_weight, file_path, comfyui_link_path, file_size_bytes,
                    sha256, cover_sample_id, tags_json, notes, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["name"],
                    record.get("version", "v1"),
                    record.get("trigger_word", ""),
                    record["base_model_id"],
                    record["model_profile_id"],
                    record.get("source_job_id"),
                    record.get("source_checkpoint_id"),
                    record.get("dataset_id"),
                    int(record["rank"]),
                    float(record["alpha"]),
                    float(record.get("recommended_weight", 0.85)),
                    record["file_path"],
                    record.get("comfyui_link_path"),
                    int(record["file_size_bytes"]),
                    record["sha256"],
                    record.get("cover_sample_id"),
                    json.dumps(record.get("tags", []), ensure_ascii=False),
                    record.get("notes", ""),
                    record.get("status", "active"),
                    now,
                    now,
                ),
            )
            # Read the response in the publication transaction. A second connection failing after
            # commit must not trigger service cleanup of an already published file and marker.
            row = conn.execute("SELECT * FROM lora_assets WHERE id = ?", (record["id"],)).fetchone()
            asset = decode_json_fields(row, ("tags_json",))
            conn.commit()
        return asset  # type: ignore[return-value]

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM lora_assets WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM lora_assets ORDER BY created_at DESC").fetchall()
        return [decode_json_fields(r, ("tags_json",)) for r in rows]

    def get(self, asset_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute("SELECT * FROM lora_assets WHERE id = ?", (asset_id,)).fetchone()
        return decode_json_fields(row, ("tags_json",)) if row else None

    def list_by_job(self, job_id: str) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lora_assets WHERE source_job_id = ? ORDER BY created_at DESC",
                (job_id,),
            ).fetchall()
        return [decode_json_fields(r, ("tags_json",)) for r in rows]

    def delete(self, asset_id: str) -> bool:
        with self.training._connect() as conn:
            cur = conn.execute("DELETE FROM lora_assets WHERE id = ?", (asset_id,))
            conn.commit()
            return cur.rowcount > 0

    def update(self, asset_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {
            "name",
            "version",
            "trigger_word",
            "recommended_weight",
            "comfyui_link_path",
            "cover_sample_id",
            "notes",
            "status",
        }
        fields: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k == "tags":
                fields.append("tags_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
            elif k in allowed:
                fields.append(f"{k} = ?")
                params.append(v)
        if not fields:
            return self.get(asset_id)
        fields.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(asset_id)
        with self.training._connect() as conn:
            cur = conn.execute(f"UPDATE lora_assets SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(asset_id)
