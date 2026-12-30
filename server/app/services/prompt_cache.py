"""Resolve a validation set into a v2 manifest, independent of the sampling settings."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.time import utc_now_iso
from . import image_conditioning
from .moss_image_base import PROFILE_ID as MOSS_PROFILE
from .training_profiles import require
from .val_prompt_cache_items import register_manifest


def digest(value) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@lru_cache(maxsize=2048)
def _content_hash(path: Path, stamp: tuple[int, ...]) -> str:
    return file_hash(path)


def _component_hash(model_root: Path, name: str, registered: dict) -> str:
    directory = model_root / "files" / name
    leaves = []
    for file in sorted(directory.rglob("*")):
        if file.is_symlink() or not file.is_file():
            continue
        stat = file.stat()
        # Older registrations can omit per-file hashes. Digest those once per
        # file version instead of treating a matching byte count as a hit.
        rel = file.relative_to(model_root).as_posix()
        item = registered.get(rel, {})
        checksum = item.get("sha256") if item.get("size") == stat.st_size else None
        if not checksum:
            checksum = _content_hash(file, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
        leaves.append((rel, checksum))
    if not leaves:
        raise ServiceError(409, f"找不到验证词编码组件 {name}，请检查本地模型目录")
    return digest(leaves)


def encoder_config(model, image, precision, profile):
    require(profile, "text_encoder_precision", precision, profile.capabilities.text_encoder_precisions)
    root = Path(model["mount_dir"])
    try:
        manifest = root / "manifest.json"
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"] if manifest.is_file() else []
        registered = {entry["rel_path"]: entry for entry in files}
        encoder = _component_hash(root, "text_encoder", registered)
        # Keep the manifest v2 field name, but bind it to the actual text preprocessor.
        component = "tokenizer" if profile.id == MOSS_PROFILE else "processor"
        processor = _component_hash(root, component, registered)
    except (OSError, ValueError, KeyError) as exc:
        raise ServiceError(409, f"无法读取模型编码组件：{exc}") from exc
    return {
        "encoding_version": profile.capabilities.encoding_version,
        "model_revision_sha256": model["revision_sha256"],
        "model_profile_id": model["model_profile_id"],
        "backend_id": image["backend_id"],
        "image_digest": image.get("encoder_image_digest") or image["image_digest"],
        "cache_schema_version": image["cache_schema_version"],
        "text_encoder_precision": precision,
        "compute_dtype": "bf16" if precision == "bf16" else "fp16",
        "output_dtype": "bf16",
        "encoder_sha256": encoder,
        "processor_sha256": processor,
    }


def _read_receipt(root, key):
    directory = root / "_entries" / key[:2] / key
    try:
        marker = directory / ".verified"
        if directory.resolve() != directory or marker.is_symlink():
            return None
        receipt = json.loads(marker.read_text(encoding="utf-8"))
        sha = receipt["file_sha256"]
        if receipt["encoding_key"] != key or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            return None
        path = directory / f"{sha}.pt"
        stat = path.stat()
        if path.is_symlink() or stat.st_size != receipt["file_bytes"] or stat.st_size <= 0:
            return None
        if _content_hash(path, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)) != sha:
            return None
        return receipt
    except (KeyError, TypeError, ValueError, OSError):
        return None


def _manifest_set_id(set_id, snapshot, trigger_word):
    """The v2 Agent uses its set ID to namespace manifests, never to look up a Server collection.

    Different templates may render identical prompts. Bind their provenance to the manifest,
    while the individual embeddings stay keyed only by the actual encoder inputs. Keeping the
    unmodified ID for literal prompts also lets existing v2 manifests remain valid.
    """
    # Changing aspect ratios creates a new manifest, never a new text embedding.
    # All pre-upgrade text manifests are 16:9. Retain their IDs and raw snapshots.
    if any(p.get("aspect_ratio", "16:9") != "16:9" for p in snapshot):
        sources = [(p["source_text"], p["use_trigger"], p.get("aspect_ratio", "auto")) for p in snapshot]
        return f"{set_id}_{digest([trigger_word, sources])}"
    if not any(p.get("use_trigger") for p in snapshot):
        return set_id
    sources = [(p["source_text"], p["use_trigger"]) for p in snapshot]
    return f"{set_id}_{digest([trigger_word, sources])}"


def _snapshot_item(item, trigger_word, *, visual):
    source = text = item["prompt_text"]
    use_trigger = bool(item.get("use_trigger"))
    if use_trigger and trigger_word:
        # Use the separator from the dataset export. Match a whole prefix only, so e.g.
        # 'ink' does not suppress the requested trigger for 'inkwell on a desk'.
        word = trigger_word.rstrip("，,").rstrip()
        if not word:
            raise ServiceError(422, "触发词不能只有逗号")
        cleaned = source.strip()
        rest = cleaned[len(word):].lstrip()
        if not (cleaned.startswith(word) and (not rest or rest.startswith(("，", ",")))):
            separator = "" if trigger_word.endswith(("，", ",")) else "，"
            text = f"{trigger_word}{separator}{cleaned}"
    if len(text) > 4000:
        raise ServiceError(422, f"第 {item['sort_order'] + 1} 条验证词加上触发词后超过 4000 字符，请缩短后重试")
    return {
        "index": item["sort_order"], "label": item["label"], "seed": item["seed"],
        "text": text, "source_text": source, "use_trigger": use_trigger,
        **({} if visual else {"aspect_ratio": item.get("aspect_ratio", "auto")}),
        **image_conditioning.snapshot(item, image=visual),
    }


def _intact(cache, prompts, config, receipts):
    directory = Path(cache["mount_dir"])
    try:
        if any(p.is_symlink() for p in (directory, directory / "manifest.json", directory / ".verified")):
            return False
        data = (directory / "manifest.json").read_bytes()
        manifest = json.loads(data)
        return (
            hashlib.sha256(data).hexdigest() == (directory / ".verified").read_text().strip()
            and manifest["version"] == 2
            and manifest["feature_cache_id"] == cache["id"]
            and manifest["encoder_config"] == config
            and manifest["model_id"] == cache["model_id"]
            and manifest["val_prompt_set_id"] == _manifest_set_id(
                cache["val_prompt_set_id"], cache["prompts_snapshot"], cache.get("trigger_word"),
            )
            and manifest["cache_key"] == cache["cache_key"]
            and manifest["prompts"] == prompts
            and image_conditioning.intact(directory, prompts)
            and len(manifest["embeddings"]) == len(receipts)
            and {r["encoding_key"]: r for r in manifest["embeddings"]} == receipts
        )
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _encoded_prompts(snapshot, config):
    prompts = []
    for item in snapshot:
        extra = image_conditioning.fields(item)
        if bool(extra) != ("image_conditioning" in config):
            raise ServiceError(409, "验证词与图像编码配置不匹配")
        kind = "val_image_embedding_v1" if extra else "val_embedding_v2"
        key = digest({"kind": kind, "text": item["text"], "encoder": config, **extra})
        # Aspect ratio, trigger and source text are not encoder inputs.
        wire = {k: item[k] for k in ("index", "label", "text", "seed")}
        prompts.append({**wire, **extra, "encoding_key": key})
    return prompts


def selected_manifest_config(settings, cache, model, image, profile, *, sampling=None, frozen=None):
    """Verify the exact v2 snapshot selected by the caller, even after edits to its source set."""
    config = encoder_config(model, image, cache["text_encoder_precision"], profile)
    if any(p.get("image_sha256s") for p in cache["prompts_snapshot"]):
        config["image_conditioning"] = frozen or image_conditioning.config_for(
            profile, cache["text_encoder_precision"], sampling,
        )
    prompts = _encoded_prompts(cache["prompts_snapshot"], config)
    root = settings.train_work_root / "val-cache"
    keys = {p["encoding_key"] for p in prompts}
    receipts = {key: _read_receipt(root, key) for key in keys}
    if (
        Path(cache["mount_dir"]) != root / cache["id"]
        or not all(receipts.values())
        or not _intact(cache, prompts, config, receipts)
    ):
        if "image_conditioning" in config:
            raise ServiceError(409, "图像缓存失效或与尺寸、负向条件、模型或镜像不匹配，请自动准备缓存")
        raise ServiceError(409, "验证词缓存已失效或与当前模型、镜像不匹配，请检查缓存和镜像版本")
    return config


def resolve_manifest(training, agent, settings, *, set_id, model, image, precision, profile,
                     reuse_only=False, sampling=None, trigger_word=""):
    require(profile, "task", "precache_val", profile.capabilities.tasks)
    config = encoder_config(model, image, precision, profile)
    with training.resource_lock:
        current = training.val_prompt_sets.get(set_id)
        if not current or not current["items"]:
            raise ServiceError(404, "验证词集合不存在或为空")
        visual = current.get("kind") == "image"
        if visual:
            config["image_conditioning"] = image_conditioning.config_for(profile, precision, sampling)
            image_conditioning.require_support(agent)
        trigger_word = trigger_word.strip() if any(i.get("use_trigger") for i in current["items"]) else ""
        snapshot = [_snapshot_item(i, trigger_word, visual=visual) for i in current["items"]]
        manifest_set_id = _manifest_set_id(set_id, snapshot, trigger_word)
        prompts = _encoded_prompts(snapshot, config)
        items = [{k: p[k] for k in ("index", "label", "seed", "encoding_key")} for p in prompts]
        fingerprint = digest({"set_id": manifest_set_id, "model_id": model["id"], "items": items})
        cache_id = "vc2_" + fingerprint[:24]
        cache = {
            "id": cache_id,
            "val_prompt_set_id": set_id,
            "trigger_word": trigger_word,
            "cache_key": "vpm2_" + fingerprint,
            "model_id": model["id"],
            "backend_id": image["backend_id"],
            "prompts_snapshot": snapshot,
            "mount_dir": str(settings.train_work_root / "val-cache" / cache_id),
        }
        keys = {p["encoding_key"] for p in prompts}
        receipts = {key: _read_receipt(settings.train_work_root / "val-cache", key) for key in keys}
        verified = {key for key, receipt in receipts.items() if receipt}
        if reuse_only and verified != keys:
            raise ServiceError(409, "含未编码或已失效的提示词，请手动补算缓存")
        job_id = make_id("valcache")
        selected, hits, missing = register_manifest(
            training,
            cache=cache,
            prompt_set=current,
            prompts=prompts,
            encoder=config,
            image=image,
            job_id=job_id,
            now=utc_now_iso(),
            ready=verified == keys and _intact(cache, prompts, config, receipts),
            verified=verified,
        )
        if selected == job_id:
            spec = {
                "job_id": job_id,
                "feature_cache_id": cache_id,
                "cache_type": "val_prompt",
                "backend_id": image["backend_id"],
                "model_profile_id": model["model_profile_id"],
                "target_nodes": ["spark-0"],
                "val_prompt_set_id": manifest_set_id,
                "prompts": prompts,
                "encoder_config": config,
                "reuse_only": reuse_only,
                "model_id": model["id"],
                "model_revision_sha256": model["revision_sha256"],
                "text_encoder_precision": precision,
                "cache_schema_version": image["cache_schema_version"],
                "trainer_image": {
                    "id": image["id"],
                    "image_ref": image["image_ref"],
                    "expected_digest": image["image_digest"],
                },
                "callback_url": f"{settings.train_callback_base_url}/api/internal/training/events",
                "callback_token": settings.effective_train_agent_token,
            }
            try:
                if visual:
                    image_conditioning.stage(training, cache)
                agent_state = agent.submit_precache_job(spec)
                training.precache_jobs.apply_state(job_id, agent_state)
            except ServiceError as exc:
                training.precache_jobs.apply_state(
                    job_id,
                    {
                        "status": "failed",
                        "error_code": "AGENT_UNAVAILABLE",
                        "error_detail": str(exc),
                    },
                )
                raise
        return (
            {
                "reused": selected is None,
                "feature_cache": training.feature_caches.get(cache_id),
                "precache_job": training.precache_jobs.get(selected) if selected else None,
                "reused_count": hits,
                "missing_count": missing,
            },
            current,
            config,
        )
