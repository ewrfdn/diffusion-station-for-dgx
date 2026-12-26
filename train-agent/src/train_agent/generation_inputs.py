"""Host-only preparation of verified, per-run generation inputs. No torch dependency."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from uuid import uuid4

from .config import AgentConfig
from .models import MAX_IMAGES_PER_PROMPT, GenerationItem
from .plugins.backends import val_cache
from .sync import sha256_file

ROUND_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}")
CACHE_RE = re.compile(r"vc2?_[A-Za-z0-9_-]{1,128}")


def run_key(run_token: str) -> str:
    if not run_token:
        raise ValueError("Missing generation run token")
    return hashlib.sha256(run_token.encode()).hexdigest()[:32]


def _safe(path: Path) -> Path:
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError(f"Unexpected linked generation path: {path.name}")
    return path


def run_dir(config: AgentConfig, token: str) -> Path:
    return _safe(config.paths.work_root / "generation" / "work" / run_key(token))


def inputs_dir(config: AgentConfig, token: str) -> Path:
    return _safe(config.paths.work_root / "generation" / "inputs" / run_key(token))


def state_dir(config: AgentConfig, token: str) -> Path:
    return _safe(config.paths.state_dir / "generation" / run_key(token))


def write_json(path: Path, data: dict) -> None:
    _safe(path.parent).mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _link_input(src: Path, dst: Path) -> None:
    if not _safe(src).is_file():
        raise ValueError(f"Missing generation input {src.name}")
    _safe(dst.parent).mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        raise
    except OSError:
        with dst.open("xb") as output, src.open("rb") as source:
            shutil.copyfileobj(source, output)


def _manifest(cache_root: Path, cache_id: str) -> dict:
    if not CACHE_RE.fullmatch(cache_id):
        raise ValueError("Invalid validation cache ID")
    root = _safe(cache_root / cache_id)
    if cache_id.startswith("vc2_"):
        return val_cache.verify_manifest(root)
    manifest = json.loads(_safe(root / "prompts.json").read_text("utf-8"))
    digest = hashlib.sha256(json.dumps(manifest["prompts"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if (manifest["feature_cache_id"] != cache_id or digest != manifest["prompts_sha256"]
            or _safe(root / ".verified").read_text("utf-8").strip() != digest
            or not _safe(root / "embeddings.pt").is_file()):
        raise ValueError("Legacy prompt manifest mismatch")
    return manifest


def stage_inputs(config: AgentConfig, token: str, cache_id: str, model_id: str,
                 asset: Path | None = None, asset_sha256: str | None = None) -> dict:
    """Export only the selected manifest, unique referenced entries and optional LoRA."""
    source = config.paths.val_cache_root
    manifest = _manifest(source, cache_id)
    if manifest["model_id"] != model_id:
        raise ValueError("Wrong model in validation manifest")
    parent = inputs_dir(config, token)
    cache = parent / "cache"
    files = [".verified", "manifest.json"] if cache_id.startswith("vc2_") else [
        ".verified", "prompts.json", "embeddings.pt",
    ]
    for name in files:
        _link_input(source / cache_id / name, cache / cache_id / name)
    for digest in val_cache.input_digests(manifest):
        _link_input(source / cache_id / "inputs" / digest, cache / cache_id / "inputs" / digest)
    for entry in manifest.get("embeddings", []):
        key = entry["encoding_key"]
        for name in (".verified", entry["file_sha256"] + ".pt"):
            _link_input(val_cache.entry_dir(source, key) / name, val_cache.entry_dir(cache, key) / name)
    if asset is not None:
        if not asset_sha256 or sha256_file(_safe(asset)) != asset_sha256:
            raise ValueError("LoRA weights checksum changed")
        _link_input(asset, parent / "asset.safetensors")
    # Pin a trusted hash outside the rsync tree, including the legacy tensor bundle.
    info = {
        "run_token": token, "val_cache_id": cache_id, "model_id": model_id,
        "manifest_sha256": val_cache.digest(manifest), "asset_sha256": asset_sha256,
        "legacy_sha256": sha256_file(cache / cache_id / "embeddings.pt") if cache_id.startswith("vc_") else None,
    }
    verify_inputs(config, info)
    return info


def verify_inputs(config: AgentConfig, body: dict) -> None:
    parent = inputs_dir(config, body["run_token"])
    cache = parent / "cache"
    cid = body["val_cache_id"]
    manifest = _manifest(cache, cid)
    if manifest["model_id"] != body["model_id"] or val_cache.digest(manifest) != body["manifest_sha256"]:
        raise ValueError("Transferred validation manifest mismatch")
    encoder = manifest.get("encoder_config", {})
    profile = encoder.get("model_profile_id", val_cache.LEGACY_PROFILE)
    if profile != val_cache.LEGACY_PROFILE:
        val_cache.prompt_fields(profile, encoder)
        model_id = body["model_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model_id):
            raise ValueError("Invalid generation model ID")
        root = config.paths.model_root / model_id
        revision = _safe(root / ".verified").read_text().strip()
        registered = json.loads(_safe(root / "manifest.json").read_bytes())
        if (not revision or revision != encoder.get("model_revision_sha256")
                or registered.get("model_profile_id") != profile or registered.get("revision_sha256") != revision):
            raise ValueError("Generation model profile or revision changed")
    if cid.startswith("vc_") and sha256_file(cache / cid / "embeddings.pt") != body["legacy_sha256"]:
        raise ValueError("Transferred embedding bundle mismatch")
    if body.get("asset_sha256") and sha256_file(_safe(parent / "asset.safetensors")) != body["asset_sha256"]:
        raise ValueError("Transferred LoRA mismatch")
    work = run_dir(config, body["run_token"])
    for subdir in ("requests", "decisions", "rounds"):
        _safe(work / subdir).mkdir(parents=True, exist_ok=True)


def runtime_script(folder: str, name: str) -> str:
    """Read one of the bundled generation modules from a checkout or installed wheel."""
    source = Path(__file__).resolve().parents[2] / "docker" / folder / name
    if not source.is_file():
        source = Path(sys.prefix) / "share/train-agent" / name
    return source.read_text(encoding="utf-8")


def generation_mounts(config: AgentConfig, token: str) -> list[str]:
    work = run_dir(config, token)
    return [
        f"{work / 'rounds'}:/workspace/generation/rounds:rw",
        f"{work / 'requests'}:/workspace/generation/requests:rw",
        f"{work / 'decisions'}:/workspace/generation/decisions:ro",
        f"{inputs_dir(config, token) / 'cache'}:/workspace/generation/cache:ro",
    ]


def prepare_round(config: AgentConfig, plan: dict) -> None:
    """Publish plan.json last. Never trust an output path supplied in a plan."""
    token = plan["run_token"]
    rid = plan["round_id"]
    if not ROUND_RE.fullmatch(rid) or plan["node_id"] != config.node_id:
        raise ValueError("Invalid round or node assignment")
    cache = inputs_dir(config, token) / "cache"
    manifest = _manifest(cache, plan["val_cache_id"])
    prompts = {p["index"]: p for p in manifest["prompts"]}
    entries = {e["encoding_key"]: e for e in manifest.get("embeddings", [])}
    # The coordinator includes this field only for batch plans, even with one candidate.
    count = plan.get("images_per_prompt")
    if "images_per_prompt" in plan:
        if type(count) is not int or not 1 <= count <= MAX_IMAGES_PER_PROMPT:
            raise ValueError("Invalid number of images per prompt")
        if plan.get("allow_seed_override") is not True or not plan["val_cache_id"].startswith("vc2_"):
            raise ValueError("Batch requires v2 evaluation inputs")
    root = _safe(run_dir(config, token) / "rounds" / rid)
    public = {
        "round_id": rid,
        "images": [{k: image[k] for k in ("generated_image_id", "retry_count", "prompt_index", "params_sha256")}
                   for image in plan["images"]],
    }
    ready = _safe(root / "plan.json")
    if ready.is_file():
        if json.loads(ready.read_text("utf-8")) != public:
            raise ValueError("Generation round already assigned with different inputs")
        return
    for name in ("input", "output"):
        _safe(root / name).mkdir(parents=True, exist_ok=True)
    seen = set()
    for image in plan["images"]:
        item = GenerationItem.model_validate({k: image[k] for k in GenerationItem.model_fields})
        gid = item.generated_image_id
        prompt = prompts.get(item.cache_index(count, plan.get("job_id")))
        if gid in seen or not prompt or val_cache.digest(item.params) != image["params_sha256"]:
            raise ValueError("Duplicate image ID or incompatible prompt snapshot")
        item.check_prompt(prompt["text"], prompt["seed"], allow_seed_override=plan.get("allow_seed_override") is True,
                          mode=prompt.get("mode"), image_sha256s=prompt.get("image_sha256s"))
        encoder = manifest.get("encoder_config", {})
        profile = encoder.get("model_profile_id", val_cache.LEGACY_PROFILE)
        if profile != val_cache.LEGACY_PROFILE:
            item.check_identity(
                runtime={k: encoder[k] for k in ("model_profile_id", "model_revision_sha256", "backend_id")},
                source={"cache_key": manifest["cache_key"]},
            )
        seen.add(gid)
        dest = _safe(root / "input" / gid)
        dest.mkdir(exist_ok=True)
        _safe(root / "output" / gid).mkdir(exist_ok=True)
        key = prompt.get("encoding_key")
        digest = None
        if key:
            entry = entries[key]
            digest = entry["file_sha256"]
            # Writable container mount: isolate the copy from the shared verified cache.
            src = val_cache.entry_dir(cache, key) / (digest + ".pt")
            dst = _safe(dest / "prompt.pth")
            if not dst.exists():
                with dst.open("xb") as out, src.open("rb") as data:
                    shutil.copyfileobj(data, out)
            if sha256_file(dst) != digest:
                raise ValueError("Invalid staged prompt tensor")
        write_json(dest / "params.json", {
            "version": 1, "round_id": rid, **item.model_dump(), "params_sha256": image["params_sha256"],
            "prompt_cache": {"file": "prompt.pth", "encoding_key": key, "sha256": digest},
        })
    write_json(ready, public)


def release_inputs(config: AgentConfig, run_token: str) -> None:
    """Only the isolated input export. Output/receipt cleanup requires durable server ACKs."""
    root = inputs_dir(config, run_token)
    if root.is_dir():
        shutil.rmtree(root)
