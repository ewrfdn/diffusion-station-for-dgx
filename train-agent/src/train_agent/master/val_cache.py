"""Host-only planning, publication and garbage collection for validation manifests."""
from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path

from ..models import PrecacheJobSpec, ValidationPromptItemSpec
from ..plugins.backends.val_cache import (
    MANIFEST_ID,
    entry_dir,
    input_digests,
    input_file,
    verify_entry,
    verify_manifest,
)
from ..sync import delete_managed_directory

logger = logging.getLogger(__name__)


def plan_embeddings(root: Path, spec: PrecacheJobSpec) -> tuple[list[dict], list[ValidationPromptItemSpec]]:
    """Reuse verified files, including successful entries from an interrupted job."""
    ready, missing = [], []
    seen: set[str] = set()
    for prompt in spec.prompts or ():
        key = prompt.encoding_key
        if key is None or key in seen:
            continue
        seen.add(key)
        directory = entry_dir(root, key)
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / ".verified"
        try:
            if marker.is_symlink():
                raise ValueError("Invalid receipt link")
            entry = json.loads(marker.read_text(encoding="utf-8"))
            if entry["encoding_key"] != key:
                raise ValueError("Wrong embedding receipt")
            verify_entry(root, entry)
        except (KeyError, TypeError, ValueError, OSError):
            missing.append(prompt)
        else:
            ready.append(entry)
    return ready, missing


def publish_manifest(val_dir: Path, spec: PrecacheJobSpec, cache_key: str, entries: list[dict]) -> int:
    if val_dir.is_symlink() or not MANIFEST_ID.fullmatch(val_dir.name):
        raise ValueError("Invalid v2 validation cache directory")
    data = {
        "version": 2,
        "feature_cache_id": spec.feature_cache_id,
        "cache_key": cache_key,
        "model_id": spec.model_id,
        "val_prompt_set_id": spec.val_prompt_set_id,
        "encoder_config": spec.encoder_config,
        "prompts": [p.model_dump() for p in spec.prompts or ()],
        "embeddings": entries,
    }
    image_bytes = sum(input_file(val_dir, sha).stat().st_size for sha in input_digests(data))
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    files = {"manifest.json": payload, ".verified": (hashlib.sha256(payload).hexdigest() + "\n").encode()}
    val_dir.mkdir(parents=True, exist_ok=True)
    (val_dir / ".verified").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=val_dir) as scratch:
        for name, content in files.items():
            tmp = Path(scratch) / name
            tmp.write_bytes(content)
            tmp.replace(val_dir / name)
    # Shared files are accounted per unique encoding, never charged once per manifest.
    return image_bytes + sum(map(len, files.values()))


def unreferenced_keys(root: Path, cache_id: str) -> set[str]:
    """Only consider entries of this manifest. An unreadable peer means defer GC."""
    try:
        current = verify_manifest(root / cache_id, check_files=False)
        keys = {e["encoding_key"] for e in current["embeddings"]}
        for other in root.glob("vc2_*"):
            if other.name != cache_id and other.is_dir() and keys:
                peer = verify_manifest(other, check_files=False)
                keys.difference_update(e["encoding_key"] for e in peer["embeddings"])
        return keys
    except (OSError, KeyError, ValueError, TypeError) as exc:
        logger.warning("Deferring shared embedding cleanup: %s", exc)
        return set()


def evict_entries(root: Path, keys: set[str]) -> tuple[list[str], int]:
    freed = 0
    evicted = []
    for key in sorted(keys):
        try:
            directory = entry_dir(root, key)
            _, size = delete_managed_directory(directory.parent, directory.name)
            freed += size
            evicted.append(key)
        except (ValueError, OSError) as exc:
            logger.warning("Could not remove unreferenced embedding %s: %s", key, exc)
    return evicted, freed
