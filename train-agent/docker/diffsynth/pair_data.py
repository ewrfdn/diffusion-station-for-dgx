"""A sample is one ordered pair, independent of how feature encoding was distributed."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

from contract_sdk import sha256_file


def _verified(path: Path, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe Flow-DPO input: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Flow-DPO digest mismatch: {path}")
    return data


def _conditions(sample):
    import torch

    if (not isinstance(sample, (tuple, list)) or len(sample) != 3
            or not all(isinstance(value, dict) for value in sample)):
        raise ValueError("Expected an H3 (shared, positive, negative) feature tuple")
    shared, positive, _ = sample
    inputs = {**shared, **positive}
    if ("input_latents" in positive or "first_frame_latents" in inputs or inputs.get("noise_scale", 1) != 1
            or inputs.get("num_reference_rows", 0) or inputs.get("reference_latents")):
        raise ValueError("Expected text-to-image features without reference rows or noise scaling")
    z, text = shared["input_latents"], inputs["prompt_embeds"]
    if (z.ndim != 5 or tuple(z.shape[:3]) != (1, 24, 1) or any(n < 2 or n % 2 for n in z.shape[-2:])
            or text.ndim != 2 or text.shape[1] != 5120 or not text.shape[0]):
        raise ValueError("Unexpected H3 latent or prompt embedding shape")
    nt, ni = len(text), z.shape[-2] * z.shape[-1] // 4
    sizes = {"position_ids": (1, nt + ni, 3), "token_tags": (nt + ni,),
             "image_indices": (ni,), "text_indices": (nt,)}
    for key, shape in sizes.items():
        expected_type = torch.float64 if key == "position_ids" else torch.int64
        if inputs[key].shape != shape or inputs[key].dtype != expected_type:
            raise ValueError(f"Incorrect H3 packed sequence: {key}")
    if (not torch.equal(inputs["text_indices"], torch.arange(nt))
            or not torch.equal(inputs["image_indices"], torch.arange(nt, nt + ni))):
        raise ValueError("H3 indices do not match the packed text and image positions")
    if not all(t.is_floating_point() and torch.isfinite(t).all() for t in (z, text, inputs["position_ids"])):
        raise ValueError("Expected finite H3 data")
    return z, text, [inputs[key] for key in sizes]


def _validate_pair(chosen, rejected, conditions=_conditions):
    import torch

    c, ct, ci = conditions(chosen)
    r, rt, ri = conditions(rejected)
    if c.shape != r.shape or c.dtype != r.dtype:
        raise ValueError("Mismatched latent geometry or precision")
    if ct.shape != rt.shape or ct.dtype != rt.dtype or any(not torch.equal(a, b) for a, b in zip(ci, ri)):
        raise ValueError("Mismatched text and packed sequence")
    # The same caption can be independently encoded on two different Sparks.
    if not torch.equal(ct, rt) and not torch.allclose(ct.float(), rt.float(), rtol=0.02, atol=0.01):
        raise ValueError("Different prompt embeddings within one pair")


def _latent_mask(path, entry, pair, shape):
    """Align the soft PNG with the encoded image, then average each 16x16 latent cell."""
    import torch
    from PIL import Image

    offset, size = entry["offset"], entry["size"]
    if type(offset) is not int or offset < 0 or type(size) is not int or not 0 < size <= 16 * 1024 * 1024:
        raise ValueError("Invalid mask byte range")
    with path.open("rb") as archive:
        archive.seek(offset)
        data = archive.read(size)
    if len(data) != size or hashlib.sha256(data).hexdigest() != pair["mask_sha256"]:
        raise ValueError("Mask image digest mismatch")
    h, w = shape
    with Image.open(io.BytesIO(data), formats=["PNG"]) as source:
        if (source.mode != "L" or source.size != (pair["width"], pair["height"])
                or source.is_animated or "transparency" in source.info or source.width * source.height > 4096 ** 2
                or max(source.size) > 8192 or source.getexif().get(274, 1) != 1):
            raise ValueError("Expected an original-size, single-frame grayscale PNG mask")
        # DiffSynth 7d490db3 ImageCropAndResize + torchvision center_crop. Both fixed
        # and dynamic resolutions use the same geometry after alignment.
        width, height = w * 16, h * 16
        scale = max(width / source.width, height / source.height)
        rw, rh = round(source.width * scale), round(source.height * scale)
        if Image.MAX_IMAGE_PIXELS and rw * rh > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Unsafe mask resize dimensions")
        left, top = round((rw - width) / 2), round((rh - height) / 2)
        resized = source.resize((rw, rh), Image.Resampling.BILINEAR)
        crop = resized.crop((left, top, left + width, top + height))
    # Floating-point BOX preserves fractional coverage even for a single dim pixel.
    grid = crop.convert("F").resize((w, h), Image.Resampling.BOX)
    mask = torch.frombuffer(bytearray(grid.tobytes()), dtype=torch.float32).view(1, 1, 1, h, w).div_(255)
    if not mask.any():
        raise ValueError("Empty mask after resize and center crop")
    return mask


class PairDataset:
    def __init__(self, cache_dir: Path, preference: dict, *, conditions=_conditions):
        self.conditions = conditions
        self.cache = cache_dir.resolve(strict=True)
        index = json.loads(_verified(Path(preference["index_path"]), preference["index_sha256"]))
        if (index.get("schema_version") != 1 or self.cache.name != preference["train_cache_id"]
                or any(index[key] != preference[key] for key in ("train_cache_id", "dataset_id", "cache_key"))
                or (self.cache / ".verified").read_text(encoding="utf-8").strip() != index["cache_key"]):
            raise ValueError("Flow-DPO cache identity mismatch")
        marker = json.loads((self.cache / ".precache.json").read_text(encoding="utf-8"))
        expected_purpose = "preference" if index["archived_csvs"] else None
        if (marker.get("dataset_purpose") != expected_purpose or marker["cache_key"] != index["cache_key"]
                or not index["csv_sha256"] or marker["csv_sha256"] != index["csv_sha256"]):
            raise ValueError("Incorrect Flow-DPO cache partitioning")
        # Legacy caches only persisted full-view hashes. The master reconstructed and verified those.
        for shard, digest in enumerate(index["csv_sha256"] if index["archived_csvs"] else []):
            csv_path = self.cache / f"metadata_shard_{shard}.csv"
            if csv_path.is_symlink() or sha256_file(csv_path) != digest:
                raise ValueError(f"Invalid Flow-DPO CSV for shard {shard}")
        samples = index["samples"]
        payload = _verified(Path(preference["pairs_path"]), preference["pairs_sha256"])
        self.pairs = []
        self.repair_codes = {}
        self.masks = {}
        mask_pairs = {}
        seen_pairs, seen_samples, seen_paths = set(), set(), set()
        for line in payload.splitlines():
            pair = json.loads(line)
            pid = pair["pair_id"]
            if (not isinstance(pid, str) or not pid or pid in seen_pairs or pair["split"] != "train"
                    or pair["group_id"] != preference["group_id"]):
                raise ValueError(f"Invalid, duplicated or non-training pair {pid}")
            seen_pairs.add(pid)
            if "mask_sha256" in pair:
                mask_pairs[pid] = pair
            arms = []
            for key in ("chosen_id", "rejected_id"):
                sid = pair[key]
                if (not isinstance(sid, str) or not re.fullmatch(r"[0-9]{6}", sid)
                        or sid in seen_samples or sid not in samples):
                    raise ValueError(f"Unknown or repeated sample {sid} in pair {pid}")
                seen_samples.add(sid)
                entry = samples[sid]
                shard, row = entry["shard"], entry["row"]
                if (type(shard) is not int or not 0 <= shard < len(index["csv_sha256"])
                        or type(row) is not int or row < 0 or entry["prompt_sha256"] != pair["prompt_sha256"]):
                    raise ValueError(f"Invalid feature mapping or prompt for pair {pid}")
                path = self.cache / f"shard_{shard}" / "0" / f"{row}.pth"
                if path in seen_paths or path.resolve() != path:
                    raise ValueError(f"Duplicate or unsafe feature in pair {pid}")
                seen_paths.add(path)
                arms.append((path, entry["sha256"]))
            # Classify by the chosen image, not the score, ordinal or rejected image.
            self.repair_codes[pid] = int(samples[pair["chosen_id"]].get("is_repair", -1))
            self.pairs.append((pid, *arms))
        if not self.pairs or len(self.pairs) != preference["pair_count"] or seen_samples != samples.keys():
            raise ValueError("Pair count or feature coverage does not match the frozen dataset")
        mask_index = index.get("masks", {})
        if (len(mask_pairs) != preference.get("mask_count", 0) or mask_pairs.keys() != mask_index.keys()
                or bool(mask_pairs) != ("masks_path" in preference)
                or bool(mask_pairs) != ("masks_sha256" in preference)):
            raise ValueError("Mask DPO pairs, index and archive do not match")
        if mask_pairs:
            masks_path = Path(preference["masks_path"])
            if (masks_path.is_symlink() or not masks_path.is_file()
                    or sha256_file(masks_path) != preference["masks_sha256"]):
                raise ValueError("Missing or mismatched Mask DPO archive")
        # Validate on every rank inside the runner's collective preflight, before loading the DiT.
        for i in range(len(self)):
            item = self._load(i, validate=True)
            pid = item["pair_id"]
            if pid in mask_pairs:
                shape = item["chosen"][0]["input_latents"].shape[-2:]
                try:
                    self.masks[pid] = _latent_mask(masks_path, mask_index[pid], mask_pairs[pid], shape)
                except Exception as exc:
                    raise ValueError(f"Cannot load mask for Flow-DPO pair {pid}: {exc}") from exc

    def __len__(self):
        return len(self.pairs)

    def _load(self, idx, *, validate):
        import torch

        pid, chosen, rejected = self.pairs[idx]
        try:
            c, r = (torch.load(io.BytesIO(_verified(path, digest)), map_location="cpu", weights_only=True)
                    for path, digest in (chosen, rejected))
            if validate:
                _validate_pair(c, r, self.conditions)
        except Exception as exc:
            raise ValueError(f"Cannot load Flow-DPO pair {pid}: {exc}") from exc
        return {"pair_id": pid, "chosen": c, "rejected": r, "repair_code": self.repair_codes[pid]}

    def __getitem__(self, idx):
        item = self._load(idx, validate=False)
        if item["pair_id"] in self.masks:
            item["mask"] = self.masks[item["pair_id"]]
        return item
