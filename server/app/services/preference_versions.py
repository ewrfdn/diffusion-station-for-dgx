"""Freeze DPO pairs from current scores, reusing shards independently of pair direction."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import tarfile
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from .dataset_export import DatasetExportService
from .preference_scores import effective_scores
from .preference_version_groups import link_sources


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(rows) -> bytes:
    return b"".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        for row in rows
    )


@dataclass
class Selection:
    group_ids: tuple[str, ...]
    prompt_count: int
    decisions: list[dict[str, Any]]
    samples: list[dict[str, Any]]
    selection_data: bytes
    pool_sha256: str
    counts: dict[str, int]
    source: dict[str, Any]

    @property
    def group_id(self) -> str:
        # v1 workers require one stable group_id across a version and its pairs.
        return self.group_ids[0]

    @property
    def selection_sha256(self) -> str:
        return _sha(self.selection_data)

    def preview(self):
        return {
            "group_id": self.group_id, "group_ids": list(self.group_ids),
            "prompt_count": self.prompt_count, **self.counts,
            "sample_count": len(self.samples), "selection_sha256": self.selection_sha256,
        }


def _repair_origin(source: str | None) -> dict[str, str]:
    # Keep the serialized image pool and the original selection digest byte-for-byte
    # compatible when an entry is an unmodified generation.
    return {"source_candidate_id": source} if source is not None else {}


def _pair_plan(db: sqlite3.Connection, group_id: str, scores=None, *, stats_only=False):
    if scores is None:
        scores = effective_scores(db, group_id)
    # Legacy pairs are a fallback only for prompts that have never been scored.
    # A withdrawal must not resurrect an older manual pair.
    legacy = {row["prompt_item_id"]: row for row in db.execute(
        """SELECT id,prompt_item_id,revision,rubric_version,validate_json FROM preference_current_decisions d
           WHERE group_id=? AND kind='pairwise' AND actor_type='human' AND rubric_version='v1'
             AND json_extract(validate_json,'$.decision')='pair'
             AND NOT EXISTS (
                 SELECT 1 FROM preference_annotations a
                 WHERE a.group_id=d.group_id AND a.prompt_item_id=d.prompt_item_id
                   AND a.rubric_version='v1'
                   AND (json_extract(a.validate_json,'$.decision')='scored'
                        OR json_array_length(a.validate_json,'$.judge_context.breakdown')>0)
             )""", (group_id,)
    )}
    # min/max keep the first occurrence. Originals precede repairs, with stable
    # ordinals within each set, regardless of the review display order.
    # Bind the group on both sides so SQLite restricts both UNION branches
    # before materializing the review candidates for this outer join.
    candidates = db.execute(
        """SELECT p.prompt_item_id,p.images_per_prompt,c.ordinal,c.id,c.generated_image_id,c.source_candidate_id,
                  CASE WHEN c.status='succeeded' AND c.file_state='available' THEN c.file_sha256 END AS file_sha256
           FROM preference_group_prompts p
           LEFT JOIN preference_review_candidates c ON c.group_id=?1 AND c.prompt_item_id=p.prompt_item_id
           WHERE p.group_id=?1 ORDER BY p.prompt_item_id,c.source_candidate_id IS NOT NULL,c.ordinal,c.id""",
        (group_id,),
    )
    pairs, unpaired = {}, {}
    counts = {"scored_count": 0, "incomplete_count": 0, "tied_count": 0, "legacy_count": 0}
    for pid, entries in groupby(candidates, itemgetter("prompt_item_id")):
        rows = list(entries)
        expected = rows[0]["images_per_prompt"] + sum(row["source_candidate_id"] is not None for row in rows)
        digests = {row["file_sha256"] for row in rows}
        # A generated original alone is awaiting a repair, even if already scored.
        ready = expected >= 2 and len(rows) == len(digests) == expected and None not in digests
        current = scores.get(pid, {})
        if not current and ready and pid in legacy:
            prior = legacy[pid]
            pairs[pid] = {
                "annotation_id": prior["id"], "revision": prior["revision"],
                "rubric_version": prior["rubric_version"], "decision": json.loads(prior["validate_json"]),
            }
            counts["legacy_count"] += 1
            continue
        frozen = []
        for row in rows:
            value = current.get(row["id"])
            if not value or type(value.get("score")) not in (int, float) or not 0 <= value["score"] <= 100:
                continue
            frozen.append({
                "candidate_id": row["id"], "ordinal": row["ordinal"],
                "generated_image_id": row["generated_image_id"], "file_sha256": row["file_sha256"],
                "score": value["score"], "source": value["source"], "annotation_id": value["annotation_id"],
                "revision": value["revision"], **_repair_origin(row["source_candidate_id"]),
            })
        if frozen and not stats_only:
            unpaired[pid] = frozen
        if not ready or len(frozen) != expected:
            counts["incomplete_count"] += 1
            continue
        counts["scored_count"] += 1
        if len({item["score"] for item in frozen}) == 1:
            counts["tied_count"] += 1
            continue
        # Browsing needs only the number of eligible prompts. Choose images
        # exclusively when constructing an export preview or version.
        if stats_only:
            continue
        best = max(frozen, key=itemgetter("score"))
        worst = min(frozen, key=itemgetter("score"))
        pairs[pid] = {
            "scores": unpaired.pop(pid), "rubric_version": "v1",
            "decision": {
                "version": 1, "decision": "pair",
                "chosen_id": best["candidate_id"], "rejected_id": worst["candidate_id"],
            },
        }
    counts["pair_count"] = counts["legacy_count"] + counts["scored_count"] - counts["tied_count"]
    return pairs, unpaired, counts


def pair_stats(db: sqlite3.Connection, group_id: str, scores=None) -> dict[str, int]:
    """Use exactly the same eligibility rules for browsing and previewing an export."""
    return _pair_plan(db, group_id, scores, stats_only=True)[2]


def _group_selection(db: sqlite3.Connection, group_id: str) -> Selection:
    group = db.execute(
        "SELECT params_json FROM preference_groups WHERE id=? AND group_type='DPO'", (group_id,)
    ).fetchone()
    if not group:
        raise ServiceError.not_found("DPO 素材组")
    snapshot = json.loads(group["params_json"])
    if any(p.get("image_sha256s") for p in snapshot["prompts"]):
        raise ServiceError(422, "当前 DPO 训练集只支持 T2I，图像验证输入不能省略")
    prompts = {p["prompt_item_id"]: p for p in snapshot["prompts"]}
    active, unpaired, counts = _pair_plan(db, group_id)
    selected_ids = [entry["decision"][side] for entry in active.values() for side in ("chosen_id", "rejected_id")]
    candidates = {
        row["id"]: row for row in db.execute(
            """SELECT id,prompt_item_id,ordinal,generated_image_id,file_relpath,file_sha256,source_candidate_id,
                      width AS file_width,height AS file_height,prompt
               FROM preference_review_candidates
               WHERE group_id=? AND id IN (SELECT value FROM json_each(?))
                 AND status='succeeded' AND file_state='available'""",
            (group_id, json.dumps(selected_ids)),
        )
    }
    samples, decisions = [], []
    seen = set()
    for prompt_id in sorted(active, key=lambda pid: prompts[pid]["index"]):
        prompt = prompts[prompt_id]
        decision = active[prompt_id]["decision"]
        caption = prompt["text"].strip()
        prompt_hash = _sha(caption.encode())
        pair_id = f"p{prompt['index'] + 1:06d}"
        pair = [candidates.get(decision[side]) for side in ("chosen_id", "rejected_id")]
        if not caption or any(c is None or c["prompt_item_id"] != prompt_id or c["prompt"] != prompt["text"]
                              for c in pair):
            raise ServiceError(409, f"提示词 {prompt_id} 的优劣图不可用或与生成时的提示词不匹配")
        # The archive order is fixed by generation. Changing the winner cannot change a sample ID.
        for c in sorted(pair, key=lambda item: (item["source_candidate_id"] is not None, item["ordinal"], item["id"])):
            gid, digest = c["generated_image_id"], c["file_sha256"]
            if (not re.fullmatch(r"gi_[0-9a-f]{32}([0-9a-f]{32})?", gid)
                    or c["file_relpath"] != f"generated/{gid}/image.png" or not digest
                    or (c["file_width"], c["file_height"]) != (snapshot["run"]["width"], snapshot["run"]["height"])):
                raise ServiceError(409, f"候选图 {c['id']} 的路径、摘要或尺寸异常")
            if digest in seen:
                raise ServiceError(409, f"提示词 {prompt_id} 存在重复图片，无法导出该偏好对")
            seen.add(digest)
            samples.append({
                "group_id": group_id, "prompt_item_id": prompt_id, "pair_id": pair_id,
                "candidate_id": c["id"], "generated_image_id": gid, "file_sha256": digest,
                "caption": caption, "prompt_sha256": prompt_hash, "ext": ".png",
                "width": c["file_width"], "height": c["file_height"], **_repair_origin(c["source_candidate_id"]),
            })
        decisions.append({
            "group_id": group_id, "prompt_item_id": prompt_id, "pair_id": pair_id,
            "prompt_sha256": prompt_hash, **active[prompt_id],
        })

    pool_hash = _sha(_jsonl(samples))
    # Include the immutable group snapshot and both image identities in the optimistic preview token.
    run = snapshot["run"]
    source = {
        "group_id": group_id, "run_id": run["id"], "model_id": run["runtime"]["model_id"],
        "model_revision_sha256": run["runtime"]["model_revision_sha256"],
        "lora_sha256": run["lora_sha256"], "lora_weight": run["lora_weight"],
        "snapshot_sha256": _sha(group["params_json"].encode()), "pool_sha256": pool_hash,
    }
    # A score edit also invalidates previews of prompts currently tied or incomplete.
    # Omit empty fields so a legacy-only selection keeps its original digest.
    if unpaired:
        source["unpaired_scores"] = unpaired
    selection_data = _jsonl([{"source": source}, *decisions])
    return Selection((group_id,), len(prompts), decisions, samples, selection_data, pool_hash, counts, source)


def _selection(db: sqlite3.Connection, groups: str | list[str] | tuple[str, ...]) -> Selection:
    """Pair within each source first. A different checkbox order must not change sample IDs."""
    ids = (groups,) if isinstance(groups, str) else tuple(sorted(groups))
    if not ids or len(ids) != len(set(ids)):
        raise ServiceError(422, "请选择不重复的 DPO 素材组")
    parts = [_group_selection(db, gid) for gid in ids]
    if len(parts) == 1:
        return parts[0]
    if any(not p.decisions for p in parts):
        raise ServiceError(409, "部分素材组没有有效偏好对，请刷新后重新选择")
    if len({(p.source["model_id"], p.source["model_revision_sha256"]) for p in parts}) != 1:
        raise ServiceError(409, "只可合并同一基模且版本一致的 DPO 素材组")

    samples, decisions, sources = [], [], []
    seen = set()
    for part in parts:
        # The individual digest also covers incomplete prompts and score-only edits.
        sources.append({**{k: v for k, v in part.source.items() if k != "unpaired_scores"},
                        "selection_sha256": part.selection_sha256, "pair_count": len(part.decisions)})
        for index, decision in enumerate(part.decisions):
            pair_id = f"p{len(decisions) + 1:06d}"
            decisions.append({**decision, "pair_id": pair_id})
            for sample in part.samples[index * 2:index * 2 + 2]:
                digest = sample["file_sha256"]
                if digest in seen:
                    raise ServiceError(409, "所选素材组含重复图片，请避免重复或冲突的偏好对")
                seen.add(digest)
                samples.append({**sample, "pair_id": pair_id})
    pool_hash = _sha(_jsonl(samples))
    source = {"groups": sources, "pool_sha256": pool_hash}
    counts = {key: sum(p.counts[key] for p in parts) for key in parts[0].counts}
    return Selection(ids, sum(p.prompt_count for p in parts), decisions, samples,
                     _jsonl([{"source": source}, *decisions]), pool_hash, counts, source)


def _read_selection(exporter: DatasetExportService, group_id: str | list[str]) -> Selection:
    with exporter.training._connect() as db:
        db.execute("BEGIN")
        return _selection(db, group_id)


def preview(exporter: DatasetExportService, group_id: str | list[str]):
    return _read_selection(exporter, group_id).preview()


def _read_member(folder: Path, version: dict, name: str) -> bytes:
    """Read a bounded, trusted metadata archive without extracting user-controlled paths."""
    path = folder / "versions" / (version["id"] + ".tar")
    try:
        if (not re.fullmatch(r"pv_[0-9]{8}_[0-9a-f]{8}", version["id"])
                or path.resolve(strict=True) != path or is_link(path) or not path.is_file()
                or path.stat().st_size > 32 * 1024 * 1024):
            raise ValueError("invalid preference archive")
        content = path.read_bytes()
        if _sha(content) != version["archive_sha256"]:
            raise ValueError("archive digest mismatch")
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:") as archive:
            member = archive.getmember(name)
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                raise ValueError("unexpected preference archive member")
            with archive.extractfile(member) as stream:
                return stream.read()
    except (OSError, ValueError, RuntimeError, KeyError, tarfile.TarError) as exc:
        raise ServiceError(409, "偏好版本文件缺失或校验失败") from exc


def pairs(exporter: DatasetExportService, version_id: str) -> bytes:
    with exporter.training._connect() as db:
        version = db.execute("SELECT * FROM preference_versions WHERE id=?", (version_id,)).fetchone()
        if not version:
            row = db.execute("SELECT * FROM rl_export_versions WHERE id=?", (version_id,)).fetchone()
            if row:
                version = {**dict(row), **json.loads(row["metadata_json"])}
    if not version:
        raise ServiceError.not_found("偏好版本")
    dataset = exporter.training.exported_datasets.get(version["dataset_id"])
    if not dataset:
        raise ServiceError.not_found("RL 数据集")
    payload = _read_member(exporter._dataset_folder(dataset), dict(version), "pairs.jsonl")
    if _sha(payload) != version["pairs_sha256"]:
        raise ServiceError(409, "配对清单摘要不匹配")
    return payload


def verify_training_version(exporter: DatasetExportService, dataset: dict, version: dict) -> None:
    """Verify only the selected version, never substitute the latest direction of a reused pool."""
    folder = exporter._dataset_folder(dataset)
    try:
        manifest = json.loads(_read_member(folder, version, "manifest.json"))
        payload = _read_member(folder, version, "pairs.jsonl")
        if (manifest["schema_version"] != 1 or manifest["version_id"] != version["id"]
                or manifest["dataset_manifest_sha256"] != dataset["manifest_sha256"]
                or manifest.get("group_ids", [manifest["group_id"]]) != version["group_ids"]
                or any(manifest[k] != version[k] for k in ("dataset_id", "group_id", "pair_count", "pairs_sha256"))
                or len(payload.splitlines()) != version["pair_count"] or _sha(payload) != version["pairs_sha256"]):
            raise ValueError("preference version mismatch")
        if "mask_count" in version:
            masks = folder / "versions" / (version["id"] + ".masks.tar")
            if (any(manifest.get(k) != version[k] for k in
                    ("mask_count", "masks_sha256", "model_id", "model_revision_sha256"))
                    or masks.resolve(strict=True) != masks or is_link(masks) or not masks.is_file()
                    or file_hash(masks) != version["masks_sha256"]):
                raise ValueError("mask archive mismatch")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise ServiceError(409, "偏好版本文件与数据集或配对清单不一致") from exc


def _mapping(selection: Selection) -> list[dict]:
    return [{
        "sample_id": item["sample_id"], "candidate_id": item["candidate_id"],
        "generated_image_id": item["generated_image_id"], "image_sha256": item["file_sha256"],
        **({"source_group_id": item["group_id"]} if len(selection.group_ids) > 1 else {}),
        "prompt_sha256": item["prompt_sha256"], **_repair_origin(item.get("source_candidate_id")),
    } for item in selection.samples]


def _write_version(exporter, path: Path, dataset: dict, selection: Selection, display_name: str) -> dict:
    mapping = _mapping(selection)
    lookup = {item["candidate_id"]: item["sample_id"] for item in mapping}
    pairs_data = _jsonl({
        "pair_id": entry["pair_id"], "group_id": selection.group_id, "split": "train",
        **({"source_group_id": entry["group_id"]} if len(selection.group_ids) > 1 else {}),
        "chosen_id": lookup[entry["decision"]["chosen_id"]],
        "rejected_id": lookup[entry["decision"]["rejected_id"]], "prompt_sha256": entry["prompt_sha256"],
    } for entry in selection.decisions)
    version = {
        "id": path.stem, "dataset_id": dataset["id"], "group_id": selection.group_id,
        "display_name": display_name, "pair_count": len(selection.decisions),
        "selection_sha256": selection.selection_sha256, "pool_sha256": selection.pool_sha256,
        "pairs_sha256": _sha(pairs_data), "created_at": utc_now_iso(),
    }
    files = {
        "pairs.jsonl": pairs_data, "export_items.jsonl": _jsonl(mapping), "selection.jsonl": selection.selection_data,
    }
    return write_archive(exporter, path, dataset, version, files, selection.group_ids)


def write_archive(exporter, path: Path, dataset: dict, version: dict, files: dict[str, bytes],
                  group_ids: tuple[str, ...]) -> dict:
    manifest = {
        **version, "schema_version": 1, "version_id": version["id"],
        **({"group_ids": group_ids} if len(group_ids) > 1 else {}),
        "dataset_manifest_sha256": dataset["manifest_sha256"],
        "files": {name: _sha(content) for name, content in files.items()},
    }
    with tarfile.open(path, "x") as archive:
        for name, data in files.items():
            exporter.add_bytes(archive, name, data)
        exporter.add_bytes(archive, "manifest.json", _jsonl([manifest]))
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ServiceError(409, "偏好版本超过 32 MiB，请减少所选素材组")
    return {**version, "archive_sha256": file_hash(path)}


def _pool_id(db, selection: Selection) -> str | None:
    row = db.execute(
        "SELECT dataset_id FROM preference_versions WHERE group_id=? AND pool_sha256=? LIMIT 1",
        (selection.group_id, selection.pool_sha256),
    ).fetchone()
    return row[0] if row else None


def _publish(exporter, selection, dataset, version, staged, destination, *, reused):
    training = exporter.training
    # Serialise with destructive group operations only for the short final check and publish.
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _selection(db, selection.group_ids).selection_sha256 != selection.selection_sha256:
            raise ServiceError(409, "评分、偏好裁决或候选图已变化，请重新预览")
        previous = db.execute(
            "SELECT dataset_id,id FROM preference_versions WHERE selection_sha256=?", (selection.selection_sha256,)
        ).fetchone()
        if previous:
            return previous["dataset_id"], previous["id"], True
        if _pool_id(db, selection) != (dataset["id"] if reused else None):
            raise ServiceError(409, "RL 数据集已变化，请重新预览")
        if not reused:
            training.exported_datasets.insert(db, dataset, purpose="preference")
        db.execute(
            """INSERT INTO preference_versions (
                   id,dataset_id,group_id,display_name,pair_count,selection_sha256,pool_sha256,
                   pairs_sha256,archive_sha256,created_at
               ) VALUES (
                   :id,:dataset_id,:group_id,:display_name,:pair_count,:selection_sha256,:pool_sha256,
                   :pairs_sha256,:archive_sha256,:created_at
               )""", version,
        )
        link_sources(db, version["id"], selection.group_ids)
        with exporter._publish(staged, destination):
            db.commit()
        return dataset["id"], version["id"], reused


def export(exporter: DatasetExportService, group_id: str | list[str], display_name: str, selection_sha256: str,
           *, target_shard_bytes: int = 768 * 1024 * 1024):
    selection = _read_selection(exporter, group_id)
    if selection_sha256 != selection.selection_sha256:
        raise ServiceError(409, "评分、偏好裁决或候选图已变化，请重新预览")
    if not selection.decisions:
        raise ServiceError(400, "该素材组没有可导出的有效偏好对")
    if not display_name.strip():
        raise ServiceError(422, "请填写 RL 数据集名称")

    training = exporter.training
    with training._connect() as db:
        existing_id = _pool_id(db, selection)
    try:
        with exporter.staging_area() as staging:
            name = make_id("pv") + ".tar"
            if existing_id:
                dataset = training.exported_datasets.get(existing_id)
                if not dataset or dataset["purpose"] != "preference":
                    raise ServiceError(409, "RL 数据集已变化，请重新预览")
                folder = exporter.verify_preference_pool(dataset)
                # Use the first export's actual IDs. Never assign IDs based on winner/loser order.
                saved = _read_member(folder, dataset["preference_versions"][0], "export_items.jsonl")
                ids = {entry["candidate_id"]: entry["sample_id"] for entry in map(json.loads, saved.splitlines())}
                for sample in selection.samples:
                    sample["sample_id"] = ids[sample["candidate_id"]]
                if saved != _jsonl(_mapping(selection)):
                    raise ServiceError(409, "原数据集的图文映射与本次选择不一致")
                staged = staging / name
                destination = folder / "versions" / name
                version_path = staged
            else:
                root = exporter.settings.train_work_root.resolve()
                for sample in selection.samples:
                    sample["image_path"] = str(root / "generated" / sample["generated_image_id"] / "image.png")
                dataset = exporter.write_package(
                    staging, display_name.strip(), selection.samples, collection_ids=[], filter_rules={},
                    target_shard_bytes=target_shard_bytes, preference=True,
                )
                staged = staging
                destination = Path(dataset["mount_dir"])
                (staging / "versions").mkdir()
                version_path = staging / "versions" / name
            version = _write_version(exporter, version_path, dataset, selection, display_name.strip())
            dataset_id, version_id, reused = _publish(
                exporter, selection, dataset, version, staged, destination, reused=bool(existing_id),
            )
    except (OSError, tarfile.TarError) as exc:
        raise ServiceError(409, "无法写入 RL 数据集，请检查磁盘空间和目录权限") from exc

    return {"dataset": training.exported_datasets.get(dataset_id), "version_id": version_id, "reused": reused}
