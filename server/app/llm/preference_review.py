"""Verify originals outside SQLite write transactions and isolate untrusted judge output."""

import asyncio
import secrets
from weakref import WeakValueDictionary

from ..schemas.preferences import JudgeVote, ModelReviewRequest
from ..services import preference_annotations
from ..utils.errors import ServiceError
from . import client as llm_client
from .images import prepare_image_for_llm
from .prompts import preference_review as prompts

# Replayed in-flight requests wait for their first submission before checking SQLite.
# This single-worker service never holds a database transaction during a model call.
_judge_locks: WeakValueDictionary[tuple, asyncio.Lock] = WeakValueDictionary()


def _parse_vote(text, ids, kind):
    try:
        vote = JudgeVote.model_validate_json(text)
        value = {"version": 1, "decision": vote.decision}
        if vote.evidence:
            value["evidence"] = vote.evidence
        if vote.decision == "pair":
            if (
                kind != "pairwise"
                or not vote.chosen
                or not vote.rejected
                or vote.chosen == vote.rejected
                or vote.scores is not None
            ):
                raise ValueError
            value.update(chosen_id=ids[vote.chosen - 1], rejected_id=ids[vote.rejected - 1])
        elif vote.decision == "scored":
            if (
                kind != "rewards"
                or vote.chosen
                or vote.rejected
                or not vote.scores
                or len(vote.scores) != len(ids)
                or any(not 0 <= n <= 1 for n in vote.scores)
            ):
                raise ValueError
            value["scores"] = [{"candidate_id": k, "reward": n} for k, n in zip(ids, vote.scores, strict=True)]
        elif vote.scores is not None or vote.chosen or vote.rejected or (kind == "rewards" and vote.decision != "skip"):
            raise ValueError
        return value
    except (ValueError, IndexError, TypeError):
        raise ServiceError(502, "模型未返回有效的评审结果，请核对模型或重试") from None


def _judge(providers, body, prompt, ids, originals):
    model = providers.resolve(body.model_id)
    question, template_sha256 = prompts.build_prompt(body.kind, count=len(ids), prompt=prompt)
    try:
        images = [
            prepare_image_for_llm(
                originals[k].path,
                expected_digest=originals[k].digest,
                max_bytes=12 * 1024 * 1024 // len(ids),
                max_dimension=1536,
            )
            for k in ids
        ]
    except (OSError, ValueError):
        raise ServiceError(409, "读取候选图失败，请刷新后重试") from None
    value = _parse_vote(llm_client.generate_from_images(model, question, images), ids, body.kind)
    value["display_order"] = ids
    value["judge_context"] = {
        "model_id": body.model_id,
        "model_key": model.model_key,
        "template_version": prompts.TEMPLATE_VERSION,
        "template_sha256": template_sha256,
        "image_sha256": [im.sha256 for im in images],
    }
    return value, model.model_key


async def review(training, images, group_id, body, providers=None):
    if isinstance(body, ModelReviewRequest):
        key = (training, group_id, body.prompt_item_id, body.request_id)
        async with _judge_locks.setdefault(key, asyncio.Lock()):
            return await _review(training, images, group_id, body, providers)
    return await _review(training, images, group_id, body, None)


async def _review(training, images, group_id, body, providers):
    saved, prompt, ids = await asyncio.to_thread(preference_annotations.prepare, training, group_id, body)
    if saved:
        return saved
    model = isinstance(body, ModelReviewRequest)
    originals = {}
    if model or body.validate_json.decision != "withdrawn":
        for candidate_id in ids:
            image = await images.get("preference_candidate", candidate_id, "original")
            if not image:
                raise ServiceError(409, "有候选图缺失或内容已改变，请刷新后重试")
            originals[candidate_id] = image
    if model:
        secrets.SystemRandom().shuffle(ids)
        vote, key = await asyncio.to_thread(_judge, providers, body, prompt, ids, originals)
        return await asyncio.to_thread(
            preference_annotations.append,
            training,
            group_id,
            body,
            model_vote=vote,
            model_key=key,
        )
    return await asyncio.to_thread(preference_annotations.append, training, group_id, body)
