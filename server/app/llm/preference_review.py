"""Verify originals outside SQLite write transactions and isolate untrusted judge output."""

import asyncio
import secrets
from dataclasses import replace

from ..schemas.preferences import JudgeVote, ModelReviewRequest
from ..services import preference_annotations
from ..utils.errors import ServiceError
from . import client as llm_client
from . import detail_review
from .images import prepare_image_for_llm
from .prompts.preference_review import ReviewPrompt

# A browser retry shares an in-flight invocation, even if the first browser disconnected.
_inflight: dict[tuple, tuple[ModelReviewRequest, asyncio.Task]] = {}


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


async def load_originals(images, ids):
    originals = {}
    for candidate_id in ids:
        image = await images.get("preference_candidate", candidate_id, "original")
        if not image:
            raise ServiceError(409, "有候选图缺失或内容已改变，请刷新后重试")
        originals[candidate_id] = image
    return originals


def encode_images(ids, originals):
    try:
        return [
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


def invoke(model, body, prompt: ReviewPrompt, ids, images):
    """One provider call. Single and batch tasks commit the same receipt and vote."""
    attempts = []
    detail = prompt.version == detail_review.PROFILE
    extra = {}
    try:
        text = llm_client.generate_from_images(
            model, prompt.user_prompt, images, system_prompt=prompt.system_prompt, on_attempt=attempts.append,
            **({"max_tokens": max(2048, 512 + 224 * len(ids))} if detail else {}),
        )
        if detail:
            value, extra = detail_review.parse_vote(text, ids, body.kind)
        else:
            value = _parse_vote(text, ids, body.kind)
    except ServiceError as error:
        if not attempts:
            raise
        failure = replace(attempts[0], status="failed", error=str(error), prefix_hash=prompt.template_sha256)
        return failure, None, error
    value["display_order"] = ids
    value["judge_context"] = {
        "model_id": body.model_id,
        "model_key": model.model_key,
        **prompt.metadata(),
        **extra,
        "image_sha256": [im.sha256 for im in images],
    }
    result = replace(attempts[0], prefix_hash=prompt.template_sha256)
    return result, value, None


def _judge(training, group_id, providers, body, prompt: ReviewPrompt, ids, originals):
    model = providers.resolve(body.model_id)
    result, vote, error = invoke(model, body, prompt, ids, encode_images(ids, originals))
    saved = preference_annotations.record_model_review(training, group_id, body, model.model_key, result, vote, prompt)
    if error:
        raise error
    return saved


def single_review_active(training, group_id):
    return any(key[:2] == (training, group_id) for key in _inflight)


async def drain_single_reviews(training, group_id):
    pending = [task for key, (_, task) in _inflight.items() if key[:2] == (training, group_id)]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def review(training, images, group_id, body, providers=None):
    if not isinstance(body, ModelReviewRequest):
        return await _review(training, images, group_id, body, None)
    key = (training, group_id, body.prompt_item_id, body.expected_revision)
    pending = _inflight.get(key)
    if pending is not None:
        original, task = pending
        if original != body:
            raise ServiceError(409, "这条提示词正在进行模型评审，请稍后刷新")
    else:
        task = asyncio.create_task(_review(training, images, group_id, body, providers))
        _inflight[key] = (body, task)
        task.add_done_callback(lambda _: _inflight.pop(key, None))
    return await asyncio.shield(task)


async def _review(training, images, group_id, body, providers):
    saved, prompt, ids = await asyncio.to_thread(preference_annotations.prepare, training, group_id, body)
    if saved:
        return saved
    model = isinstance(body, ModelReviewRequest)
    originals = await load_originals(images, ids) if model or body.validate_json.decision != "withdrawn" else {}
    if model:
        secrets.SystemRandom().shuffle(ids)
        return await asyncio.to_thread(_judge, training, group_id, providers, body, prompt, ids, originals)
    return await asyncio.to_thread(preference_annotations.append, training, group_id, body)
