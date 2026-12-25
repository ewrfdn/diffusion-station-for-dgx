"""Verify originals outside SQLite write transactions and isolate untrusted judge output."""

import asyncio
import json
import secrets
from dataclasses import replace

from ..schemas.llm import ANNOTATION_MAX_OUTPUT_TOKENS
from ..schemas.preferences import AnnotationRequest, JudgeVote, ModelReviewRequest
from ..services import preference_annotations
from ..utils.errors import ServiceError
from . import client as llm_client
from .images import prepare_image_for_llm
from .prompts.preference_review import ReviewPrompt

# A browser retry shares an in-flight invocation, even if the first browser disconnected.
_inflight: dict[tuple, tuple[ModelReviewRequest, asyncio.Task]] = {}


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _parse_vote(text, ids):
    """Validate ordered, temporary indices before attaching any internal image IDs."""
    try:
        vote = JudgeVote.model_validate(json.loads(text, object_pairs_hook=_unique_fields)).root
        if vote.decision == "skip":
            return {"version": 1, "decision": "skip", "evidence": vote.evidence}, {}
        if [row.i for row in vote.scores] != list(range(1, len(ids) + 1)):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise ServiceError(502, "模型未返回有效的逐图评分，请核对模型或重试") from None

    scores, breakdown = [], []
    for candidate_id, row in zip(ids, vote.scores, strict=True):
        scores.append({"candidate_id": candidate_id, "reward": row.score / 100})
        breakdown.append({"candidate_id": candidate_id, **row.model_dump(exclude={"i"})})
    return {"version": 1, "decision": "scored", "scores": scores}, {"breakdown": breakdown}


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
    try:
        text = llm_client.generate_from_images(
            model, prompt.user_prompt, images, system_prompt=prompt.system_prompt, on_attempt=attempts.append,
            max_tokens=ANNOTATION_MAX_OUTPUT_TOKENS,
        )
        value, extra = _parse_vote(text, ids)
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
    return any(key[:2] == (training, group_id) for key in tuple(_inflight))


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
    withdrawn = isinstance(body, AnnotationRequest) and body.validate_json.decision == "withdrawn"
    originals = {} if withdrawn else await load_originals(images, ids)
    if model:
        secrets.SystemRandom().shuffle(ids)
        return await asyncio.to_thread(_judge, training, group_id, providers, body, prompt, ids, originals)
    return await asyncio.to_thread(preference_annotations.append, training, group_id, body)
