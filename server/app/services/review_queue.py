"""Dispatch one persisted DPO batch at a time, with independent concurrent prompts.

All image-cache access stays on the application event loop. Only the model work
uses a separate thread pool. A slow provider must not occupy the DB/HTTP pool.
"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from ..llm import preference_review as review
from ..llm.prompts.preference_review import ReviewPrompt
from ..schemas.preferences import ModelReviewRequest
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import preference_annotations as annotations
from . import preference_batches as batches

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Claim:
    task_id: str
    group_id: str
    position: int
    attempt: int
    body: ModelReviewRequest
    order: list[str]
    prompt: ReviewPrompt
    model_identity: str
    model_key: str


def _next(training):
    with training._connect() as db:
        row = db.execute(
            f"""SELECT id,params_json,summary_json FROM tasks WHERE status='pending' AND pause_requested=0
                AND {batches.BATCH} ORDER BY created_at,id LIMIT 1"""
        ).fetchone()
        if row:
            params = json.loads(row["params_json"])
            return (
                row["id"],
                params["group_id"],
                min(params["concurrency"], json.loads(row["summary_json"])["pending"]),
            )


def _claim(training, task_id):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            """SELECT params_json,summary_json FROM tasks WHERE id=? AND task_type='model_review'
               AND status IN ('pending','running') AND pause_requested=0""",
            (task_id,),
        ).fetchone()
        if not row:
            return None
        params, summary = (
            json.loads(row["params_json"]),
            json.loads(row["summary_json"]),
        )
        if summary["running"] >= params["concurrency"]:
            return None
        for position, state in enumerate(summary["items"]):
            if state["status"] != "pending":
                continue
            item = params["items"][position]
            body = ModelReviewRequest(
                model_id=params["model_id"],
                template_id=params["template_id"],
                kind=params["kind"],
                prompt_item_id=item["prompt_item_id"],
                expected_revision=item["expected_revision"],
                rubric_version=params["rubric_version"],
            )
            group_id = params["group_id"]
            try:
                annotations.check_request(db, group_id, body, replay=False)
            except ServiceError as exc:
                state.update(status="skipped", reason="conflict", error=str(exc))
                continue
            prompt = db.execute(
                "SELECT prompt_text FROM preference_group_prompts WHERE group_id=? AND prompt_item_id=?",
                (group_id, body.prompt_item_id),
            ).fetchone()[0]
            order = item["display_order"]
            try:
                frozen = ReviewPrompt.from_snapshot(
                    params["snapshot"], len(order), prompt
                )
            except ServiceError as exc:
                state.update(status="failed", error=str(exc))
                continue
            state.update(status="running", attempts=state["attempts"] + 1)
            batches.summarize(summary)
            db.execute(
                """UPDATE tasks SET status='running',started_at=coalesce(started_at,?),summary_json=? WHERE id=?""",
                (utc_now_iso(), batches.dump(summary), task_id),
            )
            return Claim(
                task_id,
                group_id,
                position,
                state["attempts"],
                body,
                order,
                frozen,
                params["model_identity"],
                params["model_key"],
            )
        batches.settle(db, task_id, summary, pause=False)
        return None


def _current(db, claim):
    row = db.execute(
        "SELECT pause_requested,summary_json FROM tasks WHERE id=? AND status='running'",
        (claim.task_id,),
    ).fetchone()
    if row:
        summary = json.loads(row["summary_json"])
        item = summary["items"][claim.position]
        if item["status"] == "running" and item["attempts"] == claim.attempt:
            return row["pause_requested"], summary, item
    return None


def _finish(training, claim, status, *, result=None, vote=None, error=None):
    with training._database() as database, database.atomic("IMMEDIATE"):
        db = database.connection()
        current = _current(db, claim)
        if not current:
            return
        pause, summary, item = current
        if result is not None:
            call_id = annotations.log_review_call(
                database,
                claim.task_id,
                claim.body.template_id,
                claim.body.model_id,
                claim.model_key,
                replace(result, attempt=claim.attempt),
            )
            item["call_ids"].append(call_id)
        if vote is not None:
            try:
                annotations.check_request(db, claim.group_id, claim.body, replay=False)
            except ServiceError as exc:
                status, error = "skipped", str(exc)
            else:
                # The database trigger verifies the per-prompt call link before accepting the vote.
                db.execute(
                    "UPDATE tasks SET summary_json=? WHERE id=?",
                    (batches.dump(summary), claim.task_id),
                )
                annotations.save_vote(
                    db, claim.group_id, claim.body, claim.task_id, call_id, vote
                )
        if status == "pending":
            item["attempts"] -= 1  # Pause during image preparation, no provider call.
        item.update(
            status=status,
            error=error,
            reason="conflict" if status == "skipped" else None,
        )
        batches.settle(db, claim.task_id, summary, pause=pause)


def _send(training, providers, claim, originals):
    encoded = review.encode_images(claim.order, originals)
    model = providers.resolve(claim.body.model_id)
    if batches.model_identity(model) != claim.model_identity:
        raise ServiceError(409, "评审模型配置已变化，请恢复原配置或新建任务")
    # Check again after slow image reads/encoding. Release the transaction before HTTP.
    conflict = None
    with training._connect() as db:
        db.execute("BEGIN")
        current = _current(db, claim)
        if not current:
            return
        try:
            annotations.check_request(db, claim.group_id, claim.body, replay=False)
        except ServiceError as exc:
            conflict = str(exc)
    if current[0]:
        return _finish(training, claim, "pending")
    if conflict:
        return _finish(training, claim, "skipped", error=conflict)
    result, vote, failure = review.invoke(
        model, claim.body, claim.prompt, claim.order, encoded
    )
    if failure is None:
        status = "succeeded"
    elif failure.status_code == 504 or result.http_status is None:
        status = "unknown"
    else:
        status = "failed"
    _finish(
        training,
        claim,
        status,
        result=result,
        vote=vote,
        error=str(failure) if failure else None,
    )


class ReviewQueue:
    def __init__(self, training, images, providers):
        self.training = training
        self.images = images
        self.providers = providers
        self.deleting: set[str] = set()
        self.wake = asyncio.Event()
        self.stopping = False

    async def _consume(self, task_id, executor):
        loop = asyncio.get_running_loop()
        while not self.stopping:
            claim = await asyncio.to_thread(_claim, self.training, task_id)
            if claim is None:
                break
            try:
                originals = await review.load_originals(self.images, claim.order)
                await loop.run_in_executor(
                    executor, _send, self.training, self.providers, claim, originals
                )
            except ServiceError as exc:
                await asyncio.to_thread(
                    _finish, self.training, claim, "failed", error=str(exc)
                )
            except Exception:
                logger.exception(
                    "Unexpected error reviewing %s item %d", task_id, claim.position
                )
                await asyncio.to_thread(
                    _finish,
                    self.training,
                    claim,
                    "unknown",
                    error="无法确认评审结果，请先核对调用记录",
                )

    async def run(self):
        while not self.stopping:
            self.wake.clear()
            try:
                target = await asyncio.to_thread(_next, self.training)
                if target is None:
                    await self.wake.wait()
                    continue
                task_id, group_id, parallelism = target
                # A single review admitted just before creation must commit first.
                await review.drain_single_reviews(self.training, group_id)
                with ThreadPoolExecutor(
                    max_workers=parallelism, thread_name_prefix="dpo-review"
                ) as pool:
                    results = await asyncio.gather(
                        *(self._consume(task_id, pool) for _ in range(parallelism)),
                        return_exceptions=True,
                    )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            except Exception:
                logger.exception(
                    "Batch review worker failed, pausing interrupted items"
                )
                await asyncio.sleep(1)
                await asyncio.to_thread(batches.recover, self.training)

    def stop(self):
        self.stopping = True
        self.wake.set()
