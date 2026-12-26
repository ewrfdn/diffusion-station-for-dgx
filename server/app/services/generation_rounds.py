"""Plan and confirm generation rounds for evaluations and training validation."""

import json
from uuid import uuid4

from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import generation_round_items, train_validation_inputs, train_validation_items
from .generated_images import snapshot_digest


def plan_evaluation(db, run_id, attempt):
    token = f"{run_id}:r{attempt}"
    rid = "gr_" + uuid4().hex
    items = generation_round_items.pending_evaluation(db, run_id, attempt)
    db.execute(
        """
        INSERT INTO generation_rounds(id,eval_run_id,run_token,request_id,request_sha256,action,created_at)
        VALUES (?,?,?,?,?,'generate',?)""",
        (rid, run_id, token, token, snapshot_digest([tuple(i) for i in items]), utc_now_iso()),
    )
    generation_round_items.assign_evaluation(db, rid, items)


def evaluation_plan(training, run_id, attempt):
    with training._connect() as db:
        row = db.execute(
            "SELECT id FROM generation_rounds WHERE eval_run_id=? AND run_token=?",
            (run_id, f"{run_id}:r{attempt}"),
        ).fetchone()
        # An old queued evaluation predating this protocol still uses its original file layout.
        return generation_round_items.plan(db, row["id"]) if row else {}


def confirm_evaluation(db, run_id, attempt, round_id):
    row = db.execute(
        "SELECT id,confirmed FROM generation_rounds WHERE eval_run_id=? AND run_token=?",
        (run_id, f"{run_id}:r{attempt}"),
    ).fetchone()
    if round_id is not None:
        if not row or row["id"] != round_id:
            raise ServiceError(409, "评测回执轮次不匹配")
        db.execute("UPDATE generation_rounds SET confirmed=1 WHERE id=?", (round_id,))
        return True
    return bool(row and row["confirmed"])


def validation_decision(training, request, *, abandon=False):
    base = {
        "step": request.step,
        "request_id": request.request_id,
        "run_token": request.run_token,
    }
    fingerprint = snapshot_digest(request.model_dump())
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute("SELECT * FROM train_jobs WHERE id=?", (request.job_id,)).fetchone()
        if (
            not job
            or job["status"] not in ("queued", "running")
            or request.run_token != f"{request.job_id}:r{job['retry_count']}"
        ):
            return {**base, "action": "abort"}
        prior = db.execute(
            """SELECT * FROM generation_rounds WHERE train_job_id=? AND run_token=?
                              AND (step=? OR request_id=?)""",
            (request.job_id, request.run_token, request.step, request.request_id),
        ).fetchone()
        if prior:
            if prior["request_sha256"] != fingerprint:
                raise ServiceError(409, "同一验证请求的输入不一致")
            if prior["action"] == "skip":
                return {**base, "action": "skip"}
            if abandon:
                if prior["confirmed"]:
                    raise ServiceError(409, "该轮已有结果，不能作为未启动的验证放弃")
                generation_round_items.cancel_pending(db, prior["id"])
                db.execute(
                    "UPDATE generation_rounds SET action='skip' WHERE id=?",
                    (prior["id"],),
                )
                return {**base, "action": "skip"}
            return {**base, "action": "generate", **generation_round_items.plan(db, prior["id"])}

        spec = json.loads(job["spec_json"])
        cfg = spec.get("validation", {})
        if not train_validation_inputs.uses_rounds(cfg):
            return {**base, "action": "skip"}
        if (
            request.step > request.total_steps
            or (request.reason == "resume" and request.step != job["latest_resume_step"])
            or (request.reason == "initial" and request.step != 0)
            or (request.reason == "final" and request.step != request.total_steps)
        ):
            raise ServiceError(409, "验证请求与训练进度不一致")
        if not abandon and (
            request.step < job["current_step"] or job["total_steps"] not in (0, request.total_steps)
        ):
            return {**base, "action": "abort"}
        interval = int(spec.get("training", {}).get("eval_every_steps", 250))
        due = (
            cfg.get("eval_at_step_zero", True)
            if request.step == 0
            else request.step == request.total_steps or request.step % interval == 0
        )
        generate = not abandon and cfg.get("enabled", False) and due
        version = None
        rid = "gr_" + uuid4().hex
        if generate:
            version, generate = train_validation_items.prepare_validation(db, job, spec, request)
        action = "generate" if generate else "skip"
        db.execute(
            """
            INSERT INTO generation_rounds(id,train_job_id,run_token,request_id,request_sha256,step,
                                          validation_version,action,created_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                rid,
                request.job_id,
                request.run_token,
                request.request_id,
                fingerprint,
                request.step,
                version,
                action,
                utc_now_iso(),
            ),
        )
        if not abandon:
            db.execute(
                "UPDATE train_jobs SET current_step=?,total_steps=? WHERE id=?",
                (request.step, request.total_steps, request.job_id),
            )
        if not generate:
            return {**base, "action": action}
        generation_round_items.assign_training(db, rid, request, version)
        return {**base, "action": action, **generation_round_items.plan(db, rid)}
