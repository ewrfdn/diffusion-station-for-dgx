"""Strict, versioned inputs for human reviews and model votes."""

from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from .val_prompts import MAX_VAL_PROMPTS

Id = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[A-Za-z0-9_-]+$")]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Index = Annotated[int, Field(strict=True, ge=1, le=32)]
Code = Annotated[str, Field(min_length=1, max_length=64)]


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CandidateScore(StrictInput):
    candidate_id: Id
    reward: Number
    components: dict[Code, Number] | None = Field(default=None, max_length=32)


class ReviewContent(StrictInput):
    version: int = Field(ge=1, le=1)
    decision: Literal[
        "pair", "tie", "both_bad", "skip", "unsure", "withdrawn", "scored"
    ]
    chosen_id: Id | None = None
    rejected_id: Id | None = None
    scores: list[CandidateScore] | None = Field(
        default=None, min_length=1, max_length=32
    )
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: str | None = Field(default=None, max_length=2000)
    reason_codes: list[Code] | None = Field(default=None, max_length=32)
    based_on_ids: list[Id] | None = Field(default=None, max_length=64)
    display_order: list[Id] | None = Field(default=None, min_length=1, max_length=32)
    presentation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def check_shape(self):
        if self.decision == "pair":
            if (
                not self.chosen_id
                or not self.rejected_id
                or self.chosen_id == self.rejected_id
            ):
                raise ValueError("请选择两张不同的候选图")
        elif self.chosen_id or self.rejected_id:
            raise ValueError("仅胜负判断可以指定候选图")
        if (self.decision == "scored") != (self.scores is not None):
            raise ValueError("逐图打分需要所有候选图的分数")
        if self.presentation_id and not self.display_order:
            raise ValueError("缺少盲评展示顺序")
        return self


class ReviewRequest(StrictInput):
    prompt_item_id: Id
    expected_revision: int = Field(ge=0, lt=2**63 - 1)
    kind: Literal["pairwise", "rewards"] = "pairwise"
    rubric_version: str = Field(default="v1", pattern=r"^[a-zA-Z0-9_.-]{1,64}$")


class AnnotationRequest(ReviewRequest):
    request_id: Id
    role: Literal["vote", "decision"]
    validate_json: ReviewContent

    @model_validator(mode="after")
    def check_kind(self):
        value = self.validate_json
        if value.decision == "withdrawn" and self.role != "decision":
            raise ValueError("仅可撤回已有裁决")
        if value.based_on_ids and self.role != "decision":
            raise ValueError("仅裁决可引用原票")
        if self.kind == "rewards" and value.decision not in (
            "scored",
            "skip",
            "withdrawn",
        ):
            raise ValueError("逐图评分仅可打分、跳过或撤回")
        if self.kind == "pairwise" and value.decision == "scored":
            raise ValueError("胜负标注不可填写分数")
        return self


class ReviewModel(StrictInput):
    model_id: int = Field(gt=0, lt=2**63)
    template_id: int | None = Field(default=None, gt=0, lt=2**63)


class ModelReviewRequest(ReviewRequest, ReviewModel):
    kind: Literal["rewards"] = "rewards"
    rubric_version: Literal["v1"] = "v1"


class BatchReviewRequest(ReviewModel):
    kind: Literal["rewards"] = "rewards"
    concurrency: int = Field(default=1, ge=1, lt=2**63)
    skip_annotated: bool = True
    prompt_item_ids: list[Id] | None = Field(default=None, min_length=1, max_length=MAX_VAL_PROMPTS)
    exclude_prompt_item_ids: list[Id] = Field(default_factory=list, max_length=MAX_VAL_PROMPTS)


class BatchReviewCreate(BatchReviewRequest):
    preview_token: str = Field(pattern=r"^[a-f0-9]{64}$")


class BatchReviewRetry(StrictInput):
    retry_unknown: bool = False


AbsoluteScore = Annotated[Number, Field(ge=0, le=100)]


class ManualScore(StrictInput):
    candidate_id: Id
    score: AbsoluteScore


class RepairRequest(StrictInput):
    prompt_item_id: Id
    source_candidate_id: Id
    request_id: Id
    expected_revision: int = Field(ge=0, lt=2**63 - 1)
    score: AbsoluteScore
    evidence: str | None = Field(default=None, max_length=2000)


class ScorePatch(ReviewRequest):
    request_id: Id
    role: ClassVar[str] = "decision"
    kind: Literal["rewards"] = "rewards"
    rubric_version: Literal["v1"] = "v1"
    scores: list[ManualScore] = Field(min_length=1, max_length=32)
    evidence: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def unique_candidates(self):
        if len({s.candidate_id for s in self.scores}) != len(self.scores):
            raise ValueError("请勿重复填写同一张图片的分数")
        return self


Evidence = Annotated[str, Field(min_length=1, max_length=200, pattern=r"\S")]
ComponentName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"\S")]


class ImageScore(StrictInput):
    i: Index
    score: AbsoluteScore
    evidence: Evidence
    components: dict[ComponentName, AbsoluteScore | None] = Field(
        default_factory=dict, max_length=32, json_schema_extra={"additionalProperties": False}
    )


class ScoredVote(StrictInput):
    decision: Literal["scored"]
    scores: list[ImageScore] = Field(min_length=1, max_length=32)


class SkippedVote(StrictInput):
    decision: Literal["skip"]
    evidence: Evidence


class JudgeVote(RootModel[Annotated[ScoredVote | SkippedVote, Field(discriminator="decision")]]):
    """按发送顺序逐图给出绝对分数。只有整组无法判读时才跳过并说明原因。"""
