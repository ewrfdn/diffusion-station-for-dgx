"""Shared constraints for MCP tool arguments."""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

MAX_CAPTION = 65_536

StringId = Annotated[str, Field(min_length=1, max_length=128)]
RecordId = Annotated[int, Field(strict=True, ge=1, le=2**53 - 1)]
Offset = Annotated[int, Field(ge=0, le=2**53 - 1)]
PageSize = Annotated[int, Field(ge=1, le=100)]
CaptionPageSize = Annotated[int, Field(ge=1, le=50)]
Revision = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
TrainingStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
CaptionLength = Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)]
CaptionQuery = Annotated[str, Field(max_length=256)]
CaptionText = Annotated[
    str, Field(max_length=MAX_CAPTION, description='新标注全文。仅在明确要求清空时传入空字符串 ""。')
]
CaptionTotalScore = Annotated[int, Field(strict=True, ge=0, le=100)]
CaptionGrade = Literal["S", "A", "B", "C", "D"]
CaptionReason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
