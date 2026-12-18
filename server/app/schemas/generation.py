from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_IMAGE_BYTES = 128 * 1024 * 1024
Counter = Annotated[int, Field(ge=0, lt=2**63, strict=True)]
Identifier = Annotated[str, Field(min_length=1, max_length=255)]


class ValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: Identifier
    run_token: Identifier
    request_id: Identifier
    step: Counter
    total_steps: Annotated[int, Field(gt=0, lt=2**63, strict=True)]
    reason: Literal["initial", "periodic", "final", "resume"]
    checkpoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: Identifier
    run_token: Identifier
    round_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$")
    generated_image_id: str = Field(pattern=r"^gi_[0-9a-f]{32}([0-9a-f]{32})?$")
    retry_count: Counter
    prompt_index: Counter
    status: Literal["succeeded", "failed"]
    file_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    file_size_bytes: int | None = Field(default=None, gt=0, le=MAX_IMAGE_BYTES, strict=True)
    width: int | None = Field(default=None, gt=0, le=8192, strict=True)
    height: int | None = Field(default=None, gt=0, le=8192, strict=True)
    elapsed_ms: Counter | None = None
    error_detail: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def check_file(self):
        values = (self.file_sha256, self.file_size_bytes, self.width, self.height)
        if self.status == "succeeded":
            if None in values or self.error_detail:
                raise ValueError("成功回执应提供完整的文件信息")
        elif any(v is not None for v in values):
            raise ValueError("失败回执不能包含原图信息")
        return self
