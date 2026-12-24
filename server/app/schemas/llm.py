import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

# Shared by captioning and DPO scoring. Connectivity probes have a separate budget.
ANNOTATION_MAX_OUTPUT_TOKENS = 100_000

Protocol = Literal["openai", "anthropic", "gemini"]
AuthType = Literal["default", "bearer", "x-api-key", "x-goog-api-key", "both"]
ProviderStatus = Literal["enabled", "disabled"]
ModelStatus = Literal["enabled", "disabled", "default"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
ModelKey = Annotated[str, StringConstraints(strip_whitespace=True, max_length=256, pattern=r"^[!-~]+$")]

PROTOCOL_DEFAULTS: dict[Protocol, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "/chat/completions"),
    "anthropic": ("https://api.anthropic.com/v1", "/messages"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "/models/{model}:generateContent"),
}


class ModelFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    model_key: ModelKey
    status: ModelStatus = "enabled"


class ModelInput(ModelFields):
    id: Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)] | None = None


class Model(ModelFields):
    id: int


class ProviderFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    protocol: Protocol
    base_url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]
    endpoint: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
    auth_type: AuthType = "default"
    status: ProviderStatus = "enabled"


class ProviderInput(ProviderFields):
    stream: bool = Field(default=False, strict=True)
    api_key: Annotated[SecretStr, Field(min_length=1, max_length=4096)] | None = None
    models: Annotated[list[ModelInput], Field(max_length=200)]

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        url = HttpUrl(value)
        if url.username is not None or url.password is not None or url.query is not None or url.fragment is not None:
            raise ValueError("Base URL 只能包含协议、主机、端口和路径")
        return str(url).rstrip("/")

    @field_validator("api_key")
    @classmethod
    def normalize_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        key = value.get_secret_value().strip()
        if not re.fullmatch(r"[!-~]+", key):
            raise ValueError("API Key 须为不含空格的可打印 ASCII 字符")
        return SecretStr(key)

    @model_validator(mode="after")
    def validate_configuration(self):
        path = self.endpoint.replace("{model}", "model")
        placeholders = self.endpoint.count("{model}")
        if (
            not re.fullmatch(r"/(?!/)[a-zA-Z0-9._~:/-]+", path)
            or any(part in {".", ".."} for part in path.split("/"))
            or placeholders != (1 if self.protocol == "gemini" else 0)
        ):
            raise ValueError("Endpoint 须填写以 / 开头的相对路径，且 Gemini 路径须包含一个 {model}")

        if self.protocol == "gemini":
            for model in self.models:
                model.model_key = model.model_key.removeprefix("models/")
        keys = [model.model_key for model in self.models]
        if "" in keys or len(set(keys)) != len(keys):
            raise ValueError("同一供应商内，模型 ID 须非空且不能重复")
        ids = [model.id for model in self.models if model.id is not None]
        if len(set(ids)) != len(ids):
            raise ValueError("同一模型记录不能提交多次")

        if sum(model.status == "default" for model in self.models) > 1:
            raise ValueError("只能选择一个默认模型")
        return self


class Provider(ProviderFields):
    id: int
    stream: bool
    has_api_key: bool
    models: list[Model]


@dataclass(frozen=True)
class ConfiguredModel:
    protocol: Protocol
    base_url: str
    endpoint: str
    model_key: str
    api_key: str = field(repr=False)
    id: int = 0
    auth_type: AuthType = "default"
    stream: bool = False


@dataclass(frozen=True, slots=True)
class EncodedImage:
    mime_type: str
    base64_data: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ReferencePart:
    index: int
    description: str
    image: EncodedImage


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class CaptionAnnotation:
    caption: str | None
    attribute: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CallResult:
    attempt: int
    status: Literal["succeeded", "failed"]
    text: str | None
    usage: TokenUsage
    raw_usage: dict[str, Any] | None
    http_status: int | None
    error: str | None
    latency_ms: int
    started_at: str
    finished_at: str
    prefix_hash: str
    annotation: CaptionAnnotation | None = None


@dataclass(frozen=True, slots=True)
class CaptionRequest:
    system_prompt: str
    references: Sequence[ReferencePart]
    target_image: EncodedImage
    max_output_tokens: int
    use_user_prompt: bool
    cache_key: str | None
    annotation_schema: dict[str, Any] | None = None

    @property
    def effective_system(self) -> str:
        return "" if self.use_user_prompt else self.system_prompt
