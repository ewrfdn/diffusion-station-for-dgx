"""Shared text for caption requests across all provider protocols."""

import json
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from ...config import PROJECT_ROOT
from ...schemas.llm import CaptionRequest, ReferencePart
from ...schemas.prompts import PromptTemplate
from ...schemas.tasks import CaptionSnapshot
from ...utils.errors import ServiceError

REFERENCES_DIR = PROJECT_ROOT / "skills" / "annotate-anime-style" / "references"
REFERENCE_INTRO_TEXT = "以下是人物参考图，用于识别截图中的人物。"
REFERENCE_ACK_TEXT = "已了解以上人物参考。"
TARGET_PROMPT_TEXT = "请标注这张截图。"
USER_PROMPT_ACK_TEXT = "已了解以上规则，请发送图片。"
USER_PROMPT_WITH_REFS_ACK_TEXT = "已了解以上规则和人物参考，请发送图片。"
USER_TARGET_PROMPT_TEXT = "请严格按照上述规则输出这张图片的纯文本描述。"
ANNOTATION_TARGET_TEXT = (
    "仅标注本条消息中的目标图片，前面的参考图不参与评分。"
    "只返回符合上述 JSON Schema 的单个 JSON 对象，不要输出数组、Markdown 代码块或额外说明。"
)


def load_annotation_schema() -> tuple[str, dict[str, Any]]:
    """Use the same schema for model requests and already annotated imports."""
    try:
        schema_text = (REFERENCES_DIR / "annotation.schema.json").read_text(encoding="utf-8").strip()
        schema = json.loads(schema_text)
        Draft202012Validator.check_schema(schema)
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError
    except (OSError, ValueError, SchemaError) as error:
        raise ServiceError(500, "无法加载标注 JSON Schema，请检查 annotate-anime-style/references") from error
    return schema_text, schema


def build_annotation_prompt(template: str) -> tuple[str, dict[str, Any]]:
    """Freeze the examples and the exact schema together with the configured template."""
    schema_text, schema = load_annotation_schema()
    try:
        examples = (REFERENCES_DIR / "examples.md").read_text(encoding="utf-8").strip()
        if not examples:
            raise ValueError
    except (OSError, ValueError) as error:
        raise ServiceError(500, "无法加载标注示例或 JSON Schema，请检查 annotate-anime-style/references") from error

    prompt = (
        f"{template}\n\n{examples}\n\n"
        f"# 单张图片的输出格式（annotation.schema.json）\n\n{schema_text}\n\n"
        "每次请求只有最后一张图片是标注目标。无论有多少张参考图，始终按以上 Schema 输出一个 JSON 对象。"
    )
    return prompt, schema


def snapshot_prompt(template: PromptTemplate) -> CaptionSnapshot:
    if template.template_type != "caption":
        raise ServiceError(422, "图片标注任务只能使用单图标注模板")
    prompt, schema = build_annotation_prompt(template.content)
    return CaptionSnapshot(
        template_name=template.name, prompt_role=template.role, system_prompt=prompt, annotation_schema=schema
    )


def reference_label(ref: ReferencePart) -> str:
    return f"参考图 {ref.index}：{ref.description}" if ref.description else f"参考图 {ref.index}"


def acknowledgement(request: CaptionRequest) -> str:
    if request.use_user_prompt:
        return USER_PROMPT_WITH_REFS_ACK_TEXT if request.references else USER_PROMPT_ACK_TEXT
    return REFERENCE_ACK_TEXT


def target_text(request: CaptionRequest) -> str:
    if request.annotation_schema is not None:
        return ANNOTATION_TARGET_TEXT
    return USER_TARGET_PROMPT_TEXT if request.use_user_prompt else TARGET_PROMPT_TEXT
