"""Shared text for caption requests across all provider protocols."""

from ...schemas.llm import CaptionRequest, ReferencePart

REFERENCE_INTRO_TEXT = "以下是人物参考图，用于识别截图中的人物。"
REFERENCE_ACK_TEXT = "已了解以上人物参考。"
TARGET_PROMPT_TEXT = "请标注这张截图。"
USER_PROMPT_ACK_TEXT = "已了解以上规则，请发送图片。"
USER_PROMPT_WITH_REFS_ACK_TEXT = "已了解以上规则和人物参考，请发送图片。"
USER_TARGET_PROMPT_TEXT = "请严格按照上述规则输出这张图片的纯文本描述。"


def reference_label(ref: ReferencePart) -> str:
    return f"参考图 {ref.index}：{ref.description}" if ref.description else f"参考图 {ref.index}"


def acknowledgement(request: CaptionRequest) -> str:
    if request.use_user_prompt:
        return USER_PROMPT_WITH_REFS_ACK_TEXT if request.references else USER_PROMPT_ACK_TEXT
    return REFERENCE_ACK_TEXT


def target_text(request: CaptionRequest) -> str:
    return USER_TARGET_PROMPT_TEXT if request.use_user_prompt else TARGET_PROMPT_TEXT
