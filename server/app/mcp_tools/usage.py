from asyncio import to_thread
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..utils.errors import ServiceError

SKILL_DIR = Path(__file__).resolve().parents[2] / "skill"


def _read_usage_doc(filename: str) -> str:
    path = SKILL_DIR / filename
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise ServiceError(404, "使用文档不可用")
        return path.read_text(encoding="utf-8")
    except (OSError, RuntimeError, UnicodeError) as exc:
        raise ServiceError(404, "使用文档不可用，请检查服务端的 skill.md") from exc


def register_usage_tools(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False), structured_output=False)
    async def get_usage_doc(filename: Literal["skill.md"] = "skill.md") -> str:
        """读取 MCP 使用指南，包含标注审阅与评分、普通 LoRA 验证图评分、训练查询和模板创建的参数与示例。默认返回 skill.md 的 Markdown 原文。"""
        return await to_thread(_read_usage_doc, filename)
