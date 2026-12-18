from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_REFUSAL_PHRASES = (
    "i'm sorry",
    "i cannot",
    "as an ai",
    "抱歉，我无法",
    "我无法提供",
    "不能描述",
)


@dataclass(frozen=True)
class ExportFilterRules:
    trigger_word: str = ""
    min_caption_chars: int = 8
    max_caption_chars: int = 4000
    blacklist_words: tuple[str, ...] = ()
    refusal_phrases: tuple[str, ...] = DEFAULT_REFUSAL_PHRASES
    min_width: int = 256
    min_height: int = 256

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_word": self.trigger_word,
            "min_caption_chars": self.min_caption_chars,
            "max_caption_chars": self.max_caption_chars,
            "blacklist_words": list(self.blacklist_words),
            "refusal_phrases": list(self.refusal_phrases),
            "min_width": self.min_width,
            "min_height": self.min_height,
        }


@dataclass
class PreviewSnapshot:
    snapshot_id: str
    created_at: float
    source_task_ids: list[str]
    collection_ids: list[str]
    source_revision: str
    filter_rules: ExportFilterRules
    items: list[dict[str, Any]]
