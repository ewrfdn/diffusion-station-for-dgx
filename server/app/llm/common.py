"""Token normalization shared by the three providers."""

from typing import Any


def token_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None
