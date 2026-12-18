from datetime import UTC, datetime
from uuid import uuid4


def make_id(prefix: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"
