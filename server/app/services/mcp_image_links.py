"""Stateless, time-limited access to individual originals returned by MCP."""

import hmac
import json
import os
import re
import secrets
from base64 import urlsafe_b64encode
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time
from urllib.parse import quote, urlencode

from ..models.base_model import DatabaseService
from ..schemas.image_cache import ImageType

IMAGE_PATH = "/mcp/images"
LIFETIME = 24 * 60 * 60
SOURCES: dict[str, ImageType] = {
    "caption_items": "caption",
    "lora_eval_samples": "eval_sample",
    "preference_candidates": "preference_candidate",
}


def _signing_key(db_path: Path) -> bytes:
    # Startup holds worker_lock for this database. Publish only a complete key.
    path = db_path.with_name(f"{db_path.name}.mcp-images.key")
    if not path.exists():
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".key", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(secrets.token_bytes(32))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    secret = path.read_bytes()
    if len(secret) != 32:
        raise ValueError("MCP 图片签名密钥无效，请检查数据库旁的 .mcp-images.key 文件")
    return secret


class McpImageLinks(DatabaseService):
    def __init__(self, db_path: Path):
        super().__init__(db_path)
        self._secret = _signing_key(db_path)

    def _signature(self, table: str, item_id: str, version: str, key: str, expires: str) -> str:
        payload = json.dumps(
            ["v1", "GET", IMAGE_PATH, table, item_id, version, key, expires], separators=(",", ":")
        ).encode()
        digest = hmac.digest(self._secret, payload, "sha256")
        return urlsafe_b64encode(digest).decode("ascii").rstrip("=")

    def issue(self, origin: str, key_id: int, table: str, item_id: str, version: str) -> dict[str, str]:
        if table not in SOURCES:
            raise ValueError("不支持的图片来源")
        expires = int(time()) + LIFETIME
        signature = self._signature(table, item_id, version, str(key_id), str(expires))
        params = urlencode({"type": table, "k": key_id, "g": version, "exp": expires, "sig": signature})
        return {
            "image_url": f"{origin}{IMAGE_PATH}/{quote(item_id, safe='')}?{params}",
            "image_expires_at": datetime.fromtimestamp(expires, UTC).isoformat().replace("+00:00", "Z"),
        }

    def authorize(self, item_id: str, params: list[tuple[str, str]]) -> ImageType | None:
        # Reject duplicate parameters and verify the entire grant before touching SQLite.
        query = dict(params)
        if len(params) != 5 or query.keys() != {"type", "k", "g", "exp", "sig"}:
            return None
        kind = SOURCES.get(query["type"])
        key, version, expires = query["k"], query["g"], query["exp"]
        if (not kind or not re.fullmatch(r"[1-9][0-9]{0,18}", key)
                or not re.fullmatch(r"[0-9]{1,12}", expires) or not query["sig"].isascii()):
            return None
        now = int(time())
        if not now < int(expires) <= now + LIFETIME:
            return None
        expected = self._signature(query["type"], item_id, version, key, expires)
        if not hmac.compare_digest(expected, query["sig"]):
            return None

        # Check the live record even on an image cache hit. The workbench can
        # preview recycled captions, but a shared link must stop at soft deletion.
        with self._connect() as db:
            db.execute("BEGIN")
            if not db.execute(
                "SELECT 1 FROM mcp_keys WHERE id=? AND visible=1 AND enabled=1", (key,)
            ).fetchone():
                return None
            if kind == "caption":
                sql = """SELECT 1 FROM caption_items i JOIN caption_collections c ON c.id=i.collection_id
                         WHERE i.id=? AND i.file_sha256=? AND i.status='active' AND c.status='active'"""
            elif kind == "preference_candidate":
                sql = """SELECT 1 FROM preference_review_candidates c
                         JOIN preference_groups p ON p.id=c.group_id AND p.group_type='DPO'
                         WHERE c.id=? AND c.generated_image_id=? AND c.status='succeeded'
                           AND c.file_state='available'"""
            else:
                sql = """SELECT 1 FROM lora_eval_samples s
                         JOIN lora_eval_runs r ON r.id=s.run_id AND r.type='evaluation'
                         JOIN generated_images g ON g.id=s.generated_image_id AND g.origin='eval_sample'
                         WHERE s.id=? AND s.generated_image_id=? AND s.status='succeeded'
                           AND g.status='succeeded' AND g.file_state IN ('unverified','available')"""
            return kind if db.execute(sql, (item_id, version)).fetchone() else None
