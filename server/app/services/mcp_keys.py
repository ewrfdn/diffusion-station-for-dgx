import hashlib
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from cryptography.fernet import InvalidToken

from ..migrations import initialize_schema
from ..models import MCP_MODELS
from ..models.base_model import DatabaseService
from ..utils.errors import ServiceError
from ..utils.time import utc_now
from .mcp_key_cipher import load_cipher

METADATA = "id, name, masked_key, enabled, source, created_at, last_used_at"


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _mask(token: str) -> str:
    if len(token) < 16:
        return "••••••••"
    return f"{token[:4]}••••••••{token[-4:]}"


def _metadata(row: sqlite3.Row) -> dict:
    return {**dict(row), "enabled": bool(row["enabled"])}


class McpKeyService(DatabaseService):
    def __init__(self, db_path: Path, env_key: str = ""):
        super().__init__(db_path)
        self.key_path = db_path.with_name(f"{db_path.name}.mcp-key")
        self._env_key = env_key

    @contextmanager
    def _connect(self):
        try:
            with super()._connect() as conn, conn:
                yield conn
        except sqlite3.Error:
            raise ServiceError(503, "MCP 密钥数据库暂不可用") from None

    def initialize(self) -> None:
        try:
            initialize_schema(self.db_path, MCP_MODELS)
        except sqlite3.Error:
            raise ServiceError(503, "MCP 密钥数据库暂不可用") from None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Keep disabled/deleted state per environment key across rotations.
            digest = _digest(self._env_key)
            conn.execute(
                "UPDATE mcp_keys SET visible = 0 WHERE source = 'env' AND visible = 1 AND token_hash <> ?",
                (digest,),
            )
            if not self._env_key:
                return
            old = conn.execute("SELECT visible, deleted FROM mcp_keys WHERE token_hash = ?", (digest,)).fetchone()
            if old and (old["visible"] or old["deleted"]):
                return
            name = "MCP_API_KEY"
            suffix = 1
            while conn.execute("SELECT 1 FROM mcp_keys WHERE visible = 1 AND name = ?", (name,)).fetchone():
                suffix += 1
                name = f"MCP_API_KEY ({suffix})"
            conn.execute(
                """INSERT INTO mcp_keys(name, masked_key, token_hash, source, created_at)
                   VALUES (?, ?, ?, 'env', ?)
                   ON CONFLICT(token_hash) DO UPDATE SET visible = 1, name = excluded.name""",
                (name, _mask(self._env_key), digest, utc_now()),
            )

    def list(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {METADATA} FROM mcp_keys WHERE visible = 1 ORDER BY id DESC")
            return [_metadata(row) for row in rows]

    @staticmethod
    def _get(conn: sqlite3.Connection, key_id: int) -> dict:
        row = conn.execute(f"SELECT {METADATA} FROM mcp_keys WHERE id = ? AND visible = 1", (key_id,)).fetchone()
        if row is None:
            raise ServiceError.not_found("MCP 密钥")
        return _metadata(row)

    def create(self, name: str) -> dict:
        name = name.strip()
        if not 1 <= len(name) <= 80:
            raise ServiceError(422, "MCP 密钥名称须为 1 至 80 个字符")
        token = "mcp_" + secrets.token_urlsafe(32)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM mcp_keys WHERE name = ? AND visible = 1", (name,)).fetchone():
                raise ServiceError(409, "已有同名 MCP 密钥")
            ciphertext = load_cipher(conn, self.key_path, create=True).encrypt(token.encode())
            key_id = conn.execute(
                """INSERT INTO mcp_keys(name, masked_key, token_hash, ciphertext, source, created_at)
                   VALUES (?, ?, ?, ?, 'managed', ?)""",
                (name, _mask(token), _digest(token), ciphertext, utc_now()),
            ).lastrowid
            return {**self._get(conn, key_id), "token": token}

    def reveal(self, key_id: int) -> str:
        with self._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT source, token_hash, ciphertext FROM mcp_keys WHERE id = ? AND visible = 1", (key_id,)
            ).fetchone()
            if row is None:
                raise ServiceError.not_found("MCP 密钥")
            token = self._env_key
            if row["source"] == "managed":
                try:
                    token = load_cipher(conn, self.key_path).decrypt(row["ciphertext"]).decode("ascii")
                except (InvalidToken, TypeError, UnicodeError):
                    raise ServiceError(503, "无法解密 MCP 密钥，请检查数据库与 .mcp-key 文件") from None
            if not secrets.compare_digest(_digest(token), row["token_hash"]):
                raise ServiceError(503, "MCP 密钥与存储的摘要不匹配")
            return token

    def set_enabled(self, key_id: int, enabled: bool) -> dict:
        with self._connect() as conn:
            conn.execute("UPDATE mcp_keys SET enabled = ? WHERE id = ? AND visible = 1", (enabled, key_id))
            return self._get(conn, key_id)

    def delete(self, key_id: int) -> None:
        # Keep a revocation digest even if a managed token was copied into MCP_API_KEY.
        with self._connect() as conn:
            deleted = conn.execute(
                """UPDATE mcp_keys SET deleted = 1, visible = 0, enabled = 0,
                          name = '', masked_key = '', ciphertext = NULL, last_used_at = NULL
                   WHERE id = ? AND visible = 1""",
                (key_id,),
            )
            if deleted.rowcount != 1:
                raise ServiceError.not_found("MCP 密钥")

    def authenticate(self, token: str) -> int | None:
        # Resolve "no active keys" and "bad token" from the same SQLite snapshot.
        with self._connect() as conn:
            return conn.execute(
                """SELECT CASE WHEN EXISTS (SELECT 1 FROM mcp_keys WHERE visible = 1 AND enabled = 1)
                       THEN (SELECT id FROM mcp_keys WHERE token_hash = ? AND visible = 1 AND enabled = 1)
                       ELSE 0 END""",
                (_digest(token),),
            ).fetchone()[0]

    def mark_used(self, key_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE mcp_keys SET last_used_at = :now
                   WHERE id = :id AND visible = 1 AND enabled = 1
                     AND (last_used_at IS NULL OR last_used_at < :now)""",
                {"id": key_id, "now": utc_now()},
            )
