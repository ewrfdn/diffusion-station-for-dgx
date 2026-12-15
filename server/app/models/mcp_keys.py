import hashlib
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from ..services.errors import ServiceError


SCHEMA = """
CREATE TABLE IF NOT EXISTS mcp_keys (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL COLLATE NOCASE,
    masked_key    TEXT NOT NULL,
    token_hash    BLOB NOT NULL UNIQUE,
    ciphertext    BLOB,
    source        TEXT NOT NULL CHECK (source IN ('managed', 'env')),
    enabled       INTEGER NOT NULL DEFAULT 1,
    visible       INTEGER NOT NULL DEFAULT 1,
    deleted       INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    last_used_at  TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS mcp_keys_name ON mcp_keys(name) WHERE visible = 1;
CREATE TABLE IF NOT EXISTS mcp_key_cipher (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    fingerprint BLOB NOT NULL
);
"""

METADATA = "id, name, masked_key, enabled, source, created_at, last_used_at"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _mask(token: str) -> str:
    if len(token) < 16:
        return "••••••••"
    return f"{token[:4]}••••••••{token[-4:]}"


def _metadata(row: sqlite3.Row) -> dict:
    return {**dict(row), "enabled": bool(row["enabled"])}


class McpKeyRepository:
    def __init__(self, db_path: Path, env_key: str = ""):
        self.db_path = db_path
        self.key_path = db_path.with_name(f"{db_path.name}.mcp-key")
        self._env_key = env_key

    @contextmanager
    def _connect(self):
        try:
            with closing(sqlite3.connect(self.db_path, timeout=10)) as conn, conn:
                conn.row_factory = sqlite3.Row
                yield conn
        except sqlite3.Error:
            raise ServiceError(503, "MCP 密钥数据库暂不可用") from None

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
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
                (name, _mask(self._env_key), digest, _now()),
            )

    def _cipher(self, conn: sqlite3.Connection, *, create: bool = False) -> Fernet:
        # Only the first writer, under BEGIN IMMEDIATE, can provision a private key.
        # A fingerprint survives deletion of the final token and detects a wrong backup.
        row = conn.execute("SELECT fingerprint FROM mcp_key_cipher WHERE id = 1").fetchone()
        try:
            if create and row is None and not self.key_path.exists():
                fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(Fernet.generate_key())
                    stream.flush()
                    os.fsync(stream.fileno())
            raw = self.key_path.read_bytes().strip()
            cipher = Fernet(raw)
        except (OSError, ValueError):
            raise ServiceError(503, "无法读取或创建 MCP 加密密钥，请检查并恢复数据库旁的 .mcp-key 文件") from None
        fingerprint = hashlib.sha256(raw).digest()
        if create and row is None:
            conn.execute("INSERT INTO mcp_key_cipher VALUES (1, ?)", (fingerprint,))
        elif row is None or not secrets.compare_digest(row["fingerprint"], fingerprint):
            raise ServiceError(503, "MCP 加密密钥不匹配，请恢复原 .mcp-key 文件")
        return cipher

    def list(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {METADATA} FROM mcp_keys WHERE visible = 1 ORDER BY id DESC")
            return [_metadata(row) for row in rows]

    @staticmethod
    def _get(conn: sqlite3.Connection, key_id: int) -> dict:
        row = conn.execute(f"SELECT {METADATA} FROM mcp_keys WHERE id = ? AND visible = 1", (key_id,)).fetchone()
        if row is None:
            raise ServiceError(404, "MCP 密钥不存在")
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
            ciphertext = self._cipher(conn, create=True).encrypt(token.encode())
            key_id = conn.execute(
                """INSERT INTO mcp_keys(name, masked_key, token_hash, ciphertext, source, created_at)
                   VALUES (?, ?, ?, ?, 'managed', ?)""",
                (name, _mask(token), _digest(token), ciphertext, _now()),
            ).lastrowid
            return {**self._get(conn, key_id), "token": token}

    def reveal(self, key_id: int) -> str:
        with self._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT source, token_hash, ciphertext FROM mcp_keys WHERE id = ? AND visible = 1", (key_id,)
            ).fetchone()
            if row is None:
                raise ServiceError(404, "MCP 密钥不存在")
            token = self._env_key
            if row["source"] == "managed":
                try:
                    token = self._cipher(conn).decrypt(row["ciphertext"]).decode("ascii")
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
                raise ServiceError(404, "MCP 密钥不存在")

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
                {"id": key_id, "now": _now()},
            )
