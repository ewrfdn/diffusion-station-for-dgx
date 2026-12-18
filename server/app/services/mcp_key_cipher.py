import hashlib
import os
import secrets
import sqlite3
from pathlib import Path

from cryptography.fernet import Fernet

from ..utils.errors import ServiceError


def load_cipher(conn: sqlite3.Connection, key_path: Path, *, create: bool = False) -> Fernet:
    # Only the first writer, under BEGIN IMMEDIATE, can provision a private key.
    # A fingerprint survives deletion of the final token and detects a wrong backup.
    row = conn.execute("SELECT fingerprint FROM mcp_key_cipher WHERE id = 1").fetchone()
    try:
        if create and row is None and not key_path.exists():
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(Fernet.generate_key())
                stream.flush()
                os.fsync(stream.fileno())
        raw = key_path.read_bytes().strip()
        cipher = Fernet(raw)
    except (OSError, ValueError):
        raise ServiceError(503, "无法读取或创建 MCP 加密密钥，请检查并恢复数据库旁的 .mcp-key 文件") from None
    fingerprint = hashlib.sha256(raw).digest()
    if create and row is None:
        conn.execute("INSERT INTO mcp_key_cipher VALUES (1, ?)", (fingerprint,))
    elif row is None or not secrets.compare_digest(row["fingerprint"], fingerprint):
        raise ServiceError(503, "MCP 加密密钥不匹配，请恢复原 .mcp-key 文件")
    return cipher
