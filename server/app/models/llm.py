import os
import re
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, StringConstraints, field_validator, model_validator

from ..services.errors import ServiceError


Protocol = Literal["openai", "anthropic", "gemini"]
AuthType = Literal["default", "bearer", "x-api-key", "x-goog-api-key", "both"]
ProviderStatus = Literal["enabled", "disabled"]
ModelStatus = Literal["enabled", "disabled", "default"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
ModelKey = Annotated[str, StringConstraints(strip_whitespace=True, max_length=256, pattern=r"^[!-~]+$")]

PROTOCOL_DEFAULTS: dict[Protocol, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "/chat/completions"),
    "anthropic": ("https://api.anthropic.com/v1", "/messages"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "/models/{model}:generateContent"),
}


class ModelFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    model_key: ModelKey
    status: ModelStatus = "enabled"


class ModelInput(ModelFields):
    id: Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)] | None = None


class Model(ModelFields):
    id: int


class ProviderFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    protocol: Protocol
    base_url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]
    endpoint: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
    auth_type: AuthType = "default"
    status: ProviderStatus = "enabled"


class ProviderInput(ProviderFields):
    api_key: Annotated[SecretStr, Field(min_length=1, max_length=4096)] | None = None
    models: Annotated[list[ModelInput], Field(max_length=200)]

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        url = HttpUrl(value)
        if url.username is not None or url.password is not None or url.query is not None or url.fragment is not None:
            raise ValueError("Base URL 只能包含协议、主机、端口和路径")
        return str(url).rstrip("/")

    @field_validator("api_key")
    @classmethod
    def normalize_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        key = value.get_secret_value().strip()
        if not re.fullmatch(r"[!-~]+", key):
            raise ValueError("API Key 须为不含空格的可打印 ASCII 字符")
        return SecretStr(key)

    @model_validator(mode="after")
    def validate_configuration(self):
        path = self.endpoint.replace("{model}", "model")
        placeholders = self.endpoint.count("{model}")
        if (
            not re.fullmatch(r"/(?!/)[a-zA-Z0-9._~:/-]+", path)
            or any(part in {".", ".."} for part in path.split("/"))
            or placeholders != (1 if self.protocol == "gemini" else 0)
        ):
            raise ValueError("Endpoint 须填写以 / 开头的相对路径，且 Gemini 路径须包含一个 {model}")

        if self.protocol == "gemini":
            for model in self.models:
                model.model_key = model.model_key.removeprefix("models/")
        keys = [model.model_key for model in self.models]
        if "" in keys or len(set(keys)) != len(keys):
            raise ValueError("同一供应商内，模型 ID 须非空且不能重复")
        ids = [model.id for model in self.models if model.id is not None]
        if len(set(ids)) != len(ids):
            raise ValueError("同一模型记录不能提交多次")

        if sum(model.status == "default" for model in self.models) > 1:
            raise ValueError("只能选择一个默认模型")
        return self


class Provider(ProviderFields):
    id: int
    has_api_key: bool
    models: list[Model]


@dataclass(frozen=True)
class ConfiguredModel:
    protocol: Protocol
    base_url: str
    endpoint: str
    model_key: str
    api_key: str = field(repr=False)
    id: int = 0
    auth_type: AuthType = "default"


SCHEMA = """
BEGIN;
CREATE TABLE IF NOT EXISTS llm_providers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
    base_url TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    protocol TEXT NOT NULL CHECK (protocol IN ('openai', 'anthropic', 'gemini')),
    auth_type TEXT NOT NULL DEFAULT 'default' CHECK (auth_type IN ('default', 'bearer', 'x-api-key', 'x-goog-api-key', 'both')),
    status TEXT NOT NULL CHECK (status IN ('enabled', 'disabled')),
    api_key_ciphertext BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_id INTEGER NOT NULL REFERENCES llm_providers(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    model_key TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('enabled', 'disabled', 'default')),
    UNIQUE (provider_id, model_key)
);
CREATE UNIQUE INDEX IF NOT EXISTS llm_models_one_default ON llm_models (status) WHERE status = 'default';
COMMIT;
"""

PROVIDER_COLUMNS = "id, name, base_url, endpoint, protocol, auth_type, status, api_key_ciphertext IS NOT NULL AS has_api_key"


class LlmRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.key_path = db_path.with_name(f"{db_path.name}.llm-key")

    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return closing(connection)

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(SCHEMA)
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            columns = {column["name"] for column in connection.execute("PRAGMA table_info(llm_providers)")}
            if "auth_type" not in columns:
                connection.execute(
                    """ALTER TABLE llm_providers
                       ADD COLUMN auth_type TEXT NOT NULL DEFAULT 'default'
                       CHECK (auth_type IN ('default', 'bearer', 'x-api-key', 'x-goog-api-key', 'both'))"""
                )

    def _cipher(self, *, create: bool = False) -> Fernet:
        try:
            if create and not self.key_path.exists():
                # Configuration writers hold a SQLite write lock while creating the key.
                file = tempfile.NamedTemporaryFile(dir=self.key_path.parent, prefix=".llm-key-", delete=False)
                temporary = Path(file.name)
                try:
                    with file:
                        file.write(Fernet.generate_key())
                        file.flush()
                        os.fsync(file.fileno())
                    temporary.replace(self.key_path)
                finally:
                    temporary.unlink(missing_ok=True)
            return Fernet(self.key_path.read_bytes().strip())
        except (OSError, ValueError):
            raise ServiceError(503, "无法读取或创建 API Key 加密密钥，请检查数据库旁的 .llm-key 文件") from None

    def list(self) -> list[Provider]:
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            providers = connection.execute(f"SELECT {PROVIDER_COLUMNS} FROM llm_providers ORDER BY id DESC").fetchall()
            models = connection.execute("SELECT id, provider_id, name, model_key, status FROM llm_models ORDER BY id")
            by_provider: dict[int, list[Model]] = {row["id"]: [] for row in providers}
            for model in models:
                fields = dict(model)
                by_provider[fields.pop("provider_id")].append(Model.model_validate(fields))
            return [Provider(**dict(row), models=by_provider[row["id"]]) for row in providers]

    def get(self, provider_id: int) -> Provider:
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            return self._read_provider(connection, provider_id)

    @staticmethod
    def _read_provider(connection: sqlite3.Connection, provider_id: int) -> Provider:
        row = connection.execute(f"SELECT {PROVIDER_COLUMNS} FROM llm_providers WHERE id = ?", (provider_id,)).fetchone()
        if row is None:
            raise ServiceError(404, "供应商不存在")
        models = connection.execute(
            "SELECT id, name, model_key, status FROM llm_models WHERE provider_id = ? ORDER BY id", (provider_id,),
        )
        return Provider(**dict(row), models=[Model.model_validate(dict(model)) for model in models])

    def save(self, body: ProviderInput, provider_id: int | None = None) -> Provider:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = {} if provider_id is None else {
                model.id: model for model in self._read_provider(connection, provider_id).models
            }
            incoming = {model.id: model for model in body.models if model.id is not None}
            if incoming.keys() - existing.keys():
                raise ServiceError(409, "提交的模型不属于此供应商或已删除，请刷新后重试")
            default_model = next((model for model in body.models if model.status == "default"), None)
            if default_model is not None and body.status == "disabled":
                current_default = existing.get(default_model.id)
                if current_default is None or current_default.status != "default":
                    raise ServiceError(422, "停用的供应商不能设置新的默认模型")

            encrypted = None if body.api_key is None else self._cipher(create=True).encrypt(
                body.api_key.get_secret_value().encode("ascii"),
            )
            if provider_id is None and encrypted is None:
                raise ServiceError(422, "添加供应商时须填写 API Key")

            fields = (body.name, body.protocol, body.base_url, body.endpoint, body.auth_type, body.status)
            try:
                if provider_id is None:
                    provider_id = connection.execute(
                        """INSERT INTO llm_providers (name, protocol, base_url, endpoint, auth_type, status, api_key_ciphertext)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""", (*fields, encrypted),
                    ).lastrowid
                else:
                    connection.execute(
                        "UPDATE llm_providers SET name = ?, protocol = ?, base_url = ?, endpoint = ?, auth_type = ?, status = ? WHERE id = ?",
                        (*fields, provider_id),
                    )
                    if encrypted is not None:
                        connection.execute(
                            "UPDATE llm_providers SET api_key_ciphertext = ? WHERE id = ?", (encrypted, provider_id),
                        )
            except sqlite3.IntegrityError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise
                raise ServiceError(409, "已有同名供应商") from None

            connection.executemany("DELETE FROM llm_models WHERE id = ?", ((id_,) for id_ in existing.keys() - incoming.keys()))
            # Release renamed model keys before writing so two models can exchange keys in one edit.
            connection.executemany(
                "UPDATE llm_models SET model_key = ? WHERE id = ?",
                ((f" pending:{id_}", id_) for id_, model in incoming.items() if model.model_key != existing[id_].model_key),
            )
            if default_model is not None and body.status == "enabled":
                connection.execute("UPDATE llm_models SET status = 'enabled' WHERE status = 'default'")

            for model in body.models:
                status = "enabled" if model.status == "default" and body.status == "disabled" else model.status
                values = (model.name, model.model_key, status)
                if model.id is None:
                    connection.execute(
                        "INSERT INTO llm_models (provider_id, name, model_key, status) VALUES (?, ?, ?, ?)",
                        (provider_id, *values),
                    )
                else:
                    connection.execute("UPDATE llm_models SET name = ?, model_key = ?, status = ? WHERE id = ?", (*values, model.id))
            return self._read_provider(connection, provider_id)

    def delete(self, provider_id: int) -> None:
        with self._connect() as connection, connection:
            deleted = connection.execute("DELETE FROM llm_providers WHERE id = ?", (provider_id,))
            if deleted.rowcount != 1:
                raise ServiceError(404, "供应商不存在")

    def resolve(self, model_id: int | None = None) -> ConfiguredModel:
        where = "m.status = 'default'" if model_id is None else "m.id = ? AND m.status <> 'disabled'"
        params = () if model_id is None else (model_id,)
        with self._connect() as connection:
            row = connection.execute(
                f"""SELECT m.id, p.protocol, p.base_url, p.endpoint, p.auth_type, p.api_key_ciphertext, m.model_key
                    FROM llm_models m JOIN llm_providers p ON p.id = m.provider_id
                    WHERE p.status = 'enabled' AND {where}""", params,
            ).fetchone()
        if row is None:
            message = "尚未配置默认标注模型" if model_id is None else "模型不存在或供应商、模型已停用"
            raise ServiceError(409, message)
        fields = dict(row)
        try:
            key = self._cipher().decrypt(fields.pop("api_key_ciphertext")).decode("ascii")
        except (InvalidToken, UnicodeError):
            raise ServiceError(503, "无法解密 API Key，请重新录入供应商的 API Key") from None
        return ConfiguredModel(**fields, api_key=key)
