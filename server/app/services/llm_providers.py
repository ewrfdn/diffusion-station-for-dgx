import os
import sqlite3
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from ..migrations import initialize_schema
from ..models import LLM_MODELS
from ..models.base_model import DatabaseService
from ..schemas.llm import ConfiguredModel, Provider, ProviderInput
from ..utils.errors import ServiceError
from . import llm_models

PROVIDER_COLUMNS = (
    "id, name, base_url, endpoint, protocol, auth_type, status, stream, api_key_ciphertext IS NOT NULL AS has_api_key"
)


class LlmProviderService(DatabaseService):
    def __init__(self, db_path: Path):
        super().__init__(db_path)
        self.key_path = db_path.with_name(f"{db_path.name}.llm-key")

    def initialize(self) -> None:
        initialize_schema(self.db_path, LLM_MODELS)

    def _cipher(self, *, create: bool = False) -> Fernet:
        try:
            if create and not self.key_path.exists():
                # Configuration writers hold a SQLite write lock while creating the key.
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=self.key_path.parent, prefix=".llm-key-", delete=False
                    ) as file:
                        temporary = Path(file.name)
                        file.write(Fernet.generate_key())
                        file.flush()
                        os.fsync(file.fileno())
                    temporary.replace(self.key_path)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            return Fernet(self.key_path.read_bytes().strip())
        except (OSError, ValueError):
            raise ServiceError(503, "无法读取或创建 API Key 加密密钥，请检查数据库旁的 .llm-key 文件") from None

    def list(self) -> list[Provider]:
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            providers = connection.execute(f"SELECT {PROVIDER_COLUMNS} FROM llm_providers ORDER BY id DESC").fetchall()
            by_provider = llm_models.group_by_provider(connection)
            return [Provider(**dict(row), models=by_provider.get(row["id"], [])) for row in providers]

    def get(self, provider_id: int) -> Provider:
        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            return self._read_provider(connection, provider_id)

    @staticmethod
    def _read_provider(connection: sqlite3.Connection, provider_id: int) -> Provider:
        row = connection.execute(
            f"SELECT {PROVIDER_COLUMNS} FROM llm_providers WHERE id = ?", (provider_id,)
        ).fetchone()
        if row is None:
            raise ServiceError.not_found("供应商")
        return Provider(**dict(row), models=llm_models.for_provider(connection, provider_id))

    def save(self, body: ProviderInput, provider_id: int | None = None) -> Provider:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = self._read_provider(connection, provider_id) if provider_id is not None else None
            existing = {model.id: model for model in previous.models} if previous else {}
            # A provider edit from an older client must not switch streaming off.
            stream = previous.stream if previous and "stream" not in body.model_fields_set else body.stream
            incoming = {model.id: model for model in body.models if model.id is not None}
            if incoming.keys() - existing.keys():
                raise ServiceError(409, "提交的模型不属于此供应商或已删除，请刷新后重试")
            default_model = next((model for model in body.models if model.status == "default"), None)
            if default_model is not None and body.status == "disabled":
                current_default = existing.get(default_model.id)
                if current_default is None or current_default.status != "default":
                    raise ServiceError(422, "停用的供应商不能设置新的默认模型")

            encrypted = (
                None
                if body.api_key is None
                else self._cipher(create=True).encrypt(
                    body.api_key.get_secret_value().encode("ascii"),
                )
            )
            if provider_id is None and encrypted is None:
                raise ServiceError(422, "添加供应商时须填写 API Key")

            fields = (body.name, body.protocol, body.base_url, body.endpoint, body.auth_type, body.status, stream)
            try:
                if provider_id is None:
                    provider_id = connection.execute(
                        """INSERT INTO llm_providers
                           (name, protocol, base_url, endpoint, auth_type, status, stream, api_key_ciphertext)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (*fields, encrypted),
                    ).lastrowid
                else:
                    connection.execute(
                        """UPDATE llm_providers SET name = ?, protocol = ?, base_url = ?, endpoint = ?,
                           auth_type = ?, status = ?, stream = ? WHERE id = ?""",
                        (*fields, provider_id),
                    )
                    if encrypted is not None:
                        connection.execute(
                            "UPDATE llm_providers SET api_key_ciphertext = ? WHERE id = ?",
                            (encrypted, provider_id),
                        )
            except sqlite3.IntegrityError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise
                raise ServiceError(409, "已有同名供应商") from None

            llm_models.replace_for_provider(connection, provider_id, body, existing, incoming)
            return self._read_provider(connection, provider_id)

    def delete(self, provider_id: int) -> None:
        with self._connect() as connection, connection:
            deleted = connection.execute("DELETE FROM llm_providers WHERE id = ?", (provider_id,))
            if deleted.rowcount != 1:
                raise ServiceError.not_found("供应商")

    def resolve(self, model_id: int | None = None) -> ConfiguredModel:
        with self._connect() as connection:
            row = llm_models.find_enabled(connection, model_id)
        if row is None:
            message = "尚未配置默认标注模型" if model_id is None else "模型不存在或供应商、模型已停用"
            raise ServiceError(409, message)
        fields = dict(row)
        fields["stream"] = bool(fields["stream"])
        try:
            key = self._cipher().decrypt(fields.pop("api_key_ciphertext")).decode("ascii")
        except (InvalidToken, UnicodeError):
            raise ServiceError(503, "无法解密 API Key，请重新录入供应商的 API Key") from None
        return ConfiguredModel(**fields, api_key=key)
