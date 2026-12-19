"""Model operations use the caller's provider transaction."""

import sqlite3

from ..schemas.llm import Model, ModelInput, ProviderInput


def group_by_provider(connection: sqlite3.Connection) -> dict[int, list[Model]]:
    rows = connection.execute("SELECT id, provider_id, name, model_key, status FROM llm_models ORDER BY id")
    grouped: dict[int, list[Model]] = {}
    for row in rows:
        fields = dict(row)
        provider_id = fields.pop("provider_id")
        grouped.setdefault(provider_id, []).append(Model.model_validate(fields))
    return grouped


def for_provider(connection: sqlite3.Connection, provider_id: int) -> list[Model]:
    rows = connection.execute(
        "SELECT id, name, model_key, status FROM llm_models WHERE provider_id = ? ORDER BY id",
        (provider_id,),
    )
    return [Model.model_validate(dict(row)) for row in rows]


def replace_for_provider(
    connection: sqlite3.Connection,
    provider_id: int,
    body: ProviderInput,
    existing: dict[int, Model],
    incoming: dict[int, ModelInput],
) -> None:
    connection.executemany("DELETE FROM llm_models WHERE id = ?", ((id_,) for id_ in existing.keys() - incoming.keys()))
    # Release renamed model keys before writing so two models can exchange keys in one edit.
    connection.executemany(
        "UPDATE llm_models SET model_key = ? WHERE id = ?",
        ((f" pending:{id_}", id_) for id_, model in incoming.items() if model.model_key != existing[id_].model_key),
    )
    if body.status == "enabled" and any(model.status == "default" for model in body.models):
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
            connection.execute(
                "UPDATE llm_models SET name = ?, model_key = ?, status = ? WHERE id = ?", (*values, model.id)
            )


def find_enabled(connection: sqlite3.Connection, model_id: int | None) -> sqlite3.Row | None:
    where = "m.status = 'default'" if model_id is None else "m.id = ? AND m.status <> 'disabled'"
    params = () if model_id is None else (model_id,)
    return connection.execute(
        f"""SELECT m.id, p.protocol, p.base_url, p.endpoint, p.auth_type, p.stream, p.api_key_ciphertext, m.model_key
            FROM llm_models m JOIN llm_providers p ON p.id = m.provider_id
            WHERE p.status = 'enabled' AND {where}""",
        params,
    ).fetchone()
