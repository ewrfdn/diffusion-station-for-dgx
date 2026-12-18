from peewee import Check, Default, IntegerField, TextField

from .base_model import BaseModel


class ValPromptEmbedding(BaseModel):
    encoding_key = TextField(
        primary_key=True, constraints=[Check("length(encoding_key) = 64 AND encoding_key NOT GLOB '*[^0-9a-f]*'")]
    )
    prompt_text = TextField(constraints=[Check("length(prompt_text) > 0")])
    encoder_config_json = TextField(constraints=[Check("json_type(encoder_config_json) = 'object'")])
    first_prompt_json = TextField(constraints=[Check("json_type(first_prompt_json) = 'object'")])
    status = TextField(
        constraints=[Default("'pending'"), Check("status IN ('pending','building','ready','failed','evicted')")]
    )
    build_token = TextField(null=True)
    lease_until = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_bytes = IntegerField(null=True)
    error_detail = TextField(null=True)
    created_at = TextField()
    updated_at = TextField()
    last_used_at = TextField(null=True)

    class Meta:
        table_name = "val_prompt_embeddings"
        constraints = (
            Check(
                "json_type(first_prompt_json, '$.seed') IS 'integer' "
                "AND json_type(first_prompt_json, '$.index') IS 'integer' "
                "AND json_type(first_prompt_json, '$.label') IS 'text' "
                "AND json_type(first_prompt_json, '$.set_id') IS 'text'"
            ),
            Check(
                "(status = 'building' AND build_token IS NOT NULL AND lease_until IS NOT NULL) "
                "OR (status <> 'building' AND build_token IS NULL AND lease_until IS NULL)"
            ),
            Check(
                "status <> 'ready' OR (file_sha256 IS NOT NULL AND length(file_sha256) = 64 "
                "AND file_sha256 NOT GLOB '*[^0-9a-f]*' AND file_bytes IS NOT NULL AND file_bytes > 0)"
            ),
        )


ValPromptEmbedding.add_index(
    ValPromptEmbedding.status, ValPromptEmbedding.last_used_at, name="val_prompt_embeddings_gc_idx"
)
