from peewee import (
    SQL,
    Check,
    Default,
    FloatField,
    ForeignKeyField,
    IntegerField,
    TextField,
)

from .base_model import BaseModel
from .feature_caches import FeatureCache
from .lora_assets import LoraAsset
from .val_prompt_sets import ValPromptSet


class LoraEvalRun(BaseModel):
    id = TextField(primary_key=True)
    retry_count = IntegerField(constraints=[Default(0)])
    lora_asset_id = ForeignKeyField(LoraAsset, null=True, index=False, lazy_load=False, on_delete="SET NULL")
    asset_snapshot_json = TextField(constraints=[Check("json_type(asset_snapshot_json) = 'object'")])
    lora_sha256 = TextField(null=True, constraints=[Check("length(lora_sha256) = 64")])
    val_prompt_set_id = ForeignKeyField(ValPromptSet, null=True, index=False, lazy_load=False, on_delete="SET NULL")
    set_name = TextField()
    prompts_sha256 = TextField(constraints=[Check("length(prompts_sha256) = 64")])
    val_cache_id = ForeignKeyField(FeatureCache, null=True, index=False, lazy_load=False, on_delete="SET NULL")
    lora_weight = FloatField(constraints=[Check("lora_weight BETWEEN 0 AND 1")])
    width = IntegerField(constraints=[Check("width > 0")])
    height = IntegerField(constraints=[Check("height > 0")])
    inference_steps = IntegerField(constraints=[Check("inference_steps > 0")])
    cfg_scale = FloatField()
    runtime_json = TextField(constraints=[Check("json_type(runtime_json) = 'object'")])
    status = TextField(
        constraints=[
            Default("'queued'"),
            Check("status IN ('queued','running','succeeded','partial','failed','cancelled')"),
        ]
    )
    stage = TextField(constraints=[Default("'waiting_cache'")])
    last_seq = IntegerField(constraints=[Default(-1)])
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)
    type = TextField(constraints=[Default("'evaluation'"), Check("type IN ('evaluation','batch')")])
    # Each interrupted dispatch needs a fresh Agent token, even on a user resume.
    resume_count = IntegerField(constraints=[Default(0)])
    prior_runtime_ms = IntegerField(null=True)
    prior_generated = IntegerField(constraints=[Default(0)])

    class Meta:
        table_name = "lora_eval_runs"
        constraints = (
            Check(
                "json_type(asset_snapshot_json, '$.id') IS 'text' "
                "AND json_type(asset_snapshot_json, '$.name') IS 'text' "
                "AND json_type(asset_snapshot_json, '$.version') IS 'text'"
            ),
            Check("lora_asset_id IS NULL OR lora_asset_id = json_extract(asset_snapshot_json, '$.id')"),
            Check("status NOT IN ('queued','running') OR val_cache_id IS NOT NULL"),
            Check(
                """
                CASE WHEN json_extract(asset_snapshot_json,'$.source_type') IS 'base' THEN
                    type = 'evaluation' AND lora_asset_id IS NULL AND lora_sha256 IS NULL AND lora_weight = 0
                    AND length(json_extract(asset_snapshot_json,'$.id')) > 0
                    AND json_extract(asset_snapshot_json,'$.base_model_id') IS json_extract(asset_snapshot_json,'$.id')
                    AND json_extract(runtime_json,'$.model_id') IS json_extract(asset_snapshot_json,'$.id')
                    AND json_type(asset_snapshot_json,'$.model_profile_id') IS 'text'
                    AND json_extract(runtime_json,'$.model_profile_id') IS json_extract(asset_snapshot_json,'$.model_profile_id')
                    AND json_extract(asset_snapshot_json,'$.source_job_id') IS NULL
                    AND json_extract(asset_snapshot_json,'$.source_checkpoint_id') IS NULL
                    AND json_extract(runtime_json,'$.lora_filename') IS NULL
                ELSE lora_sha256 IS NOT NULL END
                """,
                name="lora_eval_runs_base_source",
            ),
            Check(
                """
                CASE WHEN json_extract(asset_snapshot_json,'$.source_type') IS 'checkpoint' THEN
                    lora_asset_id IS NULL
                    AND json_extract(asset_snapshot_json,'$.source_checkpoint_id') IS json_extract(asset_snapshot_json,'$.id')
                    AND length(json_extract(asset_snapshot_json,'$.id')) > 0
                    AND json_type(asset_snapshot_json,'$.source_job_id') IS 'text'
                    AND length(json_extract(asset_snapshot_json,'$.source_job_id')) > 0
                    AND json_type(asset_snapshot_json,'$.source_sha256') IS 'text'
                    AND length(json_extract(asset_snapshot_json,'$.source_sha256')) = 64
                    AND json_extract(asset_snapshot_json,'$.source_sha256') NOT GLOB '*[^0-9a-f]*'
                    AND json_extract(asset_snapshot_json,'$.source_sha256') IS lora_sha256
                    AND json_type(asset_snapshot_json,'$.step') IS 'integer'
                    AND json_extract(asset_snapshot_json,'$.step') >= 0
                    AND json_type(asset_snapshot_json,'$.rank') IS 'integer'
                    AND json_extract(asset_snapshot_json,'$.rank') > 0
                    AND (json_type(asset_snapshot_json,'$.alpha') IS 'integer'
                         OR json_type(asset_snapshot_json,'$.alpha') IS 'real')
                    AND json_extract(asset_snapshot_json,'$.alpha') > 0
                    AND json_extract(asset_snapshot_json,'$.alpha') <= 1.7976931348623157e308
                ELSE json_extract(asset_snapshot_json,'$.source_type') IS 'base'
                    OR status NOT IN ('queued','running') OR lora_asset_id IS NOT NULL END
            """,
                name="lora_eval_runs_checkpoint_source",
            ),
        )


LoraEvalRun.add_index(LoraEvalRun.lora_asset_id, LoraEvalRun.status, name="lora_eval_runs_asset_idx")
LoraEvalRun.add_index(LoraEvalRun.val_cache_id, LoraEvalRun.status, name="lora_eval_runs_cache_idx")
LoraEvalRun.add_index(
    SQL("json_extract(asset_snapshot_json, '$.id')"),
    LoraEvalRun.created_at.desc(),
    LoraEvalRun.id.desc(),
    name="lora_eval_runs_history_idx",
)
LoraEvalRun.add_index(LoraEvalRun.prompts_sha256, LoraEvalRun.created_at.desc(), name="lora_eval_runs_prompts_idx")
LoraEvalRun.add_index(LoraEvalRun.status, LoraEvalRun.created_at, name="lora_eval_runs_status_idx")
LoraEvalRun.add_index(
    LoraEvalRun.type, LoraEvalRun.created_at.desc(), LoraEvalRun.id.desc(), name="lora_eval_runs_type_created"
)
