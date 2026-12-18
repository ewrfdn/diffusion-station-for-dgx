"""Peewee schema for APP_DB_PATH (tasks.sqlite3).

Defaults and UNIQUE constraints live in the table DDL so both SQL and ORM
writes work, and opening an existing database does not add duplicate indexes.
Legacy primary keys preserve the nullability of the original SQLite DDL.
"""

from peewee import (
    SQL,
    BlobField,
    Check,
    CompositeKey,
    Default,
    FloatField,
    ForeignKeyField,
    IntegerField,
    TextField,
)
from playhouse.sqlite_ext import AutoIncrementField

from .base import BaseModel


class Task(BaseModel):
    id = TextField(primary_key=True, null=True)
    task_type = TextField()
    collection_id = TextField(null=True)
    source_task_id = TextField(null=True)
    caption_scan_json = TextField(null=True)
    status = TextField(constraints=[Check("status IN ('pending', 'running', 'succeeded', 'failed')")])
    input_dir = TextField()
    output_dir = TextField()
    params_json = TextField()
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)
    summary_json = TextField(null=True)
    created_by = TextField()
    result_dir = TextField(null=True)
    deletion_pending = IntegerField(constraints=[Default(0)])
    pause_requested = IntegerField(constraints=[Default(0)])

    class Meta:
        table_name = "tasks"


Task.add_index(Task.status, Task.created_at, Task.id, name="tasks_status_created_idx")
Task.add_index(Task.collection_id, Task.status, name="tasks_collection_idx")


class ExtractedImage(BaseModel):
    id = AutoIncrementField(null=True)
    task_id = ForeignKeyField(Task, index=False, lazy_load=False, on_delete="CASCADE")
    video = TextField()
    video_dir = TextField()
    frame_index = IntegerField()
    rel_path = TextField()
    path = TextField()
    phash = TextField(constraints=[Check("length(phash) = 16")])
    file_sha256 = TextField(constraints=[Check("length(file_sha256) = 64")])
    tags_json = TextField(constraints=[Default("'[]'")])
    width = IntegerField()
    height = IntegerField()
    file_size = IntegerField()
    created_at = TextField()

    class Meta:
        table_name = "extracted_images"
        constraints = (SQL("UNIQUE (task_id, rel_path)"),)


ExtractedImage.add_index(
    ExtractedImage.task_id, ExtractedImage.video_dir, ExtractedImage.frame_index, name="extracted_images_task_idx"
)
ExtractedImage.add_index(ExtractedImage.phash, name="extracted_images_phash_idx")
ExtractedImage.add_index(ExtractedImage.path, name="extracted_images_path_idx")
ExtractedImage.add_index(ExtractedImage.file_sha256, name="extracted_images_sha256_idx")
TASK_MODELS = (Task, ExtractedImage)


class LlmProvider(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE", constraints=[SQL("UNIQUE")])
    base_url = TextField()
    endpoint = TextField()
    protocol = TextField(constraints=[Check("protocol IN ('openai', 'anthropic', 'gemini')")])
    auth_type = TextField(
        constraints=[
            Default("'default'"),
            Check("auth_type IN ('default', 'bearer', 'x-api-key', 'x-goog-api-key', 'both')"),
        ]
    )
    status = TextField(constraints=[Check("status IN ('enabled', 'disabled')")])
    api_key_ciphertext = BlobField()

    class Meta:
        table_name = "llm_providers"


class LlmModel(BaseModel):
    id = AutoIncrementField(null=True)
    provider_id = ForeignKeyField(LlmProvider, index=False, lazy_load=False, on_delete="CASCADE")
    name = TextField()
    model_key = TextField()
    status = TextField(constraints=[Check("status IN ('enabled', 'disabled', 'default')")])

    class Meta:
        table_name = "llm_models"
        constraints = (SQL("UNIQUE (provider_id, model_key)"),)


LlmModel.add_index(LlmModel.status, name="llm_models_one_default", unique=True, where=LlmModel.status == "default")
LLM_MODELS = (LlmProvider, LlmModel)


class McpKey(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE")
    masked_key = TextField()
    token_hash = BlobField(constraints=[SQL("UNIQUE")])
    ciphertext = BlobField(null=True)
    source = TextField(constraints=[Check("source IN ('managed', 'env')")])
    enabled = IntegerField(constraints=[Default(1)])
    visible = IntegerField(constraints=[Default(1)])
    deleted = IntegerField(constraints=[Default(0)])
    created_at = TextField()
    last_used_at = TextField(null=True)

    class Meta:
        table_name = "mcp_keys"


McpKey.add_index(McpKey.name, name="mcp_keys_name", unique=True, where=McpKey.visible == 1)


class McpKeyCipher(BaseModel):
    id = IntegerField(primary_key=True, null=True, constraints=[Check("id = 1")])
    fingerprint = BlobField()

    class Meta:
        table_name = "mcp_key_cipher"


MCP_MODELS = (McpKey, McpKeyCipher)


class PromptTemplate(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE", constraints=[SQL("UNIQUE")])
    description = TextField(constraints=[Default("''")])
    role = TextField(constraints=[Default("'system'"), Check("role IN ('system', 'user')")])
    content = TextField()
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "prompt_templates"


PROMPT_MODELS = (PromptTemplate,)


class CaptionCollection(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField(constraints=[Check("length(trim(name)) BETWEEN 1 AND 80")])
    description = TextField(constraints=[Default("''")])
    status = TextField(constraints=[Default("'active'"), Check("status IN ('active','deleted')")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "caption_collections"


class CaptionItem(BaseModel):
    id = AutoIncrementField(null=True)
    collection_id = ForeignKeyField(CaptionCollection, index=False, lazy_load=False)
    rel_path = TextField()
    path = TextField()
    image_id = ForeignKeyField(ExtractedImage, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    file_sha256 = TextField(constraints=[Check("length(file_sha256)=64")])
    phash = TextField(constraints=[Check("length(phash)=16")])
    tags_json = TextField(constraints=[Default("'[]'"), Check("json_type(tags_json)='array'")])
    attribute = TextField(constraints=[Default("'{}'"), Check("json_type(attribute)='object'")])
    caption = TextField(null=True)
    status = TextField(constraints=[Default("'active'"), Check("status IN ('active','deleted')")])
    revision = IntegerField(constraints=[Default(1)])
    last_task_id = TextField()
    progress_json = TextField(constraints=[Default("'{}'"), Check("json_type(progress_json)='object'")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "caption_items"
        constraints = (SQL("UNIQUE (collection_id, rel_path)"),)


CaptionItem.add_index(CaptionItem.image_id, name="caption_items_image_idx")
CaptionItem.add_index(CaptionItem.path, name="caption_items_path_idx")
CaptionItem.add_index(CaptionItem.file_sha256, name="caption_items_sha256_idx")
CaptionItem.add_index(
    CaptionItem.collection_id, CaptionItem.status, CaptionItem.id, name="caption_items_collection_status_idx"
)


class LlmCall(BaseModel):
    id = AutoIncrementField(null=True)
    task_id = ForeignKeyField(Task, index=False, lazy_load=False, on_delete="CASCADE")
    item_id = ForeignKeyField(CaptionItem, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    template_id = ForeignKeyField(PromptTemplate, index=False, lazy_load=False, null=True)
    model_id = IntegerField(null=True)
    model_key = TextField()
    attempt = IntegerField()
    status = TextField(constraints=[Check("status IN ('succeeded','failed')")])
    http_status = IntegerField(null=True)
    error = TextField(null=True)
    prefix_hash = TextField()
    caption = TextField(null=True)
    input_tokens = IntegerField(null=True)
    cached_tokens = IntegerField(null=True)
    cache_write_tokens = IntegerField(null=True)
    output_tokens = IntegerField(null=True)
    reasoning_tokens = IntegerField(null=True)
    total_tokens = IntegerField(null=True)
    usage_json = TextField(null=True)
    latency_ms = IntegerField(null=True)
    started_at = TextField()
    finished_at = TextField()

    class Meta:
        table_name = "llm_calls"


LlmCall.add_index(LlmCall.task_id, LlmCall.id, name="llm_calls_task_idx")
LlmCall.add_index(LlmCall.item_id, LlmCall.id, name="llm_calls_item_idx")
LlmCall.add_index(LlmCall.template_id, name="llm_calls_template_idx")
CAPTION_MODELS = (CaptionCollection, CaptionItem, LlmCall)


class LocalModel(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    model_profile_id = TextField()
    bind_mode = TextField(constraints=[Check("bind_mode IN ('bundle_dir', 'component_assembly')")])
    source_paths_json = TextField()
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    revision_sha256 = TextField()
    total_bytes = IntegerField()
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "local_models"


class TrainerImage(BaseModel):
    id = TextField(primary_key=True, null=True)
    backend_id = TextField()
    image_ref = TextField(constraints=[SQL("UNIQUE")])
    image_digest = TextField()
    upstream_commit = TextField(constraints=[Default("''")])
    contract_version = TextField(constraints=[Default("'v1'")])
    cache_schema_version = TextField(constraints=[Default("'v1'")])
    synced_nodes_json = TextField(constraints=[Default("'[]'")])
    is_default = IntegerField(constraints=[Default(0)])
    status = TextField(constraints=[Check("status IN ('active', 'deprecated')")])
    notes = TextField(constraints=[Default("''")])
    created_at = TextField()
    updated_at = TextField()
    deleted_at = TextField(null=True)

    class Meta:
        table_name = "trainer_images"


TrainerImage.add_index(
    TrainerImage.backend_id, TrainerImage.status, TrainerImage.is_default, name="trainer_images_backend_idx"
)


class ExportedDataset(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    source_task_ids_json = TextField()
    collection_ids_json = TextField(constraints=[Default("'[]'")])
    trigger_word = TextField(constraints=[Default("''")])
    filter_rules_json = TextField()
    sample_count = IntegerField()
    shard_count = IntegerField()
    total_bytes = IntegerField()
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    manifest_sha256 = TextField()
    created_at = TextField()

    class Meta:
        table_name = "exported_datasets"


class ValPromptSet(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField(constraints=[SQL("UNIQUE")])
    description = TextField(constraints=[Default("''")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "val_prompt_sets"


class ValPromptItem(BaseModel):
    id = TextField(primary_key=True, null=True)
    set_id = ForeignKeyField(ValPromptSet, index=False, lazy_load=False, on_delete="CASCADE")
    sort_order = IntegerField()
    label = TextField(constraints=[Default("''")])
    prompt_text = TextField()
    seed = IntegerField(constraints=[Default(42)])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "val_prompt_items"
        constraints = (SQL("UNIQUE (set_id, sort_order)"),)


ValPromptItem.add_index(ValPromptItem.set_id, ValPromptItem.sort_order, name="val_prompt_items_set_idx")


class FeatureCache(BaseModel):
    id = TextField(primary_key=True, null=True)
    cache_type = TextField(constraints=[Check("cache_type IN ('train_feature', 'val_prompt')")])
    cache_key = TextField(constraints=[SQL("UNIQUE")])
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    val_prompt_set_id = ForeignKeyField(ValPromptSet, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    prompts_snapshot_json = TextField(null=True)
    model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    backend_id = TextField()
    cache_schema_version = TextField(constraints=[Default("'v1'")])
    resolution_profile = TextField(null=True)
    text_encoder_precision = TextField()
    item_count = IntegerField(constraints=[Default(0)])
    total_bytes = IntegerField(constraints=[Default(0)])
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    synced_nodes_json = TextField(constraints=[Default("'[]'")])
    status = TextField(constraints=[Check("status IN ('building', 'ready', 'failed', 'evicted')")])
    last_used_at = TextField(null=True)
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "feature_caches"
        constraints = (
            Check(
                "(cache_type = 'train_feature' AND dataset_id IS NOT NULL "
                "AND resolution_profile IS NOT NULL AND val_prompt_set_id IS NULL) OR "
                "(cache_type = 'val_prompt' AND val_prompt_set_id IS NOT NULL "
                "AND prompts_snapshot_json IS NOT NULL AND dataset_id IS NULL)"
            ),
        )


FeatureCache.add_index(
    FeatureCache.cache_type,
    FeatureCache.model_id,
    FeatureCache.backend_id,
    FeatureCache.status,
    name="feature_caches_lookup_idx",
)


class PrecacheJob(BaseModel):
    id = TextField(primary_key=True, null=True)
    feature_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False)
    trainer_image_id = ForeignKeyField(TrainerImage, index=False, lazy_load=False)
    image_digest = TextField()
    target_nodes_json = TextField()
    status = TextField(
        constraints=[Check("status IN ('queued', 'running', 'pausing', 'paused', 'succeeded', 'failed', 'cancelled')")]
    )
    current_stage = TextField()
    progress_pct = FloatField(constraints=[Default(0.0)])
    processed_count = IntegerField(constraints=[Default(0)])
    total_count = IntegerField(constraints=[Default(0)])
    samples_per_sec = FloatField(null=True)
    eta_seconds = FloatField(null=True)
    run_token = TextField(null=True)
    last_seq = IntegerField(constraints=[Default(-1)])
    error_code = TextField(null=True)
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)

    class Meta:
        table_name = "precache_jobs"


PrecacheJob.add_index(
    PrecacheJob.feature_cache_id,
    name="precache_jobs_active_cache_uidx",
    unique=True,
    where=PrecacheJob.status.in_(("queued", "running", "pausing", "paused")),
)


class TrainJob(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    model_profile_id = TextField()
    backend_id = TextField()
    trainer_image_id = ForeignKeyField(TrainerImage, index=False, lazy_load=False)
    image_digest = TextField()
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False)
    train_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, backref="+")
    val_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, backref="+", null=True)
    parent_job_id = ForeignKeyField("self", index=False, lazy_load=False, null=True, on_delete="SET NULL")
    # SQLite needs both sides of this cycle declared at table creation time.
    init_checkpoint_id = TextField(null=True, constraints=[SQL("REFERENCES lora_checkpoints(id) ON DELETE SET NULL")])
    retry_count = IntegerField(constraints=[Default(0)])
    target_nodes_json = TextField()
    spec_json = TextField()
    status = TextField(constraints=[Check("status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')")])
    current_stage = TextField()
    current_step = IntegerField(constraints=[Default(0)])
    total_steps = IntegerField(constraints=[Default(0)])
    latest_loss = FloatField(null=True)
    latest_resume_state_dir = TextField(null=True)
    latest_resume_step = IntegerField(null=True)
    output_dir = TextField()
    error_code = TextField(null=True)
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)

    class Meta:
        table_name = "train_jobs"


TrainJob.add_index(TrainJob.status, TrainJob.created_at, name="train_jobs_status_idx")


class TrainMetric(BaseModel):
    id = AutoIncrementField(null=True)
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    epoch = FloatField()
    loss = FloatField()
    ema_loss = FloatField(null=True)
    lr = FloatField()
    step_time_sec = FloatField(null=True)
    samples_per_sec = FloatField(null=True)
    recorded_at = TextField()

    class Meta:
        table_name = "train_metrics"
        constraints = (SQL("UNIQUE (job_id, step)"),)


class LoraCheckpoint(BaseModel):
    id = TextField(primary_key=True, null=True)
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    epoch = FloatField()
    loss = FloatField(null=True)
    file_path = TextField()
    file_size_bytes = IntegerField()
    sha256 = TextField()
    is_final = IntegerField(constraints=[Default(0)])
    is_pruned = IntegerField(constraints=[Default(0)])
    published_once = IntegerField(constraints=[Default(0), Check("published_once IN (0,1)")])
    created_at = TextField()

    class Meta:
        table_name = "lora_checkpoints"
        constraints = (SQL("UNIQUE (job_id, step)"),)


class GeneratedImage(BaseModel):
    """The v1 SQL installs the JSON checks, lifecycle guards and partial indexes."""

    id = TextField(primary_key=True)
    origin = TextField()
    retry_count = IntegerField(constraints=[Default(0)])
    status = TextField(constraints=[Default("'pending'")])
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)
    elapsed_ms = IntegerField(null=True)
    model_id = TextField()
    prompt_cache_id = TextField(null=True)
    encoding_key = TextField(null=True)
    checkpoint_id = ForeignKeyField(LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    params_json = TextField()
    file_width = IntegerField(null=True)
    file_height = IntegerField(null=True)
    file_state = TextField(constraints=[Default("'none'")])
    file_relpath = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_size_bytes = IntegerField(null=True)

    class Meta:
        table_name = "generated_images"


class LoraSample(BaseModel):
    id = TextField(primary_key=True, null=True)
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    checkpoint_id = ForeignKeyField(LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    step = IntegerField()
    prompt_index = IntegerField()
    prompt_text = TextField()
    seed = IntegerField()
    steps = IntegerField()
    cfg_scale = FloatField()
    width = IntegerField()
    height = IntegerField()
    image_path = TextField()
    thumb_path = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_size_bytes = IntegerField(null=True)
    created_at = TextField()

    class Meta:
        table_name = "lora_samples"
        constraints = (SQL("UNIQUE (job_id, step, prompt_index)"),)


class LoraAsset(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField()
    version = TextField(constraints=[Default("'v1'")])
    trigger_word = TextField(constraints=[Default("''")])
    base_model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    model_profile_id = TextField()
    source_job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    source_checkpoint_id = ForeignKeyField(
        LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL"
    )
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    rank = IntegerField()
    alpha = FloatField()
    recommended_weight = FloatField(constraints=[Default(0.85)])
    file_path = TextField(constraints=[SQL("UNIQUE")])
    comfyui_link_path = TextField(null=True)
    file_size_bytes = IntegerField()
    sha256 = TextField()
    cover_sample_id = ForeignKeyField(LoraSample, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    tags_json = TextField(constraints=[Default("'[]'")])
    notes = TextField(constraints=[Default("''")])
    status = TextField(constraints=[Check("status IN ('active', 'archived')")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "lora_assets"


class TrainingCallbackEvent(BaseModel):
    job_id = TextField()
    run_token = TextField()
    seq = IntegerField()
    event_type = TextField()
    received_at = TextField()

    class Meta:
        table_name = "training_callback_events"
        primary_key = CompositeKey("job_id", "run_token", "seq")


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


class ValPromptCacheItem(BaseModel):
    feature_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, on_delete="CASCADE")
    prompt_index = IntegerField(constraints=[Check("prompt_index >= 0")])
    encoding_key = ForeignKeyField(
        ValPromptEmbedding, column_name="encoding_key", index=False, lazy_load=False, on_delete="RESTRICT"
    )
    label = TextField(constraints=[Default("''")])
    seed = IntegerField(constraints=[Check("typeof(seed) = 'integer' AND seed >= 0")])

    class Meta:
        table_name = "val_prompt_cache_items"
        primary_key = CompositeKey("feature_cache_id", "prompt_index")


ValPromptCacheItem.add_index(
    ValPromptCacheItem.encoding_key, ValPromptCacheItem.feature_cache_id, name="val_prompt_cache_items_key_idx"
)


class LoraEvalRun(BaseModel):
    id = TextField(primary_key=True)
    retry_count = IntegerField(constraints=[Default(0)])
    lora_asset_id = ForeignKeyField(LoraAsset, null=True, index=False, lazy_load=False, on_delete="SET NULL")
    asset_snapshot_json = TextField(constraints=[Check("json_type(asset_snapshot_json) = 'object'")])
    lora_sha256 = TextField(constraints=[Check("length(lora_sha256) = 64")])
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

    class Meta:
        table_name = "lora_eval_runs"
        constraints = (
            Check(
                "json_type(asset_snapshot_json, '$.id') IS 'text' "
                "AND json_type(asset_snapshot_json, '$.name') IS 'text' "
                "AND json_type(asset_snapshot_json, '$.version') IS 'text'"
            ),
            Check("lora_asset_id IS NULL OR lora_asset_id = json_extract(asset_snapshot_json, '$.id')"),
            Check("status NOT IN ('queued','running') OR (lora_asset_id IS NOT NULL AND val_cache_id IS NOT NULL)"),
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


class LoraEvalSample(BaseModel):
    id = TextField(primary_key=True)
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")
    run_id = ForeignKeyField(LoraEvalRun, index=False, lazy_load=False, on_delete="CASCADE")
    # Historical inputs survive removal of both the embedding and the LoRA.
    encoding_key = TextField(constraints=[Check("length(encoding_key) = 64 AND encoding_key NOT GLOB '*[^0-9a-f]*'")])
    prompt_index = IntegerField(constraints=[Check("prompt_index >= 0")])
    label = TextField(constraints=[Default("''")])
    prompt_text = TextField(constraints=[Check("length(trim(prompt_text)) > 0")])
    seed = IntegerField(constraints=[Check("seed >= 0")])
    status = TextField(
        constraints=[Default("'pending'"), Check("status IN ('pending','running','succeeded','failed','cancelled')")]
    )
    image_relpath = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_size_bytes = IntegerField(null=True)
    error_detail = TextField(null=True)
    verdict = TextField(null=True, constraints=[Check("verdict IN ('pass','fail','unsure')")])
    review_note = TextField(constraints=[Default("''")])
    finished_at = TextField(null=True)

    class Meta:
        table_name = "lora_eval_samples"
        constraints = (
            SQL("UNIQUE (run_id, prompt_index)"),
            Check(
                "(status = 'succeeded' AND image_relpath IS NOT NULL AND length(trim(image_relpath)) > 0) "
                "OR (status <> 'succeeded' AND image_relpath IS NULL)"
            ),
            Check("verdict IS NULL OR status = 'succeeded'"),
        )


LoraEvalSample.add_index(LoraEvalSample.encoding_key, LoraEvalSample.run_id, name="lora_eval_samples_encoding_idx")


class GenerationRound(BaseModel):
    """One durable dispatch decision, even when the reply is lost or generation is skipped."""

    id = TextField(primary_key=True)
    train_job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    eval_run_id = ForeignKeyField(LoraEvalRun, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    run_token = TextField()
    request_id = TextField()
    request_sha256 = TextField()
    step = IntegerField(null=True)
    validation_version = IntegerField(null=True)
    action = TextField(constraints=[Check("action IN ('generate','skip')")])
    confirmed = IntegerField(constraints=[Default(0)])
    created_at = TextField()

    class Meta:
        table_name = "generation_rounds"
        constraints = (
            Check("(train_job_id IS NULL) <> (eval_run_id IS NULL)"),
            SQL("UNIQUE (train_job_id,run_token,step)"),
            SQL("UNIQUE (train_job_id,run_token,request_id)"),
            SQL("UNIQUE (eval_run_id,run_token)"),
        )


class GenerationRoundItem(BaseModel):
    round_id = ForeignKeyField(GenerationRound, index=False, lazy_load=False, on_delete="CASCADE")
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, on_delete="RESTRICT")
    retry_count = IntegerField()
    prompt_index = IntegerField()

    class Meta:
        table_name = "generation_round_items"
        primary_key = CompositeKey("round_id", "generated_image_id")
        constraints = (SQL("UNIQUE (round_id,prompt_index)"), SQL("UNIQUE (generated_image_id,retry_count)"))


class TrainValidationItem(BaseModel):
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    validation_version = IntegerField()
    prompt_index = IntegerField()
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "train_validation_items"
        primary_key = CompositeKey("job_id", "step", "validation_version", "prompt_index")
        constraints = (SQL("UNIQUE (generated_image_id)"),)


TRAINING_MODELS = (
    LocalModel,
    TrainerImage,
    ExportedDataset,
    ValPromptSet,
    ValPromptItem,
    FeatureCache,
    PrecacheJob,
    TrainJob,
    TrainMetric,
    LoraCheckpoint,
    GeneratedImage,
    LoraSample,
    LoraAsset,
    TrainingCallbackEvent,
    ValPromptEmbedding,
    ValPromptCacheItem,
    LoraEvalRun,
    LoraEvalSample,
    GenerationRound,
    GenerationRoundItem,
    TrainValidationItem,
)
