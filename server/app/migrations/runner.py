"""Numbered database migrations and compatibility with pre-Peewee schemas."""

from collections.abc import Callable
from pathlib import Path

from peewee import Field, SchemaManager, SqliteDatabase, TextField
from playhouse.migrate import SqliteMigrator
from playhouse.migrations import Runner

from ..models import (
    CaptionItem,
    ExportedDataset,
    ExtractedImage,
    GeneratedImage,
    LlmProvider,
    LoraEvalRun,
    LoraEvalSample,
    LoraSample,
    PrecacheJob,
    PreferenceGroup,
    PromptTemplate,
    Task,
    TrainerImage,
    TrainMetric,
    ValPromptItem,
    ValPromptSet,
)
from ..models.base_model import BaseModel
from . import (
    base_eval_v1,
    checkpoint_eval_v1,
    eval_batch_v1,
    fixed_dpo_seed_v1,
    generated_v1,
    preference_calls_v1,
    preference_calls_v2,
    prompt_sizes_v1,
    shared_images_v1,
    validation_triggers_v1,
)
from .caption_schema import migrate_collections, refresh_summaries
from .evaluation_schema import EVALUATION_TRIGGERS

MIGRATION_DIR = Path(__file__).parent / "tasks_db"


def run_migrations(path: Path, directory: Path = MIGRATION_DIR) -> None:
    """Called under the worker lock before services use the current models."""
    if not any(directory.glob("[0-9]*.py")):
        return
    with BaseModel.connection(path, timeout=30) as db:
        runner = Runner(db, directory=directory)
        # A new database gets the latest schema from the current table models.
        # Existing databases need each pending change before e.g. new indexes.
        runner.up(fake=not db.get_tables())


class _NewCaptionItem(CaptionItem):
    class Meta:
        table_name = "caption_items_new"


def _columns(db: SqliteDatabase, model: type[BaseModel]) -> set[str]:
    return {column.name for column in db.get_columns(model._meta.table_name)}


def _add_missing(db: SqliteDatabase, model: type[BaseModel], *fields: Field) -> set[str]:
    existing = _columns(db, model)
    migrator = SqliteMigrator(db)
    added = set()
    for field in fields:
        name = field.column_name
        if name not in existing:
            # The model supplies SQL DEFAULTs. Add in one statement to avoid
            # rebuilding tables referenced by cascading foreign keys.
            migrator.migrate(migrator.add_column(model._meta.table_name, name, field, allow_not_null=True))
            added.add(name)
    return added


def _upgrade_tasks(db: SqliteDatabase) -> None:
    _add_missing(
        db,
        Task,
        Task.collection_id,
        Task.source_task_id,
        Task.caption_scan_json,
        Task.deletion_pending,
        Task.pause_requested,
    )
    # NULL identifies frames still awaiting filesystem backfill, even after a restart.
    _add_missing(
        db,
        ExtractedImage,
        TextField(column_name="file_sha256", null=True),
        TextField(column_name="tags_json", null=True),
    )


def _upgrade_training(db: SqliteDatabase) -> None:
    if "processed_count" not in _columns(db, PrecacheJob):
        # Widen the status CHECK and recover progress from the latest callback.
        db.execute_sql("ALTER TABLE precache_jobs RENAME TO precache_jobs_old")
        SchemaManager(PrecacheJob, db).create_table(safe=False)
        columns = (
            "id, feature_cache_id, trainer_image_id, image_digest, target_nodes_json, status, "
            "current_stage, progress_pct, error_code, error_detail, created_at, started_at, finished_at"
        )
        db.execute_sql(f"INSERT INTO precache_jobs ({columns}) SELECT {columns} FROM precache_jobs_old")
        db.execute_sql("DROP TABLE precache_jobs_old")
        db.execute_sql("""
            UPDATE precache_jobs SET (run_token, last_seq) = (
                SELECT run_token, seq FROM training_callback_events
                WHERE job_id = precache_jobs.id ORDER BY received_at DESC, seq DESC LIMIT 1
            ) WHERE EXISTS (SELECT 1 FROM training_callback_events WHERE job_id = precache_jobs.id)
        """)
    for model in (LoraSample, LoraEvalSample):
        _add_missing(db, model, model.file_sha256, model.file_size_bytes)
    _add_missing(db, LoraEvalSample, LoraEvalSample.validate_json)
    _add_missing(db, TrainMetric, TrainMetric.ema_loss, TrainMetric.dpo_json)
    _add_missing(db, ValPromptSet, ValPromptSet.kind)
    _add_missing(db, ValPromptItem, ValPromptItem.mode)
    prompt_sizes_v1.upgrade_items(db.connection())
    _add_missing(db, TrainerImage, TrainerImage.deleted_at)
    _add_missing(db, ExportedDataset, ExportedDataset.purpose)
    if _add_missing(db, ExportedDataset, ExportedDataset.collection_ids_json) and "collection_id" in _columns(db, Task):
        # Freeze the original collection order once. Sources can be deleted later.
        db.execute_sql("""
            UPDATE exported_datasets AS d SET collection_ids_json = (
                SELECT json_group_array(collection_id) FROM (
                    SELECT t.collection_id
                    FROM json_each(CASE WHEN json_valid(d.source_task_ids_json)
                                        THEN d.source_task_ids_json ELSE '[]' END) s
                    JOIN tasks t ON t.id = s.value
                    WHERE t.collection_id IS NOT NULL AND t.collection_id <> ''
                    GROUP BY t.collection_id ORDER BY MIN(s.key)
                )
            )
        """)


def initialize_schema(
    path: Path,
    models: tuple[type[BaseModel], ...],
    *,
    timeout: int = 10,
    legacy_names: dict[str, str] | None = None,
    summarize: Callable | None = None,
) -> None:
    """Create the service's tables, upgrade existing rows, then build indexes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with BaseModel.connection(path, timeout=timeout) as db:
        db.pragma("journal_mode", "wal")
        if CaptionItem in models or (PreferenceGroup in models and (
            checkpoint_eval_v1.needs_rebuild(db.connection()) or base_eval_v1.needs_rebuild(db.connection())
            or eval_batch_v1.single_image.needs_rebuild(db.connection())
        )):
            # Direct service initialization may predate numbered migrations.
            # Avoid cascading deletes while replacing a parent table. The
            # connection closes after the migration and its reference checks.
            db.pragma("foreign_keys", 0)
        with db.atomic("IMMEDIATE"):
            has_images = any(model in models for model in (Task, CaptionItem, GeneratedImage))
            if has_images:
                shared_images_v1.create_catalog(db.connection())
            if GeneratedImage in models:
                # Install the same table-level JSON checks as the numbered upgrade.
                generated_v1.create_table(db.connection())
            if PreferenceGroup in models:
                eval_batch_v1.create_tables(db.connection())
                preference_calls_v1.upgrade(db.connection())
            schemas = [SchemaManager(model, db) for model in models]
            for schema in schemas:
                schema.create_table()
            legacy_items = CaptionItem in models and "task_id" in _columns(db, CaptionItem)
            if Task in models:
                _upgrade_tasks(db)
            if LlmProvider in models:
                _add_missing(db, LlmProvider, LlmProvider.auth_type, LlmProvider.stream)
            if PromptTemplate in models:
                _add_missing(db, PromptTemplate, PromptTemplate.role, PromptTemplate.template_type)
            if legacy_items:
                if summarize is None:
                    raise ValueError("Caption migration requires a task summary callback")
                SchemaManager(_NewCaptionItem, db).create_table(safe=False)
                migrate_collections(db.connection(), legacy_names or {})
            if PrecacheJob in models:
                _upgrade_training(db)
                generated_v1.upgrade(db.connection())
            if PreferenceGroup in models:
                eval_batch_v1.install_guards(db.connection())
                checkpoint_eval_v1.upgrade(db.connection())
                _add_missing(
                    db, LoraEvalRun, LoraEvalRun.resume_count, LoraEvalRun.prior_runtime_ms, LoraEvalRun.prior_generated
                )
                base_eval_v1.upgrade(db.connection())
                preference_calls_v2.upgrade(db.connection())
                fixed_dpo_seed_v1.upgrade(db.connection())
                prompt_sizes_v1.upgrade(db.connection())
            for schema in schemas:
                schema.create_indexes()
            if LoraEvalSample in models:
                validation_triggers_v1.upgrade(db.connection())
                for trigger in EVALUATION_TRIGGERS:
                    db.execute_sql(trigger)
            if legacy_items:
                refresh_summaries(db.connection(), summarize)
            if has_images:
                # Legacy caption and training bootstrap can create or replace
                # parent tables after the numbered migrations have run.
                shared_images_v1.install(db.connection())
