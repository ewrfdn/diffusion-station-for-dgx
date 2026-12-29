"""Peewee schema for APP_DB_PATH (tasks.sqlite3).

Each table has one model in <table_name>.py. The groups below control
service initialization order.

Defaults and UNIQUE constraints live in the table DDL so both SQL and ORM
writes work, and opening an existing database does not add duplicate indexes.
Legacy primary keys preserve the nullability of the original SQLite DDL.
"""

from .caption_collections import CaptionCollection
from .caption_items import CaptionItem
from .caption_reference_images import CaptionReferenceImage
from .exported_datasets import ExportedDataset
from .extracted_images import ExtractedImage
from .feature_caches import FeatureCache
from .generated_image_inputs import GeneratedImageInput
from .generated_images import GeneratedImage
from .generation_round_items import GenerationRoundItem
from .generation_rounds import GenerationRound
from .image_gc_queue import ImageGcQueue
from .images import StoredImage
from .llm_calls import LlmCall
from .llm_models import LlmModel
from .llm_providers import LlmProvider
from .local_models import LocalModel
from .login_limits import LoginLimit
from .lora_assets import LoraAsset
from .lora_checkpoints import LoraCheckpoint
from .lora_eval_runs import LoraEvalRun
from .lora_eval_samples import LoraEvalSample
from .lora_samples import LoraSample
from .mcp_key_cipher import McpKeyCipher
from .mcp_keys import McpKey
from .precache_jobs import PrecacheJob
from .preference_annotations import PreferenceAnnotation
from .preference_candidates import PreferenceCandidate
from .preference_groups import PreferenceGroup
from .preference_repairs import PreferenceRepair
from .preference_version_groups import PreferenceVersionGroup
from .preference_versions import PreferenceVersion
from .prompt_templates import PromptTemplate
from .rl_collections import RlCollection
from .rl_export_versions import RlExportVersion
from .rl_items import RlItem
from .tasks import Task
from .train_jobs import TrainJob
from .train_metrics import TrainMetric
from .train_validation_items import TrainValidationItem
from .trainer_images import TrainerImage
from .training_callback_events import TrainingCallbackEvent
from .val_prompt_cache_images import ValPromptCacheImage
from .val_prompt_cache_items import ValPromptCacheItem
from .val_prompt_embeddings import ValPromptEmbedding
from .val_prompt_item_images import ValPromptItemImage
from .val_prompt_items import ValPromptItem
from .val_prompt_sets import ValPromptSet

# The shared image schema, including its composite FK and triggers, is
# installed alongside each group that owns or consumes these tables.
IMAGE_MODELS = (
    StoredImage, ImageGcQueue, CaptionReferenceImage, ValPromptItemImage, ValPromptCacheImage, GeneratedImageInput,
)
TASK_MODELS = (Task, ExtractedImage)
AUTH_MODELS = (LoginLimit,)
LLM_MODELS = (LlmProvider, LlmModel)
MCP_MODELS = (McpKey, McpKeyCipher)
PROMPT_MODELS = (PromptTemplate,)
CAPTION_MODELS = (CaptionCollection, CaptionItem, LlmCall)
TRAINING_MODELS = (
    LocalModel,
    TrainerImage,
    ExportedDataset,
    RlCollection,
    RlItem,
    RlExportVersion,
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
    PreferenceGroup,
    PreferenceCandidate,
    PreferenceRepair,
    PreferenceAnnotation,
    PreferenceVersion,
    PreferenceVersionGroup,
)
