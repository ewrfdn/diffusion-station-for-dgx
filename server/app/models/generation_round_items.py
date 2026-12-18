from peewee import SQL, CompositeKey, ForeignKeyField, IntegerField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .generation_rounds import GenerationRound


class GenerationRoundItem(BaseModel):
    round_id = ForeignKeyField(GenerationRound, index=False, lazy_load=False, on_delete="CASCADE")
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, on_delete="RESTRICT")
    retry_count = IntegerField()
    prompt_index = IntegerField()

    class Meta:
        table_name = "generation_round_items"
        primary_key = CompositeKey("round_id", "generated_image_id")
        constraints = (SQL("UNIQUE (round_id,prompt_index)"), SQL("UNIQUE (generated_image_id,retry_count)"))
