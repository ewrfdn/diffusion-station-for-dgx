from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .lora_eval_runs import LoraEvalRun


class LoraEvalSample(BaseModel):
    id = TextField(primary_key=True)
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")
    run_id = ForeignKeyField(LoraEvalRun, index=False, lazy_load=False, on_delete="CASCADE")
    # Historical inputs survive removal of both the embedding and the LoRA.
    encoding_key = TextField(constraints=[Check("length(encoding_key) = 64 AND encoding_key NOT GLOB '*[^0-9a-f]*'")])
    prompt_index = IntegerField(constraints=[Check("prompt_index >= 0")])
    label = TextField(constraints=[Default("''")])
    prompt_text = TextField(constraints=[Check("length(trim(prompt_text)) > 0")])
    prompt_source_json = TextField(null=True)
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
    validate_json = TextField(
        null=True,
        constraints=[Check("""
            CASE WHEN json_valid(validate_json) THEN
                json_type(validate_json) IS 'object'
                AND json_type(validate_json, '$.version') IS 'integer'
                AND json_extract(validate_json, '$.version') IS 1
                AND (
                    coalesce(json_type(validate_json, '$.quality_score'), 'null') = 'null'
                    OR (status = 'succeeded'
                        AND json_type(validate_json, '$.quality_score') = 'integer'
                        AND json_extract(validate_json, '$.quality_score') BETWEEN 0 AND 100)
                )
            ELSE validate_json IS NULL END
        """)],
    )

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
