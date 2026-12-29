CREATE TRIGGER pc_input BEFORE INSERT ON preference_candidates
WHEN NOT EXISTS (
    SELECT 1 FROM preference_groups p JOIN lora_eval_runs r ON r.id=p.run_id
    JOIN preference_group_prompts t ON t.group_id=p.id AND t.prompt_item_id=NEW.prompt_item_id
    JOIN generated_images g ON g.id=NEW.generated_image_id
    WHERE p.id=NEW.group_id AND r.type='batch' AND r.status='queued' AND r.retry_count=0
      AND NOT EXISTS (SELECT 1 FROM generation_rounds WHERE eval_run_id=r.id)
      AND g.origin='preference_candidate' AND g.status='pending' AND g.retry_count=0
      AND NEW.ordinal<json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(g.params_json,'$.source.run_id')=r.id
      AND json_extract(g.params_json,'$.source.group_id')=p.id
      AND json_extract(g.params_json,'$.source.candidate_id')=NEW.id
      AND json_extract(g.params_json,'$.source.ordinal')=NEW.ordinal
      AND g.model_id=json_extract(r.runtime_json,'$.model_id') AND g.prompt_cache_id=r.val_cache_id AND g.encoding_key=t.encoding_key
      AND json_extract(g.params_json,'$.positive_prompt')=t.prompt_text
      AND json_extract(g.params_json,'$.source.prompt_index')=t.prompt_index
      AND json_extract(g.params_json,'$.source.prompt_item_id')=t.prompt_item_id
      AND json_extract(g.params_json,'$.seed')=json_extract(t.seeds,'$['||NEW.ordinal||']')
      AND coalesce(json_extract(g.params_json,'$.cache_seed'),json_extract(g.params_json,'$.seed'))=t.cache_seed
      AND json_extract(g.params_json,'$.runtime.lora_sha256')=r.lora_sha256
      AND json_extract(g.params_json,'$.width')=coalesce(
          json_extract(r.runtime_json,'$.prompt_sizes."'||t.prompt_index||'"[0]'),r.width)
      AND json_extract(g.params_json,'$.height')=coalesce(
          json_extract(r.runtime_json,'$.prompt_sizes."'||t.prompt_index||'"[1]'),r.height)
      AND json_extract(g.params_json,'$.steps')=r.inference_steps
      AND json_extract(g.params_json,'$.cfg_scale')=r.cfg_scale
      AND json_extract(g.params_json,'$.lora_weight')=r.lora_weight
      AND json_extract(g.params_json,'$.negative_prompt') IS json_extract(r.runtime_json,'$.negative_prompt')
      AND json_extract(g.params_json,'$.sampler') IS json_extract(r.runtime_json,'$.sampler')
      AND json_extract(g.params_json,'$.scheduler') IS json_extract(r.runtime_json,'$.scheduler')
      AND NOT EXISTS (
          SELECT 1 FROM preference_candidates c JOIN generated_images other ON other.id=c.generated_image_id
          WHERE c.group_id=p.id AND c.prompt_item_id=t.prompt_item_id AND json_extract(other.params_json,'$.seed')=json_extract(g.params_json,'$.seed')
      )
)
BEGIN SELECT RAISE(ABORT,'candidate input, owner, ordinal or seed mismatch'); END;
