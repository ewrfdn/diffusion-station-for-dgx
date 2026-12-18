CREATE TRIGGER IF NOT EXISTS pg_snapshot BEFORE INSERT ON preference_groups
WHEN NOT EXISTS (
    SELECT 1 FROM lora_eval_runs r JOIN feature_caches f ON f.id=r.val_cache_id
    WHERE r.id=NEW.run_id AND r.type='batch' AND r.status='queued' AND r.retry_count=0
      AND NOT EXISTS (SELECT 1 FROM generation_rounds WHERE eval_run_id=r.id)
      AND r.val_prompt_set_id=NEW.val_prompt_set_id
      AND f.val_prompt_set_id=NEW.val_prompt_set_id AND f.cache_type='val_prompt' AND f.status='ready'
      AND f.model_id=json_extract(r.runtime_json,'$.model_id')
      AND json_extract(r.runtime_json,'$.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.request.type')='batch'
      AND json_extract(NEW.params_json,'$.request.group_type')=NEW.group_type
      AND json_extract(NEW.params_json,'$.request.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.request.val_prompt_set_id')=r.val_prompt_set_id
      AND CASE WHEN json_extract(r.asset_snapshot_json,'$.source_type') IS 'checkpoint' THEN
          r.lora_asset_id IS NULL
          AND json_type(NEW.params_json,'$.request.lora_asset_id') IS 'null'
          AND json_type(NEW.params_json,'$.run.lora_asset_id') IS 'null'
          AND json_extract(NEW.params_json,'$.request.checkpoint_id')=json_extract(r.asset_snapshot_json,'$.id')
      ELSE
          json_extract(NEW.params_json,'$.request.checkpoint_id') IS NULL
          AND json_extract(NEW.params_json,'$.request.lora_asset_id')=r.lora_asset_id
          AND json_extract(NEW.params_json,'$.run.lora_asset_id')=r.lora_asset_id
      END
      AND json_extract(NEW.params_json,'$.request.images_per_prompt')=json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(NEW.params_json,'$.run.id')=r.id
      AND json_extract(NEW.params_json,'$.run.type')=r.type
      AND json_extract(NEW.params_json,'$.run.val_prompt_set_id')=r.val_prompt_set_id
      AND json_extract(NEW.params_json,'$.run.val_cache_id')=r.val_cache_id
      AND json_extract(NEW.params_json,'$.run.set_name')=r.set_name
      AND json_extract(NEW.params_json,'$.run.prompts_sha256')=r.prompts_sha256
      AND json_extract(NEW.params_json,'$.run.lora_sha256')=r.lora_sha256
      AND json_extract(NEW.params_json,'$.run.lora_weight')=r.lora_weight
      AND json_extract(NEW.params_json,'$.run.width')=r.width
      AND json_extract(NEW.params_json,'$.run.height')=r.height
      AND json_extract(NEW.params_json,'$.run.inference_steps')=r.inference_steps
      AND json_extract(NEW.params_json,'$.run.cfg_scale')=r.cfg_scale
      AND json_extract(NEW.params_json,'$.run.runtime.images_per_prompt')=json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(NEW.params_json,'$.run.runtime.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.run.asset_snapshot.id')=json_extract(r.asset_snapshot_json,'$.id')
      -- 检查原任务的全部配置路径和值，JSON 对象的键顺序不影响判断。
      AND NOT EXISTS (
          SELECT fullkey,type,atom FROM json_tree(r.runtime_json)
          EXCEPT SELECT fullkey,type,atom FROM json_tree(json_extract(NEW.params_json,'$.run.runtime'))
      )
      AND NOT EXISTS (
          SELECT fullkey,type,atom FROM json_tree(r.asset_snapshot_json)
          EXCEPT SELECT fullkey,type,atom FROM json_tree(json_extract(NEW.params_json,'$.run.asset_snapshot'))
      )
      AND f.item_count=json_array_length(NEW.params_json,'$.prompts')
      AND NEW.item_count=f.item_count*json_extract(r.runtime_json,'$.images_per_prompt')
      AND f.item_count=(SELECT count(*) FROM val_prompt_cache_items WHERE feature_cache_id=f.id)
)
BEGIN SELECT RAISE(ABORT,'invalid group snapshot or run'); END;
