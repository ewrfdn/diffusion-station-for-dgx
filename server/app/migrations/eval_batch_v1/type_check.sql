CREATE TRIGGER IF NOT EXISTS eval_type_check BEFORE INSERT ON lora_eval_runs
WHEN CASE NEW.type
    WHEN 'batch' THEN json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
                      OR json_extract(NEW.runtime_json,'$.images_per_prompt') NOT BETWEEN 1 AND 32
                      OR json_extract(NEW.runtime_json,'$.seed_mode') IS NOT 'random'
    ELSE json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT NULL
         AND (json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
              OR json_extract(NEW.runtime_json,'$.images_per_prompt')<>1)
END
BEGIN SELECT RAISE(ABORT,'invalid images_per_prompt'); END;
