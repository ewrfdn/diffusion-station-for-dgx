CREATE TRIGGER eval_type_check BEFORE INSERT ON lora_eval_runs
WHEN CASE NEW.type
    WHEN 'batch' THEN json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
                      OR json_extract(NEW.runtime_json,'$.images_per_prompt') NOT BETWEEN 1 AND 32
                      OR CASE json_extract(NEW.runtime_json,'$.seed_mode')
                          WHEN 'random' THEN json_extract(NEW.runtime_json,'$.seed') IS NOT NULL
                          WHEN 'fixed' THEN json_extract(NEW.runtime_json,'$.images_per_prompt')<>1
                              OR json_type(NEW.runtime_json,'$.seed') IS NOT 'text'
                              OR CAST(json_extract(NEW.runtime_json,'$.seed') AS INTEGER)<0
                              OR json_extract(NEW.runtime_json,'$.seed') IS NOT
                                  CAST(CAST(json_extract(NEW.runtime_json,'$.seed') AS INTEGER) AS TEXT)
                          ELSE 1
                      END
    ELSE json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT NULL
         AND (json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
              OR json_extract(NEW.runtime_json,'$.images_per_prompt')<>1)
END
BEGIN SELECT RAISE(ABORT,'invalid images_per_prompt or batch seed'); END;
