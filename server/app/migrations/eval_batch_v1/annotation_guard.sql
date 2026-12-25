CREATE TRIGGER IF NOT EXISTS pa_check BEFORE INSERT ON preference_annotations
BEGIN
    SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM preference_candidates WHERE group_id=NEW.group_id
        AND prompt_item_id=NEW.prompt_item_id) THEN RAISE(ABORT,'unknown group prompt') END;
    SELECT CASE WHEN NEW.revision<>(SELECT coalesce(max(revision),0)+1 FROM preference_annotations WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id)
        THEN RAISE(ABORT,'stale annotation revision') END;
    SELECT CASE WHEN json_extract(NEW.validate_json,'$.decision')<>'withdrawn' AND NOT EXISTS (
        SELECT 1 FROM preference_group_progress WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND available_count=images_per_prompt
          AND (NEW.kind<>'pairwise' OR distinct_count=images_per_prompt)
    ) THEN RAISE(ABORT,'group not ready') END;
    SELECT CASE WHEN NEW.kind='pairwise' AND json_extract(NEW.validate_json,'$.decision')='pair'
      AND 2<>(SELECT count(*) FROM preference_candidates
        WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND id IN (json_extract(NEW.validate_json,'$.chosen_id'),
                                               json_extract(NEW.validate_json,'$.rejected_id')))
      THEN RAISE(ABORT,'pair must name two candidates in this group') END;
    SELECT CASE WHEN NEW.kind='rewards' AND json_extract(NEW.validate_json,'$.decision')='scored' AND (
      CASE WHEN NEW.actor_type='human' AND NEW.role='decision' AND json_type(NEW.validate_json,'$.score_patch')='true'
        THEN json_array_length(NEW.validate_json,'$.scores') NOT BETWEEN 1 AND 32 OR EXISTS (
            SELECT 1 FROM json_each(NEW.validate_json,'$.scores') s
            WHERE coalesce(json_type(s.value,'$.score') IN ('integer','real')
                AND json_extract(s.value,'$.score') BETWEEN 0 AND 100
                AND abs(json_extract(s.value,'$.reward')-json_extract(s.value,'$.score')/100.0)<1e-12,0)=0
        )
        ELSE (SELECT count(*) FROM preference_candidates WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id)
          <> json_array_length(NEW.validate_json,'$.scores')
      END
      OR json_array_length(NEW.validate_json,'$.scores')<>(
        SELECT count(DISTINCT c.id) FROM json_each(NEW.validate_json,'$.scores') s
        JOIN preference_review_candidates c ON c.group_id=NEW.group_id AND c.prompt_item_id=NEW.prompt_item_id AND c.id=json_extract(s.value,'$.candidate_id')
        WHERE s.type='object' AND json_type(s.value,'$.candidate_id')='text'
          AND (c.source_candidate_id IS NULL OR (NEW.actor_type='human' AND NEW.role='decision'
               AND json_type(NEW.validate_json,'$.score_patch')='true' AND c.file_state='available'))
          AND json_type(s.value,'$.reward') IN ('integer','real')
          AND abs(CAST(json_extract(s.value,'$.reward') AS REAL))<=1.7976931348623157e308
      )
    ) THEN RAISE(ABORT,'expected one finite reward per candidate') END;
END;
