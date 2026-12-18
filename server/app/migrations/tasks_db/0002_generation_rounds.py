"""Preallocate validation images and persist the exact assignments of each attempt."""


def up(migrator, db):
    if not db.table_exists("generated_images"):
        return
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS generation_rounds (
            id TEXT NOT NULL PRIMARY KEY,
            train_job_id TEXT REFERENCES train_jobs(id) ON DELETE CASCADE,
            eval_run_id TEXT REFERENCES lora_eval_runs(id) ON DELETE CASCADE,
            run_token TEXT NOT NULL, request_id TEXT NOT NULL, request_sha256 TEXT NOT NULL,
            step INTEGER, validation_version INTEGER,
            action TEXT NOT NULL CHECK (action IN ('generate','skip')),
            confirmed INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
            CHECK ((train_job_id IS NULL) <> (eval_run_id IS NULL)),
            UNIQUE (train_job_id,run_token,step), UNIQUE (train_job_id,run_token,request_id),
            UNIQUE (eval_run_id,run_token)
        )
    """)
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS generation_round_items (
            round_id TEXT NOT NULL REFERENCES generation_rounds(id) ON DELETE CASCADE,
            generated_image_id TEXT NOT NULL REFERENCES generated_images(id) ON DELETE RESTRICT,
            retry_count INTEGER NOT NULL, prompt_index INTEGER NOT NULL,
            PRIMARY KEY (round_id,generated_image_id), UNIQUE (round_id,prompt_index),
            UNIQUE (generated_image_id,retry_count)
        )
    """)
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS train_validation_items (
            job_id TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
            step INTEGER NOT NULL, validation_version INTEGER NOT NULL, prompt_index INTEGER NOT NULL,
            generated_image_id TEXT NOT NULL UNIQUE REFERENCES generated_images(id) ON DELETE RESTRICT,
            PRIMARY KEY (job_id,step,validation_version,prompt_index)
        )
    """)
