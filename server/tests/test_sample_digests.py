"""Image metadata, idempotent migration and the two sample-source LRUs."""

import hashlib

from server.app.services import lora_eval_runs
from server.app.services.training import TrainingService
from server.tests import test_evaluations


def info(data):
    return {"file_sha256": hashlib.sha256(data).hexdigest(), "file_size_bytes": len(data)}


class SampleDigestTest(test_evaluations.EvaluationFixture):
    def setUp(self):
        super().setUp()
        image = self.root / "jobs" / "train_old" / "samples" / "step_000000" / "prompt_00.png"
        self.image = {"prompt_index": 0, "image_path": str(image)}

    def test_callbacks_update_only_the_affected_samples(self):
        first = info(b"first")
        second = info(b"replacement")
        job = "train_old"
        run = self.post_runs(weights=[0])[0]["id"]
        self.complete_cache()
        output = {"prompt_index": 0, "status": "succeeded", "image_relpath": "prompt_00.png"}
        self.event(run, 1, "eval_sample", **output, **first).raise_for_status()
        self.event(
            run,
            2,
            "job_finished",
            status="partial",
            samples=[output, {"prompt_index": 1, "status": "failed", **second}],
        ).raise_for_status()
        done, failed = lora_eval_runs.detail(self.repo, run)["samples"]
        self.assertEqual(done["file_sha256"], first["file_sha256"])
        self.assertEqual(done["file_size_bytes"], len(b"first"))
        self.assertIsNone(failed["file_sha256"])
        self.assertIsNone(failed["file_size_bytes"])
        self.assertIsNone(self.repo.eval_sources.get(failed["id"]))
        evaluation = self.repo.eval_sources.get(done["id"])
        self.assertEqual(evaluation.digest, first["file_sha256"])

        for seq, metadata in enumerate((first, second, {}), start=1):
            self.event(
                job, seq, "validation_samples", step=0, images=[{**self.image, **metadata}]
            ).raise_for_status()
            sample = self.repo.lora_samples.list(job)[0]
            self.assertEqual(sample["file_sha256"], metadata.get("file_sha256"))
            self.assertEqual(sample["file_size_bytes"], metadata.get("file_size_bytes"))
            self.assertEqual(self.repo.train_sources.get(sample["id"]).digest, metadata.get("file_sha256"))

        baseline, tail = self.repo.lora_samples.upsert(job, 100, [{**self.image, **second}])
        self.repo.train_metrics.prune_job_tail_after_step(job, 50)
        self.assertIsNone(self.repo.train_sources.get(tail["id"]))
        self.assertIsNotNone(self.repo.train_sources.get(baseline["id"]))
        self.repo.train_jobs.delete(job)
        self.assertIsNone(self.repo.train_sources.get(baseline["id"]))
        self.assertIs(self.repo.eval_sources.get(done["id"]), evaluation)
        lora_eval_runs.delete_run(self.repo, run)
        self.assertIsNone(self.repo.eval_sources.get(done["id"]))

    def test_legacy_rows_survive_repeated_initialization(self):
        sample = self.repo.lora_samples.upsert("train_old", 0, [self.image])[0]
        run = self.post_runs(weights=[0])[0]["id"]
        self.complete_cache()
        output = {"prompt_index": 0, "status": "succeeded", "image_relpath": "prompt_00.png"}
        self.event(run, 1, "job_finished", status="partial", samples=[output]).raise_for_status()
        db = self.db
        with db:
            for table in ("lora_samples", "lora_eval_samples"):
                db.execute(f"ALTER TABLE {table} DROP COLUMN file_sha256")
                db.execute(f"ALTER TABLE {table} DROP COLUMN file_size_bytes")
        reopened = TrainingService(self.repo.db_path)
        reopened.initialize()
        reopened.initialize()
        old_training = reopened.lora_samples.get(sample["id"])
        old_evaluation = lora_eval_runs.detail(reopened, run)["samples"][0]
        self.assertEqual(old_training["image_path"], self.image["image_path"])
        self.assertEqual(old_evaluation["image_relpath"], output["image_relpath"])
        for row in (old_training, old_evaluation):
            self.assertIsNone(row["file_sha256"])
            self.assertIsNone(row["file_size_bytes"])
        self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
