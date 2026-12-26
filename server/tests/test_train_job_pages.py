"""Training list pagination and per-optimizer-step timing, using a temporary task database."""

from contextlib import contextmanager
from unittest.mock import patch

from server.tests.test_evaluations import EvaluationFixture

JOBS = "/api/training/jobs"


class TestTrainJobPages(EvaluationFixture):
    def page(self, **params):
        response = self.client.get(JOBS, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def add_job(self, name, status):
        template = self.repo.train_jobs.get("train_old")
        self.repo.train_jobs.create({
            **template, "id": name, "display_name": name, "status": status,
            "spec": {
                "runtime": {"callback_token": "private-secret"},
                "init_checkpoint_source_path": "private-path",
            },
        })

    def record(self, job, *durations, start=1):
        self.repo.train_metrics.upsert(job, [
            {"step": step, "epoch": 1, "lr": 1e-5, "loss": 0.1, "step_time_sec": seconds}
            for step, seconds in enumerate(durations, start)
        ])

    def timing(self):
        row, = self.page(limit=1)["items"]
        return row["training_time_sec"], row["avg_step_time_sec"]

    def test_stable_pages_report_global_counts_and_preserve_legacy_unpaged_response(self):
        for name, status in (("a", "running"), ("c", "failed"), ("b", "queued"), ("d", "cancelled")):
            self.add_job(name, status)
        with self.db:
            self.db.execute("UPDATE train_jobs SET created_at='2026-01-02' WHERE id!='train_old'")
            self.db.execute("UPDATE train_jobs SET created_at='2026-01-01' WHERE id='train_old'")
        self.record("a", 8, 2)
        self.record("c", 3)
        self.record("train_old", 60)
        combined = []
        for offset, expected in ((0, 2), (2, 2), (4, 1), (6, 0)):
            page = self.page(limit=2, offset=offset)
            self.assertEqual((page["total"], page["active"]), (5, 2))
            self.assertEqual((page["limit"], page["offset"]), (2, offset))
            self.assertEqual(len(page["items"]), expected)
            self.assertNotIn("private-", str(page))
            for row in page["items"]:
                self.assertNotIn("spec_json", row)
                self.assertNotIn("metrics", row)
            combined.extend(page["items"])
        self.assertEqual([row["id"] for row in combined], ["d", "c", "b", "a", "train_old"])
        self.assertEqual([row["training_time_sec"] for row in combined], [None, 3, None, 10, 60])
        self.assertEqual([row["avg_step_time_sec"] for row in combined], [None, 3, None, 5, 60])
        self.assertEqual(self.page()["items"], combined)

    def test_invalid_pagination_does_not_return_an_unbounded_page(self):
        for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"offset": 2**53}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get(JOBS, params=params).status_code, 422)

    def test_skip_invalid_times_and_count_each_completed_update_only_once(self):
        self.assertEqual(self.timing(), (None, None))
        self.record("train_old", 500, 0, None, -1, float("inf"), start=0)
        self.assertEqual(self.timing(), (None, None))
        self.record("train_old", 2.5, 5.5, start=5)
        self.assertEqual(self.timing(), (8, 4))
        self.record("train_old", 3.5, start=6)
        self.assertEqual(self.timing(), (6, 3))

    def test_resume_prunes_old_tail_and_progress_reset_ignores_retained_points(self):
        self.record("train_old", 1, 3, 10)
        self.repo.train_metrics.prune_job_tail_after_step("train_old", 2)
        self.assertEqual(self.timing(), (4, 2))
        self.repo.train_jobs.restart_validation_training("train_old")
        self.assertEqual(self.timing(), (None, None))
        self.record("train_old", 7)
        self.assertEqual(self.timing(), (7, 7))

    def test_query_count_does_not_grow_with_page_size(self):
        for i in range(5):
            self.add_job(f"job_{i}", "succeeded")
            self.record(f"job_{i}", 5, 10)
        connect = self.repo._connect
        statements = []

        @contextmanager
        def trace():
            with connect() as conn:
                conn.set_trace_callback(statements.append)
                yield conn

        with patch.object(self.repo, "_connect", trace):
            for size in (1, 6):
                statements.clear()
                result = self.repo.train_jobs.list_page(limit=size, offset=0)
                self.assertEqual(len(result["items"]), size)
                reads = [s for s in statements if s.lstrip().upper().startswith(("WITH", "SELECT"))]
                self.assertLessEqual(len(reads), 2)
                self.assertEqual(sum("train_metrics" in s for s in reads), 1)
