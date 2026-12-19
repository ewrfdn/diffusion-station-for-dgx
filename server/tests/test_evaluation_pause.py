"""Pause/resume transitions with an isolated workbench and simulated Master replies."""

from unittest.mock import patch

from server.app.services.evaluations import reconcile
from server.app.utils.errors import ServiceError
from server.tests.test_evaluations import API, CACHE, EvaluationFixture, item


class EvaluationPauseTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "status": "queued",
            "run_token": f"{spec['job_id']}:r{spec.get('retry_count', 0)}",
            "seq": 0,
        }

    def start(self):
        self.cache(self.sid)
        self.complete_cache()
        return self.post_runs(weights=[1])[0]["id"]

    def action(self, rid, action, expected=202):
        response = self.client.post(f"{API}/{rid}/{action}")
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def test_hold_one_waiting_run_without_pausing_shared_cache(self):
        first, other = self.post_runs(weights=[0.5, 1])
        rid = first["id"]
        self.assertEqual(self.action(rid, "pause")["status"], "paused")
        self.assertEqual(self.action(rid, "resume")["stage"], "waiting_cache")
        self.assertEqual(self.action(rid, "pause")["status"], "paused")
        self.complete_cache()
        self.repo.initialize()
        reconcile(self.repo, self.agent, self.settings)
        self.agent.submit_eval_job.assert_called_once()
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["job_id"], other["id"])
        self.agent.cancel_job.assert_not_called()
        self.assertEqual(self.action(rid, "resume")["status"], "queued")
        self.assertNotIn("retry_count", self.agent.submit_eval_job.call_args.args[0])
        self.action(rid, "resume", 409)
        self.assertEqual(self.agent.submit_eval_job.call_count, 2)

    def test_paused_job_survives_recovery_and_can_stop_locally(self):
        rid = self.start()
        self.agent.cancel_job.return_value = {"status": "cancelled", "run_token": rid + ":r0", "seq": 1}
        paused = self.action(rid, "pause")
        self.assertEqual(paused["status"], "paused")
        self.assertIsNone(paused["prior_runtime_ms"])
        self.assertIsNone(paused["finished_at"])
        self.assertEqual(self.action(rid, "pause"), paused)
        self.action(rid, "retry", 409)
        self.assertEqual(self.client.delete(f"{API}/{rid}").status_code, 409)
        self.assertEqual(self.client.delete(f"{CACHE}/{paused['val_cache_id']}").status_code, 409)
        self.assertEqual(self.client.delete("/api/training/jobs/train_old").status_code, 409)
        self.repo.initialize()
        reconcile(self.repo, self.agent, self.settings)
        self.agent.get_job.assert_not_called()
        self.agent.submit_eval_job.assert_called_once()
        self.assertEqual(self.client.get(API).json()["items"][0], paused)
        self.assertEqual(self.action(rid, "cancel", 200)["status"], "cancelled")
        self.agent.cancel_job.assert_called_once_with(rid)
        self.action(rid, "pause", 409)
        self.action(rid, "resume", 409)
        self.client.delete(f"{API}/{rid}").raise_for_status()
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_lost_pause_reply_keeps_request_through_stage_events_and_restart(self):
        rid = self.start()
        self.agent.cancel_job.side_effect = [
            ServiceError(503, "timeout"),
            {"status": "cancelled", "seq": 2, "run_token": rid + ":r0"},
        ]
        self.assertEqual(self.action(rid, "pause")["status"], "pausing")
        self.event(rid, 1, "stage_changed", to_stage="E_GENERATING").raise_for_status()
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "pausing")
        self.action(rid, "resume", 409)
        self.repo.initialize()
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {"status": "running", "seq": 1, "run_token": rid + ":r0"}
        reconcile(self.repo, self.agent, self.settings)
        self.assertEqual(self.agent.cancel_job.call_count, 2)
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "paused")
        self.agent.submit_eval_job.assert_called_once()
        self.assertEqual(self.action(rid, "resume")["status"], "queued")
        self.assertTrue(self.event(rid, 99, "job_finished", status="cancelled").json()["duplicate"])
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "queued")

    def test_recovery_reads_confirmed_stop_without_sending_a_second_cancel(self):
        rid = self.start()
        self.agent.cancel_job.side_effect = ServiceError(503, "timeout")
        self.assertEqual(self.action(rid, "pause")["status"], "pausing")
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {"status": "cancelled", "seq": 2, "run_token": rid + ":r0"}
        reconcile(self.repo, self.agent, self.settings)
        self.agent.cancel_job.assert_called_once_with(rid)
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "paused")

    def test_repeated_pauses_accumulate_only_active_segments_and_retry_resets_them(self):
        rid = self.start()
        for attempt in range(2):
            with patch("server.app.services.lora_eval_runs.utc_now_iso", return_value=f"2026-12-01T0{attempt}:00:00Z"):
                self.event(rid, 1, "stage_changed", attempt=attempt, to_stage="E_GENERATING").raise_for_status()
            self.agent.cancel_job.return_value = {
                "status": "cancelled", "run_token": f"{rid}:r{attempt}", "seq": 2,
            }
            with patch("server.app.services.lora_eval_runs.utc_now_iso", return_value=f"2026-12-01T0{attempt}:01:00Z"):
                paused = self.action(rid, "pause")
            self.assertEqual(paused["prior_runtime_ms"], (attempt + 1) * 60_000)
            self.assertEqual(paused["retry_count"], 0)
            self.assertEqual(self.action(rid, "resume")["status"], "queued")
        self.event(rid, 1, "job_finished", status="failed", attempt=2).raise_for_status()
        retry = self.action(rid, "retry")["run"]
        self.assertEqual(retry["retry_count"], 1)
        self.assertIsNone(retry["prior_runtime_ms"])
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["retry_count"], 3)

    def test_pausing_a_retry_counts_only_images_generated_since_that_retry(self):
        self.repo.val_prompt_sets.update(self.sid, None, None, [item(str(i)) for i in range(3)])
        rid = self.start()

        def generated(index):
            return {"status": "succeeded", "image_relpath": f"prompt_{index:02d}.png", "prompt_index": index}

        self.event(rid, 1, "job_finished", status="partial", samples=[generated(0)]).raise_for_status()
        self.action(rid, "retry")
        self.event(rid, 1, "eval_sample", attempt=1, **generated(1)).raise_for_status()
        self.agent.cancel_job.return_value = {"status": "cancelled", "run_token": rid + ":r1", "seq": 2}
        paused = self.action(rid, "pause")
        self.assertEqual((paused["generated"], paused["attempt_generated"], paused["retry_count"]), (2, 1, 1))
        self.action(rid, "resume")
        self.assertEqual(self.agent.submit_eval_job.call_args.args[0]["retry_indices"], [2])
        self.event(rid, 1, "job_finished", attempt=2, status="succeeded", samples=[generated(2)]).raise_for_status()
        done = self.client.get(API).json()["items"][0]
        self.assertEqual((done["generated"], done["attempt_generated"], done["retry_count"]), (3, 2, 1))

    def test_completed_job_wins_race_and_refused_pause_is_not_reported_as_held(self):
        rid = self.start()
        self.agent.cancel_job.side_effect = ServiceError(409, "refused")
        self.action(rid, "pause", 409)
        self.assertEqual(self.client.get(API).json()["items"][0]["status"], "queued")
        self.agent.cancel_job.side_effect = None
        self.agent.cancel_job.return_value = {
            "status": "cancelled", "seq": 1, "run_token": rid + ":r0",
            "samples": [
                {"status": "succeeded", "image_relpath": f"prompt_{i:02d}.png", "prompt_index": i}
                for i in range(2)
            ],
        }
        result = self.action(rid, "pause")
        self.assertEqual((result["status"], result["generated"]), ("succeeded", 2))
        self.action(rid, "resume", 409)
        self.agent.submit_eval_job.assert_called_once()
