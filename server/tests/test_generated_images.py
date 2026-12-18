"""Cross-source history, atomic training callbacks and retries with a mock Agent."""

from PIL import Image

from server.tests import test_evaluations

HISTORY = "/api/generated-images"
API = test_evaluations.API


class GeneratedImagesTest(test_evaluations.EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.path = self.root / "jobs/train_old/samples/step_000000/prompt_00.png"
        self.path.parent.mkdir(parents=True)
        Image.new("RGB", (80, 48), "green").save(self.path)
        self.payload = {
            "image_path": str(self.path),
            "prompt_index": 0,
            "prompt_text": "scene",
            "seed": test_evaluations.LARGE_SEED,
            "width": 80,
            "height": 48,
        }

    def history(self, **filters):
        result = self.client.get(HISTORY, params=filters)
        result.raise_for_status()
        return result.json()

    def test_atomic_training_callback_and_replacement(self):
        def send(seq, manifest, data):
            result = self.event(
                "train_old", seq, "validation_samples", step=0, images=[data], created_at=manifest
            )
            result.raise_for_status()
            return result.json()["duplicate"]

        self.assertFalse(send(1, "first", self.payload))
        self.assertTrue(send(1, "first", self.payload))
        self.assertFalse(send(2, "first", self.payload))
        page = self.history(origin="train_sample", status="succeeded", model_id="m")
        self.assertEqual(page["total"], 1)
        old = page["items"][0]
        self.assertEqual(old["params"]["seed"], str(test_evaluations.LARGE_SEED))
        self.assertFalse(old["params"]["source"]["legacy"])
        self.assertNotIn("callback_token", str(page))
        self.assertEqual(old["file_relpath"], self.path.relative_to(self.root).as_posix())
        url = f"/api/images/{old['sample_id']}?type=train_sample"
        self.client.get(url).raise_for_status()
        sha = test_evaluations.sha(self.path.read_bytes())
        self.assertEqual(self.history(file_sha256=sha)["items"][0]["file_state"], "available")
        # Rescanning the old manifest after lazy hash verification must retain its ID.
        self.assertFalse(send(4, "first", self.payload))
        self.assertEqual(self.repo.lora_samples.get(old["sample_id"])["file_sha256"], sha)
        self.assertEqual(self.history()["total"], 1)
        conflict = self.event(
            "train_old",
            3,
            "validation_samples",
            step=0,
            images=[{**self.payload, "seed": 99}],
            created_at="first",
        )
        self.assertEqual(conflict.status_code, 409)
        # A failed write did not consume the callback sequence.
        self.assertFalse(send(3, "second", {**self.payload, "seed": 99}))
        self.assertEqual(self.history(limit=1)["total"], 2)
        active = self.repo.lora_samples.list("train_old")[0]
        self.assertEqual(active["seed"], 99)
        self.assertNotEqual(active["generated_image_id"], old["id"])
        self.assertEqual(active["id"], old["sample_id"])
        self.assertEqual(self.client.get(url + "&generation_id=" + old["id"]).status_code, 404)
        self.client.get(url + "&generation_id=" + active["generated_image_id"]).raise_for_status()
        retired = next(row for row in self.history(file_sha256=sha)["items"] if row["id"] == old["id"])
        self.assertEqual(retired["file_state"], "purged")
        self.assertIsNone(retired["sample_id"])
        self.assertEqual(len(self.history(offset=1)["items"]), 1)

    def test_retry_only_failed_positions_keeps_ids_and_reviews(self):
        run = self.post_runs(weights=[0.75])[0]["id"]
        self.complete_cache()
        test_evaluations.reconcile(self.repo, self.agent, self.settings)
        first, second = self.client.get(f"{API}/{run}").json()["samples"]
        path = self.root / "lora-evals" / run / "prompt_00.png"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.path.read_bytes())
        done = {"prompt_index": 0, "status": "succeeded", "image_relpath": path.name}
        self.event(run, 1, "job_finished", status="partial", samples=[done]).raise_for_status()
        self.client.patch(f"{API}/samples/{first['id']}", json={"verdict": "pass"}).raise_for_status()
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "run_token": f"{run}:r{spec['retry_count']}",
            "status": "queued",
            "seq": 0,
        }
        result = self.client.post(f"{API}/{run}/retry")
        self.assertEqual(result.status_code, 202, result.text)
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual((spec["retry_indices"], len(spec["prompts"])), ([1], 2))
        self.assertEqual(self.client.post(f"{API}/{run}/retry").status_code, 409)
        self.assertTrue(self.event(run, 99, "job_finished", status="failed").json()["duplicate"])
        retried = path.parent / "retry_1" / "prompt_01.png"
        retried.parent.mkdir()
        Image.new("RGB", (96, 64), "blue").save(retried)
        self.client.post(
            test_evaluations.CALLBACK,
            headers={"Authorization": "Bearer " + self.settings.effective_train_agent_token},
            json={
                "job_id": run,
                "seq": 1,
                "event_id": "retry",
                "run_token": run + ":r1",
                "timestamp": "now",
                "type": "job_finished",
                "payload": {
                    "status": "succeeded",
                    "samples": [{"prompt_index": 1, "status": "succeeded", "image_relpath": retried.name}],
                },
            },
        ).raise_for_status()
        data = self.client.get(f"{API}/{run}").json()
        self.assertEqual(data["run"]["status"], "succeeded")
        self.assertEqual(data["samples"][0]["verdict"], "pass")
        for original, count, file in ((first, 0, path), (second, 1, retried)):
            sample = data["samples"][count]
            self.assertEqual(sample["generated_image_id"], original["generated_image_id"])
            self.assertEqual(sample["retry_count"], count)
            self.assertEqual(
                self.client.get(f"/api/images/{original['id']}?type=eval_sample").content, file.read_bytes()
            )
        page = self.history(origin="eval_sample", status="succeeded")
        self.assertEqual(page["total"], 2)
        self.assertEqual({row["file_width"] for row in page["items"]}, {80, 96})
        self.assertEqual(
            {row["file_relpath"] for row in page["items"]},
            {p.relative_to(self.root).as_posix() for p in (path, retried)},
        )
        self.assertEqual(self.client.post(f"{API}/{run}/retry").status_code, 409)
        self.client.delete(f"{API}/{run}").raise_for_status()
        self.assertEqual({r["file_state"] for r in self.history()["items"]}, {"purged"})

    def test_changed_file_does_not_replace_known_hash(self):
        rec = self.repo.lora_samples.upsert("train_old", 0, [self.payload])[0]
        url = f"/api/images/{rec['id']}?type=train_sample"
        self.client.get(url).raise_for_status()
        digest = self.history()["items"][0]["file_sha256"]
        Image.new("RGB", (80, 48), "blue").save(self.path)
        self.assertEqual(self.client.get(url).status_code, 404)
        row = self.history()["items"][0]
        self.assertEqual((row["file_state"], row["file_sha256"]), ("invalid", digest))
