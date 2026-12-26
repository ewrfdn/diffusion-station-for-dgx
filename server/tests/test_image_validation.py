"""Image conditions stay frozen through encoding, sampling and changes to an editor."""

import json

from server.app.services import image_conditioning
from server.app.services.prompt_cache import _encoded_prompts
from server.tests.test_evaluations import API, CACHE, EvaluationFixture, sha
from server.tests.test_shared_images import png
from server.tests.test_validation_archive import API as SETS
from server.tests.test_validation_archive import case, package


class ImageEvaluationTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {
            "supports_image_validation": True, "supports_base_evaluation": True, "supports_batch_evaluation": True,
        }
        a, b = "images/a.png", "images/b.png"
        self.red, self.blue = png("red"), png("blue")
        data = package([
            ("1.json", case("edit", [a])), ("2.json", case("reference", [a])),
            ("3.json", case("reference", [a, b])), ("4.json", case("reference", [b, a])),
            (a, self.red), (b, self.blue),
        ])
        response = self.client.post(SETS + "/import", files={"file": ("group.zip", data)})
        self.assertEqual(response.status_code, 201, response.text)
        self.group = response.json()
        self.sid = self.group["id"]
        self.body.update(val_prompt_set_id=self.sid, width=512, height=512, weights=[0.5])
        self.manual = {"model_id": "m", "val_prompt_set_id": self.sid, "width": 512, "height": 512}

    def prepare(self):
        response = self.client.post(CACHE + "/val", json=self.manual)
        self.assertEqual(response.status_code, 202, response.text)
        return self.complete_cache()

    def test_keys_and_staged_files(self):
        spec = self.prepare()
        config = spec["encoder_config"]
        prompts = spec["prompts"]
        self.assertEqual(config["image_conditioning"], {"version": 1, "width": 512, "height": 512, "negative_prompt": None})
        self.assertEqual(len({p["encoding_key"] for p in prompts}), 4)
        self.assertEqual(prompts[2]["image_sha256s"], [sha(self.red), sha(self.blue)])
        self.assertEqual(prompts[3]["image_sha256s"], [sha(self.blue), sha(self.red)])
        self.assertEqual([p["mode"] for p in prompts], ["edit", "reference", "reference", "reference"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM val_prompt_cache_images").fetchone()[0], 6)
        folder = self.root / "val-cache" / spec["feature_cache_id"] / "inputs"
        self.assertEqual({p.name for p in folder.iterdir()}, {sha(self.red), sha(self.blue)})
        changed = {**prompts[0], "label": "新", "seed": 11}
        self.assertEqual(_encoded_prompts([changed], config)[0]["encoding_key"], prompts[0]["encoding_key"])
        caches = self.client.get(CACHE).json()["items"]
        cache = next(c for c in caches if c["id"] == spec["feature_cache_id"])
        self.assertEqual(cache["image_conditioning"]["width"], 512)
        preview = f"/api/images/{cache['id']}/inputs/0?type=val_cache&prompt_index="
        self.assertEqual(self.client.get(preview + "0").content, self.red)
        self.assertEqual(self.client.get(preview + "4095").status_code, 404)  # Valid index, no row in this cache.
        self.assertEqual(self.client.get(preview + "4096").status_code, 422)
        self.assertTrue(image_conditioning.intact(folder.parent, prompts))
        (folder / sha(self.red)).write_bytes(self.blue)
        response = self.client.post(API, json={**self.body, "val_cache_id": spec["feature_cache_id"]})
        self.assertEqual(response.status_code, 409, response.text)
        self.agent.submit_eval_job.assert_not_called()

    def test_auto_prepare_edit_and_reuse_frozen_inputs(self):
        run, = self.post_runs()
        spec = self.complete_cache()
        self.assertEqual(run["val_cache_id"], spec["feature_cache_id"])
        url = f"{SETS}/{self.sid}/image"
        update = {"name": "改图", "revision": self.group["revision"],
                  "items": [{"mode": "edit", "prompt_text": "不同", "images": [{"upload": 0}]}]}
        response = self.client.put(url, data={"data": json.dumps(update)}, files={"files": ("new.png", png("green"))})
        self.assertEqual(response.status_code, 200, response.text)
        saved, = self.post_runs(val_cache_id=spec["feature_cache_id"], seed_mode="fixed", seed="99")
        submitted = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(submitted["prompts"], spec["prompts"])
        self.assertEqual(len(submitted["images"]), 4)
        for image in submitted["images"]:
            params = image["params"]
            p = spec["prompts"][image["prompt_index"]]
            self.assertEqual(params["mode"], p["mode"])
            self.assertEqual(params["image_sha256s"], p["image_sha256s"])
            self.assertEqual(params["seed"], "99")
            self.assertEqual(params["image_conditioning_version"], 1)
        samples = self.client.get(f"{API}/{saved['id']}").json()["samples"]
        self.assertEqual(samples[2]["image_sha256s"], [sha(self.red), sha(self.blue)])
        gid = samples[2]["generated_image_id"]
        self.assertEqual(self.client.get(f"/api/images/{gid}/inputs/1?type=generated").content, self.blue)
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_dimensions_and_agent_guard(self):
        no_shape = {"model_id": "m", "val_prompt_set_id": self.sid}
        self.assertEqual(self.client.post(CACHE + "/val", json=no_shape).status_code, 422)
        self.agent.get_cluster_status.return_value = {}
        self.assertEqual(self.client.post(API, json=self.body).status_code, 409)
        self.agent.submit_precache_job.assert_not_called()
        self.agent.get_cluster_status.return_value = {"supports_image_validation": True}
        cache_id = self.prepare()["feature_cache_id"]
        r = self.client.post(API, json={**self.body, "val_cache_id": cache_id, "width": 768})
        self.assertEqual(r.status_code, 409)
        self.agent.submit_eval_job.assert_not_called()

    def test_training_rejects_invalid_inputs_before_dispatch_and_on_resume(self):
        cid = self.prepare()["feature_cache_id"]
        url = "/api/training/jobs"
        body = {"display_name": "Image sampling", "train_cache_id": "fc_old", "val_cache_id": cid,
                "target_nodes": ["spark-0"]}
        self.assertEqual(self.client.post(url, json=body).status_code, 409)
        self.agent.get_cluster_status.return_value["supports_training_image_validation"] = True
        for fields, code in [
            ({"validation": {"width": 768}}, 409),
            ({"validation": {"enabled": False}}, 422),
            ({"validation": {"image_conditioning": {"version": 1}}}, 422),
            ({"training": {"eval_every_steps": 0}}, 422),
        ]:
            result = self.client.post(url, json={**body, **fields})
            self.assertEqual(result.status_code, code, result.text)
        self.agent.submit_train_job.assert_not_called()
        created = self.client.post(url, json=body)
        self.assertEqual(created.status_code, 202, created.text)
        job = created.json()
        self.assertEqual(job["spec"]["validation"]["width"], 512)
        self.assertEqual(job["spec"]["validation"]["image_conditioning"]["height"], 512)
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=37, latest_resume_state_dir="snapshot")
        with self.db:
            self.db.execute("DELETE FROM val_prompt_cache_images WHERE feature_cache_id=? AND prompt_index=1", (cid,))
        resume = self.client.post(f"{url}/{job['id']}/resume", json={"resume_mode": "exact_state"})
        self.assertEqual(resume.status_code, 409, resume.text)
        self.assertIn("输入图片", resume.text)
        self.agent.resume_job.assert_not_called()

    def test_batch_uses_inputs_for_each_seed(self):
        spec = self.prepare()
        self.post_runs(type="batch", group_type="DPO", seed_mode="random", images_per_prompt=2,
                       val_cache_id=spec["feature_cache_id"])
        submitted = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(submitted["prompts"], spec["prompts"])
        self.assertEqual(len(submitted["images"]), 8)
        for image in submitted["images"]:
            prompt = spec["prompts"][image["prompt_index"] // 2]
            self.assertEqual(image["params"]["image_sha256s"], prompt["image_sha256s"])
