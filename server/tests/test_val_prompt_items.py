"""Validation prompt edits and DPO dispatch through HTTP, using a temporary DB and a mock agent."""

from server.tests.test_evaluations import LARGE_SEED, EvaluationFixture, item

SETS = "/api/training/val-prompt-sets"


class ValPromptItemsTest(EvaluationFixture):
    def listing(self):
        response = self.client.get(SETS)
        self.assertEqual(response.status_code, 200, response.text)
        return {group["id"]: group for group in response.json()["items"]}

    def create_set(self, count):
        rows = [item(f"雨后街道 {i}", seed=i, label=f"街景 {i}") for i in range(count)]
        response = self.client.post(SETS, json={"name": f"街景 {count}", "items": rows})
        self.assertEqual(response.status_code, 201, response.text)
        return self.listing()[response.json()["id"]]

    def patch_items(self, group, items, *, check_revision=True):
        payload = {"items": items}
        if check_revision:
            payload["revision"] = group["revision"]
        response = self.client.patch(f"{SETS}/{group['id']}/items", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertNotEqual(result["revision"], group["revision"])
        self.assertEqual(result, self.listing()[group["id"]])
        return result

    def test_mixed_edits_keep_ids_order_and_omitted_fields(self):
        group = self.listing()[self.sid]
        self.assertRegex(group["revision"], r"^[0-9a-f]{64}$")
        first, second = group["items"]
        updated = self.patch_items(group, [
            {"prompt_text": "新场景"},
            {"id": first["id"], "label": "新标签"},
            {"prompt_text": "另一场景", "label": "侧面", "seed": 0},
        ])
        rows = updated["items"]
        self.assertEqual(len({r["id"] for r in rows}), 4)
        self.assertEqual([r["id"] for r in rows[:2]], [first["id"], second["id"]])
        self.assertEqual(rows[1], second)
        self.assertEqual(
            [(r["label"], r["prompt_text"], r["seed_text"]) for r in rows],
            [("新标签", first["prompt_text"], str(LARGE_SEED)),
             (second["label"], second["prompt_text"], "7"),
             ("", "新场景", "42"), ("侧面", "另一场景", "0")],
        )
        edited = self.patch_items(updated, [
            {"id": rows[3]["id"], "seed": str(LARGE_SEED)},
            {"id": second["id"], "prompt_text": "排练室"},
        ], check_revision=False)["items"]
        self.assertEqual([r["id"] for r in edited], [r["id"] for r in rows])
        self.assertEqual((edited[1]["prompt_text"], edited[1]["seed_text"]), ("排练室", "7"))
        self.assertEqual((edited[3]["label"], edited[3]["seed_text"]), ("侧面", str(LARGE_SEED)))
        self.agent.submit_precache_job.assert_not_called()
        self.agent.submit_eval_job.assert_not_called()

    def test_invalid_batch_leaves_both_sets_unchanged(self):
        other = self.create_set(1)
        before = self.listing()
        first, second = before[self.sid]["items"]
        edit = {"id": first["id"], "label": "不要保存"}
        append = {"prompt_text": "不要追加"}
        invalid = [
            {}, {"label": "缺少正文"}, {"prompt_text": ""}, {"prompt_text": " \n\t "},
            {"id": second["id"]}, {"id": "", **append}, {"id": "  ", **append}, {"id": None, **append},
            {"id": first["id"], "seed": 3}, {"id": other["items"][0]["id"], "seed": 4},
            {"id": second["id"], "prompt_text": "   "},
            *({"id": second["id"], field: None} for field in ("prompt_text", "label", "seed")),
            *({"id": second["id"], "seed": bad} for bad in (-1, str(2**63), "1.5", True)),
        ]
        for items in ([], None, *([edit, append, bad] for bad in invalid)):
            with self.subTest(items=items):
                response = self.client.patch(f"{SETS}/{self.sid}/items", json={"items": items})
                self.assertIn(response.status_code, range(400, 500), response.text)
                self.assertEqual(self.listing(), before)

    def test_stale_revision_does_not_change_the_newer_set(self):
        group = self.listing()[self.sid]
        latest = self.patch_items(group, [{"prompt_text": "已保存"}])
        for revision in (group["revision"], "a" * 63, "z" * 64):
            with self.subTest(revision=revision):
                response = self.client.patch(f"{SETS}/{self.sid}/items", json={
                    "revision": revision,
                    "items": [{"id": group["items"][0]["id"], "seed": 0}, {"prompt_text": "过期追加"}],
                })
                if revision == group["revision"]:
                    self.assertEqual(response.status_code, 409, response.text)
                else:
                    self.assertIn(response.status_code, range(400, 500), response.text)
                self.assertEqual(self.listing()[self.sid], latest)

    def test_full_set_accepts_edits_but_rejects_overflow_atomically(self):
        response = self.client.post(SETS, json={"name": "超限集合", "items": [item()] * 257})
        self.assertIn(response.status_code, range(400, 500), response.text)
        group = self.create_set(256)
        last = group["items"][-1]["id"]
        latest = self.patch_items(group, [{"id": last, "seed": 0}])
        self.assertEqual(latest["items"][-1]["seed_text"], "0")
        response = self.client.patch(f"{SETS}/{group['id']}/items", json={
            "revision": latest["revision"],
            "items": [{"id": last, "seed": 1}, {"prompt_text": "超出上限"}],
        })
        self.assertIn(response.status_code, range(400, 500), response.text)
        self.assertEqual(self.listing()[group["id"]], latest)

    def test_one_set_dispatches_200_prompts_in_one_800_image_dpo_run(self):
        group = self.create_set(200)
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        self.cache(group["id"])
        cached = self.complete_cache()
        self.agent.submit_precache_job.assert_called_once()
        self.assertEqual(len(cached["prompts"]), 200)
        run, = self.post_runs(
            type="batch", group_type="DPO", images_per_prompt=4, seed_mode="random",
            val_prompt_set_id=group["id"], val_cache_id=cached["feature_cache_id"], weights=[0.75],
        )
        self.agent.submit_eval_job.assert_called_once()
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(spec["prompts"], cached["prompts"])
        self.assertEqual((run["total"], len(spec["images"])), (800, 800))
        self.assertEqual(len({i["generated_image_id"] for i in spec["images"]}), 800)
        for slot, image in enumerate(spec["images"]):
            index, ordinal = divmod(slot, 4)
            source = image["params"]["source"]
            self.assertEqual(image["prompt_index"], slot)
            self.assertEqual((source["prompt_index"], source["ordinal"]), (index, ordinal))
            self.assertEqual(source["group_id"], run["group_id"])
            self.assertEqual(source["prompt_item_id"], group["items"][index]["id"])
            self.assertEqual(image["params"]["positive_prompt"], group["items"][index]["prompt_text"])
