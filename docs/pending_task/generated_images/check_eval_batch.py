"""Run from the repository root with python -m docs.pending_task.generated_images.check_eval_batch."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from server.app.schemas.evaluations import ReviewRequest
from server.app.schemas.generation import GenerationResult
from server.app.services import (
    generated_images,
    generation_rounds,
    lora_eval_runs,
    lora_eval_samples,
)
from server.app.services.generation import commit_result, purge_unreferenced
from server.app.services.training import TrainingService

SEED = 2**63 - 1
OLD = "eval_20261219_00000001"
BATCH = "eval_20261219_00000002"


class BatchCheck(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = TrainingService(self.root / "tasks.sqlite3")
        self.repo.initialize()
        self.db = self.enterContext(self.repo._connect())
        self.assertEqual(self.db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        self.db.executescript("""
            INSERT INTO local_models VALUES ('m','model','h3','bundle_dir','{}','model','rev',1,'now','now');
            INSERT INTO val_prompt_sets VALUES ('s','set','','now','now');
            INSERT INTO lora_assets (id,name,base_model_id,model_profile_id,rank,alpha,file_path,file_size_bytes,
                                     sha256,status,created_at,updated_at)
                VALUES ('a','asset','m','h3',32,16,'weights',1,printf('%064d',1),'active','now','now');
        """)
        prompts = [{"index": i, "label": "", "text": f"scene{i}", "seed": SEED - i} for i in range(2)]
        self.db.execute("""INSERT INTO feature_caches (id,cache_type,cache_key,val_prompt_set_id,prompts_snapshot_json,
                        model_id,backend_id,text_encoder_precision,item_count,mount_dir,status,created_at,updated_at)
                        VALUES ('vc2_test','val_prompt','key','s',?,'m','h3','bf16',2,'cache','ready','now','now')""",
                        (json.dumps(prompts),))
        for p in prompts:
            key = str(p["index"]) * 64
            self.db.execute("""INSERT INTO val_prompt_embeddings (encoding_key,prompt_text,encoder_config_json,
                            first_prompt_json,status,file_sha256,file_bytes,created_at,updated_at)
                            VALUES (?,?,'{}',?,'ready',?,1,'now','now')""",
                            (key, p["text"], json.dumps({**p, "set_id": "s"}), key))
            self.db.execute("INSERT INTO val_prompt_cache_items VALUES ('vc2_test',?,?,'',?)",
                            (p["index"], key, p["seed"]))
        # Exercise the legacy insert contract, which omits the new type column.
        self.insert_run(OLD)
        for i in range(2):
            self.db.execute("""INSERT INTO lora_eval_samples (id,run_id,encoding_key,prompt_index,prompt_text,seed)
                            VALUES (?,?,?,?,?,?)""", (f"{OLD}_p{i}", OLD, str(i) * 64, i, f"scene{i}", SEED - i))
        generated_images.link_evaluation(self.db, OLD)
        generation_rounds.plan_evaluation(self.db, OLD, 0)
        self.db.commit()

    def tearDown(self):
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def insert_run(self, run, k=None, *, purpose="batch"):
        runtime = {"model_id": "m", "val_cache_id": "vc2_test"}
        if k is not None:
            runtime["images_per_prompt"] = k
            runtime["seed_mode"] = "random"
        column, value = ("", "") if k is None else (",type", ",?")
        self.db.execute(f"""INSERT INTO lora_eval_runs (id,lora_asset_id,asset_snapshot_json,lora_sha256,
                          val_prompt_set_id,set_name,prompts_sha256,val_cache_id,lora_weight,width,height,
                          inference_steps,cfg_scale,runtime_json,created_at{column})
                          VALUES (?,'a',?,printf('%064d',1),'s','set',printf('%064d',2),'vc2_test',
                          1,256,256,6,1,?,'now'{value})""",
                        (run, '{"id":"a","name":"asset","version":"v1","base_model_id":"m"}',
                         json.dumps(runtime), *((purpose,) if k is not None else ())))

    def batch(self, k=2):
        self.insert_run(BATCH, k)
        self.group(BATCH, "g0", k)

    def group_params(self, run, k):
        row = self.db.execute("""SELECT id,type,lora_asset_id,lora_sha256,val_prompt_set_id,val_cache_id,set_name,
                              prompts_sha256,lora_weight,width,height,inference_steps,cfg_scale,asset_snapshot_json,runtime_json
                              FROM lora_eval_runs WHERE id=?""", (run,)).fetchone()
        snapshot = dict(row)
        for field in ("asset_snapshot", "runtime"):
            snapshot[field] = json.loads(snapshot.pop(field + "_json"))
        request = {"type": "batch", "group_type": "DPO", "images_per_prompt": k, "seed_mode": "random", "lora_asset_id": "a",
                   "val_prompt_set_id": "s", "val_cache_id": "vc2_test", "weights": [1],
                   "width": 256, "height": 256, "inference_steps": 6, "cfg_scale": 1}
        prompts = [{"prompt_item_id": f"p{i}", "index": i, "label": "", "text": f"scene{i}",
                    "encoding_key": str(i) * 64, "cache_seed": str(SEED - i),
                    "seeds": [str(SEED - i - j) for j in range(k)]} for i in range(2)]
        return {"version": 1, "request": request, "run": snapshot, "prompts": prompts}

    def group(self, run, group_id, k, *, count=None, params=None):
        params = self.group_params(run, k) if params is None else params
        self.db.execute("""INSERT INTO preference_groups (id,run_id,group_type,item_count,val_prompt_set_id,
                            params_json,created_at) VALUES (?,?,'DPO',?,'s',?,'now')""",
                        (group_id, run, 2 * k if count is None else count, json.dumps(params)))

    def plan(self, i, j, **changes):
        gid = f"gi_{i * 100 + j:032x}"
        source = {"run_id": BATCH, "group_id": "g0", "prompt_item_id": f"p{i}",
                  "candidate_id": f"c{i}{j}", "ordinal": j, "prompt_index": i}
        params = {"version": 1, "positive_prompt": f"scene{i}", "negative_prompt": None,
                  "seed": str(SEED - i - j), "cache_seed": str(SEED - i), "width": 256, "height": 256,
                  "steps": 6, "cfg_scale": 1, "lora_weight": 1, "sampler": None, "scheduler": None,
                  "runtime": {"lora_sha256": f"{1:064d}"}, "source": source, **changes}
        self.db.execute("""INSERT INTO generated_images (id,origin,status,model_id,prompt_cache_id,encoding_key,
                        created_at,params_json) VALUES (?,'preference_candidate','pending','m','vc2_test',?,'now',?)""",
                        (gid, str(i) * 64, json.dumps(params)))
        return gid

    def plan_all(self, k=2):
        self.batch(k)
        return [self.plan(i, j) for i in range(2) for j in range(k)]

    def finish(self, gid):
        path = f"generated/{gid}/image.png"
        (self.root / path).parent.mkdir(parents=True)
        Image.new("RGB", (256, 256), (int(gid[-2:], 16), 0, 0)).save(self.root / path)
        data = (self.root / path).read_bytes()
        changed = self.db.execute("""UPDATE generated_images SET status='succeeded',file_state='available',
            file_relpath=?,file_width=256,file_height=256,file_sha256=?,file_size_bytes=? WHERE id=? AND status='pending'""",
                                  (path, hashlib.sha256(data).hexdigest(), len(data), gid))
        self.assertEqual(changed.rowcount, 1)

    def annotate(self, rev, decision="pair", *, prompt="p0", chosen="c00", rejected="c01", scores=None, role="decision"):
        data = {"version": 1, "decision": decision}
        if decision == "pair":
            data.update(chosen_id=chosen, rejected_id=rejected)
        if scores is not None:
            data["scores"] = scores
        self.db.execute("""INSERT INTO preference_annotations
                        (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,rubric_version,
                         validate_json,created_at) VALUES (?,'g0',?,?,?,?,?,?,'reviewer','v1',?,'now')""",
                        (f"a-{prompt}-{rev}", prompt, f"req-{prompt}-{rev}", rev, "rewards" if scores is not None else "pairwise", role,
                         "model" if scores is not None else "human", json.dumps(data)))

    def test_existing_evaluation_still_accepts_real_results(self):
        run = self.db.execute("SELECT type FROM lora_eval_runs WHERE id=?", (OLD,)).fetchone()
        self.assertEqual(run[0], "evaluation")
        plan = generation_rounds.evaluation_plan(self.repo, OLD, 0)
        token = f"{OLD}:r0"
        for item in reversed(plan["images"]):
            slot, gid = item["prompt_index"], item["generated_image_id"]
            path = self.root / "generation/incoming" / plan["round_id"] / gid / "image.png"
            path.parent.mkdir(parents=True)
            Image.new("RGB", (256, 256), (slot, 0, 0)).save(path)
            result = GenerationResult(job_id=OLD, run_token=token, round_id=plan["round_id"], generated_image_id=gid,
                                      retry_count=0, prompt_index=slot, status="succeeded", width=256, height=256,
                                      file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), file_size_bytes=path.stat().st_size)
            commit_result(self.repo, self.root, result)
        lora_eval_runs.apply_state(self.repo, OLD, {"run_token": token, "round_id": plan["round_id"], "status": "succeeded"})
        review = ReviewRequest(verdict="pass", review_note="clear")
        row, = lora_eval_samples.review_many(self.repo, [(OLD + "_p0", review)])
        self.assertEqual((row["verdict"], row["review_note"], row["seed_text"]), ("pass", "clear", str(SEED)))
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_groups").fetchone()[0], 0)

    def test_one_group_per_batch_run_only(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_run(BATCH, 1)
        ordinary = "eval_20261219_00000003"
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_run(ordinary, 2, purpose="evaluation")
        self.insert_run(ordinary)
        with self.assertRaises(sqlite3.IntegrityError):
            self.group(ordinary, "ordinary", 2)
        self.insert_run(BATCH, 2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.group(BATCH, "wrong-count", 2, count=3)
        self.group(BATCH, "g0", 2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.group(BATCH, "duplicate", 2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE lora_eval_runs SET type='evaluation' WHERE id=?", (BATCH,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("""INSERT INTO lora_eval_samples(id,run_id,prompt_index,encoding_key,prompt_text,seed)
                            VALUES ('wrong',?,0,?,'scene0',?)""", (BATCH, "0" * 64, SEED))
        rows = self.db.execute("SELECT id,run_id,item_count FROM preference_groups")
        self.assertEqual([tuple(row) for row in rows], [("g0", BATCH, 4)])

    def test_four_seeds_per_prompt_without_duplicate_samples(self):
        image_ids = self.plan_all(4)
        rows = self.db.execute("SELECT id,run_id,item_count FROM preference_groups")
        self.assertEqual([tuple(row) for row in rows], [("g0", BATCH, 8)])
        counts = self.db.execute("""SELECT group_id,prompt_item_id,images_per_prompt,linked_count,available_count
                                  FROM preference_group_progress ORDER BY prompt_item_id""")
        self.assertEqual([tuple(r) for r in counts], [("g0", "p0", 4, 4, 0), ("g0", "p1", 4, 4, 0)])
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_eval_samples WHERE run_id=?", (BATCH,)).fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_samples").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM preference_candidates").fetchone()[0], 8)
        self.assertEqual(self.db.execute("SELECT count(*) FROM generated_images WHERE origin='preference_candidate'").fetchone()[0], 8)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "batch candidate cannot become train sample"):
            self.db.execute("""INSERT INTO lora_samples(id,generated_image_id,job_id,step,prompt_index,prompt_text,
                seed,steps,cfg_scale,width,height,image_path,created_at)
                VALUES ('wrong',?,'job',1,0,'scene0',1,6,1,256,256,'bad.png','now')""", (image_ids[0],))
        rows = self.db.execute("""SELECT c.prompt_item_id,c.ordinal,g.params_json FROM preference_candidates c
            JOIN generated_images g ON g.id=c.generated_image_id ORDER BY c.prompt_item_id,c.ordinal""")
        for prompt, j, raw in rows:
            params = json.loads(raw)
            i = params["source"]["prompt_index"]
            self.assertEqual((params["source"]["group_id"], prompt), ("g0", f"p{i}"))
            self.assertEqual((params["seed"], params["cache_seed"]), (str(SEED - i - j), str(SEED - i)))
            self.assertEqual(params["source"]["candidate_id"], f"c{i}{j}")

    def test_frozen_run_and_prompt_snapshot(self):
        self.insert_run(BATCH, 2)
        self.db.commit()
        for section, key, value in (
            ("request", "images_per_prompt", 3),
            ("request", "group_type", "other"),
            ("request", "seed_mode", "fixed"),
            ("request", "val_prompt_set_id", "other"),
            ("run", "runtime", {"images_per_prompt": 2, "seed_mode": "random"}),
            ("run", "asset_snapshot", {"id": "a"}),
            ("run", "lora_weight", 0.25),
            ("prompt", "prompt_item_id", "p1"),
            ("prompt", "index", 1),
            ("prompt", "text", "wrong"),
            ("prompt", "encoding_key", "f" * 64),
            ("prompt", "cache_seed", SEED),
            ("prompt", "seeds", [str(SEED)] * 2),
            ("prompt", "seeds", [str(SEED), str(2**63)]),
        ):
            params = self.group_params(BATCH, 2)
            target = params["prompts"][0] if section == "prompt" else params[section]
            target[key] = value
            with self.subTest(section=section, key=key), self.assertRaises(sqlite3.IntegrityError):
                self.group(BATCH, "g0", 2, params=params)
            self.db.rollback()  # Keep a bad snapshot from masking the remaining cases.
        self.group(BATCH, "g0", 2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE preference_groups SET params_json=json_set(params_json,'$.run.width',512)")
        self.assertEqual(self.db.execute("SELECT count(*) FROM val_prompt_items").fetchone()[0], 0)
        rows = self.db.execute("""SELECT prompt_item_id,prompt_text,cache_seed FROM preference_group_prompts
                                  WHERE group_id='g0' ORDER BY prompt_index""")
        self.assertEqual([tuple(row) for row in rows], [("p0", "scene0", str(SEED)), ("p1", "scene1", str(SEED - 1))])

    def test_dispatch_checks_membership_and_reads_status_from_run(self):
        self.batch(4)
        start = """INSERT INTO generation_rounds(id,eval_run_id,run_token,request_id,request_sha256,action,created_at)
                   VALUES ('round1',?,?, 'request1',?,'generate','now')"""
        args = (BATCH, BATCH + ":r0", "d" * 64)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "incomplete batch plan"):
            self.db.execute(start, args)
        gids = [self.plan(i, j) for i in range(2) for j in range(4)]
        self.db.execute(start, args)
        dispatch = """INSERT INTO generation_round_items(round_id,generated_image_id,retry_count,prompt_index)
                      VALUES ('round1',?,0,?)"""
        with self.assertRaisesRegex(sqlite3.IntegrityError, "dispatch owner or position mismatch"):
            self.db.execute(dispatch, (gids[5], 1))
        self.db.executemany(dispatch, [(gid, slot) for slot, gid in enumerate(gids)])
        self.db.execute("UPDATE lora_eval_runs SET status='running',stage='generating' WHERE id=?", (BATCH,))
        self.finish(gids[5])
        row = self.db.execute("""SELECT r.id,r.status,sum(q.linked_count),sum(q.available_count)
            FROM lora_eval_runs r JOIN preference_group_progress q ON q.run_id=r.id
            WHERE r.id=? GROUP BY r.id""", (BATCH,)).fetchone()
        self.assertEqual(tuple(row), (BATCH, "running", 8, 1))
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_eval_samples WHERE run_id=?", (BATCH,)).fetchone()[0], 0)

    def test_immutable_membership(self):
        self.batch()
        gid = self.plan(0, 0)
        for change in ({"seed": str(SEED)}, {"seed": "11"}, {"positive_prompt": "wrong"}, {"cache_seed": "1"}, {"lora_weight": 0.5}):
            with self.subTest(change=change), self.assertRaises(sqlite3.IntegrityError):
                self.plan(0, 1, **change)
        self.plan(0, 1)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO preference_candidates VALUES ('new','g0','p1',0,?)", (gid,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE preference_candidates SET prompt_item_id='p1' WHERE id='c00'")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE lora_eval_samples SET generated_image_id=? WHERE id=?", (gid, OLD + "_p0"))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("""INSERT INTO preference_candidates SELECT 'old','g0','p1',0,generated_image_id
                            FROM lora_eval_samples WHERE prompt_index=0""")

    def test_failed_creation_rolls_back(self):
        with self.assertRaises(sqlite3.IntegrityError), self.db:
            self.batch()
            self.plan(0, 0)
            self.plan(0, 1, seed=str(SEED))
        self.assertIsNone(self.db.execute("SELECT id FROM lora_eval_runs WHERE id=?", (BATCH,)).fetchone())
        self.assertEqual(self.db.execute("SELECT count(*) FROM generated_images").fetchone()[0], 2)

    def test_failure_retries_same_image(self):
        first, failed, *_ = self.plan_all()
        self.finish(first)
        self.db.execute("UPDATE generated_images SET status='failed' WHERE id=?", (failed,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.annotate(1)
        self.db.execute("UPDATE generated_images SET status='pending',retry_count=retry_count+1 WHERE id=?", (failed,))
        self.finish(failed)
        self.annotate(1)
        row = self.db.execute("""SELECT c.group_id,c.id,g.retry_count FROM preference_candidates c
                               JOIN generated_images g ON g.id=c.generated_image_id WHERE g.id=?""", (failed,)).fetchone()
        self.assertEqual(tuple(row), ("g0", "c01", 1))

    def test_group_reviews(self):
        for gid in self.plan_all():
            self.finish(gid)
        for bad in ("c00", "c10", OLD + "_p0"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.annotate(1, rejected=bad)
        self.annotate(1)
        self.annotate(1, prompt="p1", chosen="c11", rejected="c10")
        with self.assertRaises(sqlite3.IntegrityError):
            self.annotate(2, chosen="c10", rejected="c11")  # Both belong to the other prompt.
        self.annotate(2, chosen="c01", rejected="c00", role="vote")
        self.annotate(3, "withdrawn")
        current = self.db.execute("""SELECT prompt_item_id,revision FROM preference_current_decisions
                                   WHERE kind='pairwise' ORDER BY prompt_item_id""")
        self.assertEqual([tuple(row) for row in current], [("p0", 3), ("p1", 1)])
        for sql in ("UPDATE preference_annotations SET actor_ref='changed'", "DELETE FROM preference_annotations"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.db.execute(sql)

    def test_unavailable_archive_disables_review(self):
        images = self.plan_all()
        for gid in images:
            self.finish(gid)
        self.db.execute("UPDATE generated_images SET file_state='missing' WHERE id=?", (images[0],))
        with self.assertRaises(sqlite3.IntegrityError):
            self.annotate(1)

    def test_rewards(self):
        for gid in self.plan_all():
            self.finish(gid)
        a, b = {"candidate_id": "c00", "reward": 0}, {"candidate_id": "c01", "reward": -0.5}
        for scores in ([a], [a, a], [a, {"candidate_id": "c01"}], [a, dict(b, reward=True)], [a, dict(b, candidate_id="c11")]):
            with self.assertRaises(sqlite3.IntegrityError):
                self.annotate(1, "scored", scores=scores)
        self.annotate(1, "scored", scores=[a, b])
        self.assertEqual(self.db.execute("SELECT json_extract(validate_json,'$.scores[0].reward') "
                                         "FROM preference_current_decisions").fetchone()[0], 0)

    def test_run_delete_and_gc(self):
        images = self.plan_all()
        delete = "DELETE FROM lora_eval_runs WHERE id=?"
        for gid in images:
            self.finish(gid)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(delete, (BATCH,))  # All images finished, but the task is active.
        self.annotate(1)
        self.db.execute("UPDATE lora_eval_runs SET status='succeeded' WHERE id=?", (BATCH,))
        self.db.commit()
        purge_unreferenced(self.repo, self.root, images)
        for table in ("preference_candidates", "preference_groups"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.db.execute(f"DELETE FROM {table}")
        self.db.execute(delete, (BATCH,))
        self.db.rollback()
        for table, count in (("preference_groups", 1), ("preference_candidates", 4), ("preference_annotations", 1)):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], count)
        self.assertTrue(all((self.root / "generated" / gid / "image.png").is_file() for gid in images))
        lora_eval_runs.delete_run(self.repo, BATCH, group_id="g0")
        purge_unreferenced(self.repo, self.root, images)
        for table in ("preference_annotations", "preference_candidates", "preference_groups"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_eval_samples").fetchone()[0], 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM generated_images WHERE file_state='purged'").fetchone()[0], 4)

    def test_still_pending_after_parent_cancel(self):
        images = self.plan_all()
        self.db.execute("UPDATE lora_eval_runs SET status='cancelled' WHERE id=?", (BATCH,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM lora_eval_runs WHERE id=?", (BATCH,))
        self.db.execute("UPDATE generated_images SET status='cancelled' WHERE origin='preference_candidate'")
        self.db.execute("DELETE FROM lora_eval_runs WHERE id=?", (BATCH,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE generated_images SET status='pending',retry_count=1 WHERE id=?", (images[0],))


if __name__ == "__main__":
    unittest.main()
