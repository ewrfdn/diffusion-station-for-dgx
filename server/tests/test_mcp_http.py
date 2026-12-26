import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from secrets import token_urlsafe
from unittest.mock import patch

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from server.app.config import Settings
from server.app.main import create_app
from server.app.services.train_agent_client import FALLBACK_PLUGINS
from server.tests.test_caption_soft_delete import (
    _create_sample_caption_dir,
    _make_settings,
    _seed_caption_task,
)

BASE_URL = "http://127.0.0.1:8000"
LIST = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}


class McpHttpTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = replace(_make_settings(self.root), mcp_api_key=token_urlsafe(32))
        self.auth = {"Authorization": f"Bearer {self.settings.mcp_api_key}"}
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))

    @asynccontextmanager
    async def start(self, settings):
        self.app = create_app(settings)
        async with self.app.router.lifespan_context(self.app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url=BASE_URL,
                headers={"Accept": "application/json, text/event-stream"},
            ) as self.client:
                yield

    def test_key_config(self):
        env = {"APP_TOKEN": "test", "APP_PASSWORD": "password", "MCP_API_KEY": self.settings.mcp_api_key}
        with patch("server.app.config.dotenv_values", return_value={}), patch.dict("os.environ", env, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.mcp_api_key, self.settings.mcp_api_key)
        self.assertNotIn(settings.mcp_api_key, repr(settings))
        for invalid in (settings.password, settings.token, "contains space", "bad\nkey"):
            with self.assertRaises(ValueError):
                replace(settings, mcp_api_key=invalid)
        for origin in ("https://example.com/mcp", "https://*.example.com", "https://example.com:*"):
            with self.assertRaises(ValueError):
                replace(settings, mcp_public_origin=origin)

    async def test_disabled_by_default(self):
        async with self.start(_make_settings(self.root)):
            response = await self.client.post("/mcp", headers=self.auth, json=LIST)
            self.assertEqual(response.status_code, 404)
            self.assertEqual((await self.client.get("/api/health")).json(), {"status": "ok"})

    async def test_key_isolated_from_web_login_and_required_on_every_request(self):
        async with self.start(self.settings):
            response = await self.client.get("/api/prompt-templates", headers=self.auth)
            self.assertEqual(response.status_code, 401)
            web = {"Authorization": f"Bearer {self.settings.token}"}
            self.assertEqual((await self.client.get("/api/prompt-templates", headers=web)).status_code, 200)
            for headers in (
                {}, web, {"Cookie": f"image_labeling_token={self.settings.token}"},
                {"Authorization": f"Bearer {self.settings.train_agent_token}"},
                {"X-API-Key": "invalid"}, {**self.auth, "X-API-Key": "invalid"},
            ):
                response = await self.client.post("/mcp", headers=headers, json=LIST)
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.headers["www-authenticate"], "Bearer")
            for method in ("GET", "DELETE"):
                self.assertEqual((await self.client.request(method, "/mcp")).status_code, 401)
                self.assertEqual((await self.client.request(method, "/mcp", headers=self.auth)).status_code, 405)
            key = {"X-API-Key": self.settings.mcp_api_key}
            result = await self.client.post("/mcp", headers=key, json=LIST)
            self.assertTrue(result.json()["result"]["tools"])
            self.assertNotIn(self.settings.mcp_api_key, result.text)
            self.assertEqual((await self.client.post("/mcp", json=LIST)).status_code, 401)

    async def test_host_and_origin(self):
        origin = "https://labeling.example.com"
        async with self.start(replace(self.settings, mcp_public_origin="https://Labeling.Example.com:443")):
            for host, source, expected in (
                (BASE_URL, BASE_URL, 200), (origin, origin, 200),
                (BASE_URL, "https://other.example.com", 403), ("https://other.example.com", origin, 421),
            ):
                response = await self.client.post(host + "/mcp", headers={**self.auth, "Origin": source}, json=LIST)
                self.assertEqual(response.status_code, expected)

    async def test_usage_doc_is_authenticated_and_reloaded(self):
        request = {"jsonrpc": "2.0", "method": "tools/call", "id": 1, "params": {"name": "get_usage_doc"}}
        async with self.start(self.settings):
            self.assertEqual((await self.client.post("/mcp", json=request)).status_code, 401)
            self.client.headers.update(self.auth)
            with patch("server.app.mcp_tools.usage.SKILL_DIR", self.root.resolve()):
                missing = (await self.client.post("/mcp", json=request)).json()["result"]
                self.assertTrue(missing["isError"])
                self.assertNotIn(str(self.root), missing["content"][0]["text"])
                for text in ("# 使用说明", "# 更新后的使用说明"):
                    (self.root / "skill.md").write_text(text, encoding="utf-8")
                    result = (await self.client.post("/mcp", json=request)).json()["result"]
                    self.assertEqual(result["content"][0]["text"], text)

    async def test_validation_sets_round_trip_with_workbench(self):
        web = {"Authorization": f"Bearer {self.settings.token}"}
        url = "/api/training/val-prompt-sets"
        async with self.start(self.settings):
            self.client.headers.update(self.auth)
            async with streamable_http_client(BASE_URL + "/mcp", http_client=self.client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    body = {"name": "色彩", "description": "初版", "items": [{"prompt_text": "蓝色的杯子"}]}
                    invalid = await session.call_tool("create_val_prompt_set", {**body, "overwrite": True})
                    self.assertTrue(invalid.isError)
                    created = (await session.call_tool("create_val_prompt_set", body)).structuredContent
                    target = {"set_id": created["id"]}
                    page = (await session.call_tool("list_val_prompt_sets", {"limit": 1})).structuredContent
                    self.assertEqual(page["total"], 1)
                    self.assertEqual(page["items"][0]["id"], created["id"])
                    self.assertNotIn("items", page["items"][0])
                    detail = (await session.call_tool("get_val_prompt_set", target)).structuredContent
                    self.assertEqual(detail["revision"], created["revision"])
                    self.assertEqual(detail["items"], [
                        {"prompt_text": "蓝色的杯子", "label": "", "seed": 42, "use_trigger": False},
                    ])

                    items = [{"prompt_text": "绿色的杯子", "label": "绿", "seed": 0}, *detail["items"]]
                    edit = {**target, "revision": detail["revision"], "items": items}
                    updated = (await session.call_tool("edit_val_prompt_set", edit)).structuredContent
                    self.assertNotEqual(updated["revision"], detail["revision"])
                    self.assertEqual(updated["item_count"], 2)
                    saved, = (await self.client.get(url, headers=web)).json()["items"]
                    self.assertEqual(saved["id"], target["set_id"])
                    self.assertEqual(saved["description"], "初版")
                    self.assertEqual([row["prompt_text"] for row in saved["items"]], ["绿色的杯子", "蓝色的杯子"])
                    self.assertEqual(saved["revision"], updated["revision"])
                    patched = (await session.call_tool("upsert_val_prompt_items", {
                        **target, "revision": saved["revision"],
                        "items": [{"id": saved["items"][1]["id"], "seed": 123}],
                    })).structuredContent
                    self.assertEqual(patched["item_count"], 2)
                    self.assertEqual(patched["item_ids"], [saved["items"][1]["id"]])
                    self.assertEqual((await self.client.get(url, headers=web)).json()["items"][0]["items"][1]["seed"], 123)

                    response = await self.client.put(
                        f"{url}/{created['id']}", headers=web, json={**body, "description": "网页修改"},
                    )
                    self.assertEqual(response.status_code, 200)
                    stale = await session.call_tool("edit_val_prompt_set", {**edit, "revision": updated["revision"]})
                    self.assertTrue(stale.isError)
                    self.assertIn("get_val_prompt_set", stale.content[0].text)
                    current = (await session.call_tool("get_val_prompt_set", target)).structuredContent
                    self.assertEqual(current["description"], "网页修改")
                    self.assertEqual(current["items"], detail["items"])
                    self.assertFalse(self.app.state.training.feature_caches.list())
                    self.assertFalse(self.app.state.training.train_jobs.list())

    async def test_training_resources_cache_progress_and_job_dispatch(self):
        async with self.start(self.settings):
            repo, agent = self.app.state.training, self.app.state.train_agent
            model = self.root / "private-model"
            for part in ("processor", "text_encoder"):
                directory = model / "files" / part
                directory.mkdir(parents=True)
                (directory / "config.json").write_text("{}")
            repo.local_models.create({
                "id": "mdl", "display_name": "H3", "model_profile_id": "minimax_h3_image",
                "bind_mode": "bundle_dir", "source_paths": {}, "mount_dir": str(model),
                "revision_sha256": "abc", "total_bytes": 4,
            })
            repo.trainer_images.create({
                "id": "img", "backend_id": "diffsynth_studio", "image_ref": "private-registry/image",
                "image_digest": "sha256:test", "is_default": True,
            })
            repo.exported_datasets.create({
                "id": "ds", "display_name": "Training", "sample_count": 2, "shard_count": 1,
                "total_bytes": 100, "mount_dir": "private-dataset", "manifest_sha256": "rev", "trigger_word": "ink",
            })
            group = repo.val_prompt_sets.create("Validation", "", [
                {"prompt_text": "private-scene", "use_trigger": True}, {"prompt_text": "private-control"},
            ])
            self.enterContext(patch.object(agent, "get_plugins", return_value=FALLBACK_PLUGINS))
            build = self.enterContext(patch.object(agent, "submit_precache_job", return_value={
                "status": "queued", "run_token": "private-run", "seq": 0,
            }))
            progress = self.enterContext(patch.object(agent, "get_job"))
            train = self.enterContext(patch.object(agent, "submit_train_job"))
            self.client.headers.update(self.auth)
            async with (
                streamable_http_client(BASE_URL + "/mcp", http_client=self.client) as (read, write, _),
                ClientSession(read, write) as session,
            ):
                await session.initialize()

                async def call(name, **params):
                    result = await session.call_tool(name, params)
                    self.assertFalse(result.isError, result.content)
                    for value in ("private-", self.settings.effective_train_agent_token, "callback_token", "mount_dir"):
                        self.assertNotIn(value, str(result))
                    return result.structuredContent

                for kind, key in (("models", "mdl"), ("datasets", "ds"), ("images", "img"),
                                  ("profiles", "minimax_h3_image")):
                    listing = await call("list_training_resources", kind=kind)
                    self.assertEqual(listing["items"][0]["id"], key)
                self.assertEqual((await call("list_training_resources", kind="checkpoints"))["total"], 0)
                for invalid in ({}, {"job_id": "x"}, {"cache_id": "x"}, {"cache_id": "x", "job_id": "y"}):
                    self.assertTrue((await session.call_tool("get_cache_status", invalid)).isError)
                self.assertTrue((await session.call_tool("create_val_prompt_cache", {
                    "model_id": "mdl", "val_prompt_set_id": group["id"], "triger_word": "style",
                })).isError)
                build.assert_not_called()
                val = await call("create_val_prompt_cache", model_id="mdl", val_prompt_set_id=group["id"],
                                 trigger_word="style")
                progress.return_value = {"status": "running", "seq": 1, "processed_count": 1, "total_count": 2}
                status = await call("get_cache_status", job_id=val["job_id"])
                self.assertEqual(status["cache"]["use_trigger_count"], 1)
                self.assertEqual(status["cache"]["trigger_word"], "style")
                self.assertEqual(status["job"]["progress_pct"], 50)
                features = await call("create_train_feature_cache", dataset_id="ds", model_id="mdl",
                                      resolution_profile={"name": "720p_ar"})
                self.assertEqual(build.call_count, 2)
                train.assert_not_called()
                selected = await call("list_feature_caches", val_prompt_set_id=group["id"], model_id="mdl")
                self.assertEqual(selected["total"], 1)
                self.assertEqual(selected["items"][0]["id"], val["cache_id"])
                self.assertEqual(selected["items"][0]["job_id"], val["job_id"])
                self.assertEqual((await call("list_feature_caches", offset=1, limit=1))["total"], 2)
                progress.return_value = {
                    "status": "succeeded", "seq": 1,
                    "cache_result": {"item_count": 2, "total_bytes": 100, "synced_nodes": ["private-node"]},
                }
                status = await call("get_cache_status", cache_id=features["cache_id"])
                self.assertEqual((status["cache"]["status"], status["job"]["status"]), ("ready", "succeeded"))
                self.assertEqual(status["cache"]["trigger_word"], "ink")
                ready = await call("list_feature_caches", cache_type="train_feature", status="ready", dataset_id="ds")
                self.assertEqual(ready["items"][0]["id"], features["cache_id"])
                self.assertEqual(ready["items"][0]["trigger_word"], "ink")
                request = {"display_name": "SFT", "train_cache_id": features["cache_id"], "validation": {"enabled": False}}
                self.assertTrue((await session.call_tool("create_training_job", {
                    "request": {**request, "unknown": True},
                })).isError)
                train.assert_not_called()
                saved = await call("create_training_job", request=request)
                train.assert_called_once()
                self.assertEqual(saved["id"], train.call_args.args[0]["job_id"])
                self.assertEqual((await call("get_training_status", job_id=saved["id"]))["job"]["status"], "queued")

    async def test_caption_score_whitelist_and_workbench_round_trip(self):
        async with self.start(self.settings):
            folder = self.root / "input"
            state = self.app.state
            task_id = _seed_caption_task(
                state.tasks.data, state.captions, folder, _create_sample_caption_dir(folder),
            )
            item = state.captions.list_items(task_id)[0][0]
            target = {"task_id": task_id, "item_id": item.id}
            self.client.headers.update(self.auth)
            async with (
                streamable_http_client(BASE_URL + "/mcp", http_client=self.client) as (read, write, _),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                tools = (await session.list_tools()).tools
                schema = next(t.inputSchema for t in tools if t.name == "edit_caption")
                self.assertEqual(set(schema["required"]), {"task_id", "item_id", "revision"})
                self.assertEqual(set(schema["properties"]), {
                    "task_id", "item_id", "revision", "caption", "total_score", "grade", "reason",
                })
                review = await session.call_tool("review_caption", {**target, "include_image": False})
                score = {"total_score": 89, "grade": "A", "reason": "发束和高光清晰。"}
                args = {**target, "revision": review.structuredContent["revision"], **score}
                for extra in ({"attribute": score}, {"tags": ["新标签"]}, {"decision": "排除"}, {"scores": {}}):
                    rejected = await session.call_tool("edit_caption", {**args, **extra})
                    self.assertTrue(rejected.isError)
                saved = await session.call_tool("edit_caption", args)
                self.assertFalse(saved.isError)
                self.assertNotEqual(saved.structuredContent["revision"], args["revision"])
                self.assertTrue((await session.call_tool("edit_caption", args)).isError)
            response = await self.client.get(
                f"/api/tasks/{task_id}/caption-items/{item.id}",
                headers={"Authorization": f"Bearer {self.settings.token}"},
            )
            response.raise_for_status()
            updated = response.json()
            self.assertEqual(updated["attribute"], score)
            self.assertEqual(updated["caption"], item.caption)
            self.assertEqual(updated["tags"], item.tags)
            self.assertEqual(updated["revision"], item.revision + 1)

    async def test_sdk_handshake_and_tools_share_web_data(self):
        async with self.start(self.settings):
            folder = self.root / "input"
            files = _create_sample_caption_dir(folder)
            files[0][2].unlink(missing_ok=True)
            state = self.app.state
            task_id = _seed_caption_task(state.tasks.data, state.captions, folder, files)
            self.client.headers.update(self.auth)
            async with streamable_http_client(BASE_URL + "/mcp", http_client=self.client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertEqual(init.serverInfo.name, "DiffusionStation")
                    tools = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in tools}, {
                        "get_usage_doc",
                        "list_caption_tasks", "list_caption_items", "review_caption", "edit_caption",
                        "list_training_jobs", "get_training_status", "list_prompt_templates", "create_prompt_template",
                        "list_training_resources", "list_feature_caches", "get_cache_status",
                        "create_val_prompt_cache", "create_train_feature_cache", "create_training_job",
                        "get_prompt_template", "edit_prompt_template",
                        "list_val_prompt_sets", "get_val_prompt_set", "create_val_prompt_set", "edit_val_prompt_set",
                        "upsert_val_prompt_items",
                        "list_lora_evaluations", "list_lora_eval_samples", "review_lora_eval_sample",
                        "batch_edit_lora_eval_samples", "list_dpo_groups", "list_dpo_candidates", "add_dpo_repair",
                    })
                    self.assertEqual({t.name for t in tools if not t.annotations.readOnlyHint}, {
                        "edit_caption", "create_prompt_template", "edit_prompt_template",
                        "create_val_prompt_cache", "create_train_feature_cache", "create_training_job",
                        "create_val_prompt_set", "edit_val_prompt_set", "upsert_val_prompt_items",
                        "batch_edit_lora_eval_samples", "add_dpo_repair",
                    })
                    guide = await session.call_tool("get_usage_doc")
                    expected = Path(__file__).resolve().parents[1] / "skill" / "skill.md"
                    self.assertEqual(guide.content[0].text, expected.read_text(encoding="utf-8"))
                    for tool in tools:
                        self.assertIn(tool.name, guide.content[0].text)
                    explicit = await session.call_tool("get_usage_doc", {"filename": "skill.md"})
                    self.assertEqual(explicit.content, guide.content)
                    for name in ("../README.md", "..\\app\\config.py", "other.md"):
                        invalid = await session.call_tool("get_usage_doc", {"filename": name})
                        self.assertTrue(invalid.isError)

                    jobs = await session.call_tool("list_training_jobs", {})
                    self.assertEqual(jobs.structuredContent, {"items": [], "total": 0})
                    missing = await session.call_tool("get_training_status", {"job_id": "missing"})
                    self.assertTrue(missing.isError)
                    self.assertIn("训练任务不存在", missing.content[0].text)

                    listing = await session.call_tool("list_caption_items", {"task_id": task_id})
                    target = {"task_id": task_id, "item_id": listing.structuredContent["items"][0]["item_id"]}
                    review = await session.call_tool("review_caption", target)
                    self.assertEqual(review.content[1].type, "image")
                    self.assertEqual(review.structuredContent["caption"], files[0][3])
                    change = {**target, "revision": review.structuredContent["revision"], "caption": "审阅后的文字"}
                    edited = await session.call_tool("edit_caption", change)
                    self.assertEqual(edited.structuredContent["caption"], change["caption"])
                    self.assertTrue((await session.call_tool("edit_caption", change)).isError)
                    self.assertEqual(state.captions.get_item(**target).caption, change["caption"])
                    self.assertFalse(files[0][2].exists())
                    filtered = await session.call_tool("list_caption_items", {
                        "task_id": task_id, "min_caption_chars": 1, "max_caption_chars": len(change["caption"]),
                    })
                    self.assertEqual(filtered.structuredContent["total"], 1)
                    self.assertEqual(filtered.structuredContent["items"][0]["item_id"], target["item_id"])

                    current = {**target, "revision": edited.structuredContent["revision"]}
                    for invalid in ({}, {"caption": None}, {"caption": " \t\n"}):
                        self.assertTrue((await session.call_tool("edit_caption", {**current, **invalid})).isError)
                    cleared = await session.call_tool("edit_caption", {**current, "caption": ""})
                    self.assertFalse(cleared.isError)
                    reread = await session.call_tool("review_caption", {**target, "include_image": False})
                    self.assertEqual(reread.structuredContent["caption"], "")
                    self.assertEqual(reread.structuredContent["revision"], cleared.structuredContent["revision"])
                    self.assertTrue((await session.call_tool("edit_caption", {**current, "caption": "stale"})).isError)
                    refilled = await session.call_tool("edit_caption", {
                        **target, "revision": cleared.structuredContent["revision"], "caption": "补标",
                    })
                    self.assertEqual(refilled.structuredContent["caption"], "补标")

                    template = {"name": "  构图  ", "content": "  保留原文\n", "role": "user", "description": "光线"}
                    for invalid in ({"role": "other"}, {"content": " "}, {"name": " "}, {"overwrite": True}):
                        error = await session.call_tool("create_prompt_template", {**template, **invalid})
                        self.assertTrue(error.isError)
                    created = await session.call_tool("create_prompt_template", template)
                    self.assertEqual(created.structuredContent["name"], "构图")
                    dup = await session.call_tool("create_prompt_template", template)
                    self.assertTrue(dup.isError)
                    self.assertIn("同名", dup.content[0].text)
                    page = await session.call_tool("list_prompt_templates", {"limit": 1})
                    self.assertEqual(page.structuredContent["total"], 1)
                    self.assertNotIn("content", page.structuredContent["items"][0])
                    ref = {"template_id": created.structuredContent["id"]}
                    original = await session.call_tool("get_prompt_template", ref)
                    self.assertEqual(original.structuredContent["content"], template["content"])
                    update = {**ref, "revision": original.structuredContent["revision"], "content": "新版提示词"}
                    changed = await session.call_tool("edit_prompt_template", update)
                    self.assertFalse(changed.isError)
                    self.assertTrue((await session.call_tool("edit_prompt_template", update)).isError)
                    with patch.object(state.prompts, "list_summaries", side_effect=OSError("private path")):
                        with self.assertLogs("server.app.mcp_tools.server", level="ERROR"):
                            error = await session.call_tool("list_prompt_templates", {})
                    self.assertTrue(error.isError)
                    self.assertNotIn("private path", error.content[0].text)
            response = await self.client.get("/api/prompt-templates", headers={
                "Authorization": f"Bearer {self.settings.token}",
            })
            saved, = response.json()
            self.assertEqual(saved["id"], created.structuredContent["id"])
            self.assertEqual(saved["content"], update["content"])
            self.assertEqual(saved["role"], "user")
