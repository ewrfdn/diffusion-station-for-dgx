from __future__ import annotations

from typing import Any

import httpx

from ..config import Settings
from ..utils.errors import ServiceError

FALLBACK_PLUGINS: dict[str, Any] = {
    "models": [
        {
            "id": "minimax_h3_image",
            "display_name": "MiniMax H3-Image (33.1B)",
            "family": "minimax_h3",
            "compatible_backends": ["diffsynth_studio"],
            "resolution_presets": [
                {
                    "name": "720p_ar",
                    "label": "720p 动态长宽比 (16:9 -> 1280x704, 880 Token, 2.3x 速)",
                    "mode": "max_pixels",
                    "max_pixels": 921600,
                    "align_multiple": 32,
                },
                {
                    "name": "1080p_ar",
                    "label": "1080p 动态长宽比 (16:9 -> 1920x1056, 1980 Token, 细节精修)",
                    "mode": "max_pixels",
                    "max_pixels": 2073600,
                    "align_multiple": 32,
                },
                {
                    "name": "2k_ar",
                    "label": "2K 动态长宽比 (16:9 -> 2560x1440, 3600 Token, 高清精修)",
                    "mode": "max_pixels",
                    "max_pixels": 3686400,
                    "align_multiple": 32,
                },
                {
                    "name": "4k_ar",
                    "label": "4K 动态长宽比 (16:9 -> 3840x2144, 8040 Token, 4K 多尺度·仅 B=1)",
                    "mode": "max_pixels",
                    "max_pixels": 8294400,
                    "align_multiple": 32,
                },
            ],
            "defaults": {
                "lora_rank": 64,
                "lora_alpha": 32.0,
                "learning_rate": 4e-5,
                "timestep_weighting": "pdd_balanced",
                "target_modules": ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"],
                "forbidden_modules": ["adaln_proj"],
                "validation_steps": 6,
                "validation_cfg": 1.0,
                "validation_width": 1920,
                "validation_height": 1088,
                "min_available_gb": 105.0,
            },
            "capabilities": {
                "tasks": ["precache_train", "precache_val", "train_dit", "evaluation", "batch"],
                "objectives": ["sft", "flow_dpo"],
                "timestep_weightings": ["pdd_balanced", "uniform", "bell", "detail_focus"],
                "model_precisions": ["bf16", "fp8"],
                "text_encoder_precisions": ["bf16", "fp8", "int8"],
                "micro_batch_sizes": [1, 2],
                "resolution_multiple": 32,
                "training_adapter": True,
                "parallel_generation": True,
                "parallel_steps": [6],
                "cfg_scale": [1.0],
                "custom_target_modules": True,
                "encoding_version": "minimax_h3_prompt_v2",
                "checkpoint_format": "diffsynth_h3_v1",
            },
            "comfyui_lora_format": {
                "key_prefix": "diffusion_model.",
                "strip_prefixes": ["pipe.dit.", "transformer.", "base_model.model.", "dit."],
                "down_suffix": "lora_down.weight",
                "up_suffix": "lora_up.weight",
                "alpha_suffix": "alpha",
                "write_alpha_tensors": True,
            },
        }
    ],
    "backends": [
        {
            "id": "diffsynth_studio",
            "display_name": "DiffSynth-Studio (双机 DDP / 独立特征缓存)",
            "capabilities": {
                "supports_multi_node": True,
                "supports_sharded_precache": True,
                "supports_mid_train_validation": True,
                "supports_webdataset_tar": False,
                "distributed_launcher": "accelerate",
            },
            "default_docker_image": "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64",
            "options_schema": {
                "type": "object",
                "properties": {
                    "micro_batch_size": {"type": "integer", "enum": [1], "default": 1},
                    "gradient_accumulation_steps": {"type": "integer", "minimum": 1, "maximum": 256},
                },
            },
        }
    ],
}


class TrainAgentClient:
    """HTTP/1.1 JSON client calling Master train-agent over Link A (127.0.0.1:9100)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.effective_train_agent_token}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        url = f"{self.settings.train_agent_url}{path}"
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                resp = client.request(method, url, json=body, params=params, headers=self._headers())
        except httpx.HTTPError as exc:
            raise ServiceError(503, f"无法连接 Master Train Agent（{self.settings.train_agent_url}）：{exc}") from exc

        if resp.status_code >= 400:
            detail = ""
            try:
                message = resp.json().get("detail")
                if isinstance(message, list) and resp.status_code == 422:
                    # FastAPI includes the original input, possibly an entire job spec with a token and host paths.
                    detail = "，".join(
                        f"{'.'.join(map(str, item.get('loc', [])))} {item.get('msg', '')}".strip()
                        for item in message if isinstance(item, dict)
                    )
                else:
                    detail = str(message or resp.text)
            except ValueError:
                detail = resp.text
            raise ServiceError(resp.status_code, detail or f"Train Agent 返回错误（HTTP {resp.status_code}）")
        return resp.json()

    def get_cluster_status(self) -> dict[str, Any]:
        try:
            data = self._request("GET", "/api/v1/cluster/status", timeout=5.0)
            return {"agent_online": True, **data}
        except ServiceError as exc:
            return {
                "agent_online": False,
                "error": str(exc),
                "master_node_id": "spark-0",
                "active_job": None,
                "nodes": [],
            }

    def get_plugins(self) -> dict[str, Any]:
        try:
            data = self._request("GET", "/api/v1/plugins", timeout=5.0)
            return {"source": "train-agent", **data}
        except ServiceError:
            return {"source": "fallback", **FALLBACK_PLUGINS}

    def check_precache_image(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/images/check-precache", body=spec)

    def check_generation_image(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/images/check-generation", body=spec)

    def submit_precache_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/precache-jobs", body=spec, timeout=30.0)

    def submit_eval_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/eval-jobs", body=spec, timeout=30.0)

    def pause_precache_job(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/precache-jobs/{job_id}/pause")

    def resume_precache_job(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/precache-jobs/{job_id}/resume", timeout=30.0)

    def get_batch_sizes(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/training/batch-sizes", body=spec)

    def submit_train_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/train-jobs", body=spec, timeout=30.0)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/jobs/{job_id}", timeout=10.0)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/jobs/{job_id}/cancel", timeout=30.0)

    def resume_job(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Versioned resumes may verify multi-GB snapshots and all training shards synchronously.
        verified = "expected_resume_step" in payload or "weights_fallback_checkpoint_sha256" in payload
        return self._request("POST", f"/api/v1/jobs/{job_id}/resume", body=payload, timeout=300.0 if verified else 30.0)

    def delete_cache(
        self,
        cache_id: str,
        cache_type: str = "train_feature",
        target_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"cache_type": cache_type}
        if target_nodes:
            params["target_nodes"] = ",".join(target_nodes)
        return self._request("DELETE", f"/api/v1/caches/{cache_id}", params=params, timeout=120.0)

    def delete_job(
        self,
        job_id: str,
        target_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if target_nodes:
            params["target_nodes"] = ",".join(target_nodes)
        return self._request("DELETE", f"/api/v1/jobs/{job_id}", params=params, timeout=120.0)

    def verify_images(self, images: list[dict[str, Any]]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/images/verify", body={"images": images}, timeout=100)

    def registry_gc(self, action: str, body: dict[str, str]) -> dict[str, Any]:
        if action not in ("preview", "collect"):
            raise ValueError("Unknown registry operation")
        return self._request("POST", "/api/v1/images/gc/" + action, body=body, timeout=230)

    def delete_image(
        self,
        *,
        image_ref: str,
        image_digest: str = "",
        delete_from_registry: bool = True,
        run_gc: bool = True,
        target_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/images/delete",
            body={
                "image_ref": image_ref,
                "image_digest": image_digest,
                "delete_from_registry": delete_from_registry,
                "run_gc": run_gc,
                "target_nodes": list(target_nodes or []),
            },
            timeout=240.0,
        )
