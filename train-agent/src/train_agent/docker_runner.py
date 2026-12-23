from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import (
    ContainerLaunchSpec,
    ContainerStatus,
    ExitClassification,
    TrainingImageInfo,
)
from .registry import parse_image_ref

logger = logging.getLogger("train_agent.docker")


def classify_container_exit(
    *,
    state: str,
    exit_code: int | None,
    oom_killed: bool,
    stop_requested: bool,
    stop_reason: str | None,
) -> ExitClassification:
    """Strict 4-tier container exit attribution (P0-5: never classify ExitCode 137 solely as cancelled).

    Precedence:
      1. ExitCode == 0 -> succeeded
      2. OOMKilled == true OR ExitCode == 42 -> oom_killed (overrides 137 from --memory 116g cgroup kill!)
      3. stop_requested == true AND ExitCode in (137, 143) -> cancelled (user_cancel) or underlying stop_reason
      4. Any other non-zero exit (including 137/143 without stop_requested) -> container_killed_externally / train_error
    """
    if state in ("created", "running"):
        return "running"
    if exit_code == 0:
        return "succeeded"
    if oom_killed or exit_code == 42:
        return "oom_killed"
    if stop_requested and exit_code in (137, 143):
        if stop_reason in ("peer_failed", "heartbeat_timeout", "lease_expired", "stall_timeout"):
            return stop_reason  # type: ignore[return-value]
        return "cancelled"
    if exit_code in (137, 143):
        return "container_killed_externally"
    return "train_error"


@dataclass
class _TrackedContainer:
    container_id: str
    container_name: str
    run_token: str
    stop_requested: bool = False
    stop_reason: str | None = None
    log_thread: threading.Thread | None = None


class DockerRunner:
    """Manages short-lived compute containers on the physical host via host Docker CLI."""

    def __init__(self, docker_bin: str | None = None) -> None:
        self._docker_bin = docker_bin or shutil.which("docker") or "docker"
        self._lock = threading.Lock()
        self._tracked: dict[str, _TrackedContainer] = {}

    def _run_cmd(self, args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self._docker_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def build_docker_run_cmd(self, spec: ContainerLaunchSpec, run_token: str) -> list[str]:
        mem_gb = round(spec.memory_limit_gb)
        cmd = [
            "run",
            "-d",
            "--name",
            spec.container_name,
            "--label",
            "train_agent.managed=true",
            "--label",
            f"train_agent.run_token={run_token}",
            "--memory",
            f"{mem_gb}g",
            "--memory-swap",
            f"{mem_gb}g",
            "--ulimit",
            "memlock=-1",
            "--ulimit",
            "stack=67108864",
        ]
        if spec.use_gpus:
            cmd.extend(["--gpus", "all"])
        if spec.use_host_network:
            cmd.extend(["--network", "host"])
        if spec.use_host_ipc:
            cmd.extend(["--ipc", "host"])
        if spec.pass_infiniband and Path("/dev/infiniband").exists():
            cmd.extend(["--device", "/dev/infiniband:/dev/infiniband"])
        for key, value in sorted(spec.env.items()):
            cmd.extend(["-e", f"{key}={value}"])
        for volume in spec.volumes:
            cmd.extend(["-v", volume])
        if spec.entrypoint:
            cmd.extend(["--entrypoint", spec.entrypoint])
        if re.fullmatch(r"sha256:[a-f0-9]{64}", spec.image_ref):
            # A verified local ID must never become a registry lookup if the image was removed.
            cmd.append("--pull=never")
        cmd.append(spec.image_ref)
        cmd.extend(spec.command)
        return cmd

    def _stream_logs_to_file(self, container_id: str, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("a", encoding="utf-8") as out:
                proc = subprocess.Popen(
                    [self._docker_bin, "logs", "-f", container_id],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
                proc.wait()
        except OSError as exc:
            logger.warning("Failed streaming logs for container %s: %s", container_id, exc)

    def _materialize_staged_files(self, spec: ContainerLaunchSpec) -> None:
        for raw_dir in spec.ensure_dirs:
            Path(raw_dir).mkdir(parents=True, exist_ok=True)
        for raw_path, content in spec.staged_files.items():
            target = Path(raw_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            try:
                tmp.chmod(0o644)
            except OSError:
                pass
            tmp.replace(target)

    def start(self, spec: ContainerLaunchSpec, run_token: str) -> str:
        self._materialize_staged_files(spec)
        # Remove any stale container with identical name first
        self._run_cmd(["rm", "-f", spec.container_name], timeout=15)
        cmd = self.build_docker_run_cmd(spec, run_token)
        proc = self._run_cmd(cmd, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"docker run failed ({proc.returncode}): {proc.stderr.strip()}")
        container_id = proc.stdout.strip().splitlines()[0].strip()

        tracked = _TrackedContainer(
            container_id=container_id,
            container_name=spec.container_name,
            run_token=run_token,
        )
        if spec.log_file:
            thread = threading.Thread(
                target=self._stream_logs_to_file,
                args=(container_id, Path(spec.log_file)),
                daemon=True,
                name=f"docker-logs-{spec.container_name}",
            )
            thread.start()
            tracked.log_thread = thread

        with self._lock:
            self._tracked[container_id] = tracked
        return container_id

    def inspect_status(self, container_id: str, tail_lines: int = 80) -> ContainerStatus:
        with self._lock:
            tracked = self._tracked.get(container_id)
        proc = self._run_cmd(["inspect", container_id], timeout=15)
        if proc.returncode != 0:
            return ContainerStatus(
                container_id=container_id,
                container_name=tracked.container_name if tracked else container_id,
                run_token=tracked.run_token if tracked else "",
                state="missing",
                exit_code=None,
                oom_killed=False,
                stop_requested=tracked.stop_requested if tracked else False,
                stop_reason=tracked.stop_reason if tracked else None,
                classification="container_killed_externally",
            )
        info_list: list[dict[str, Any]] = json.loads(proc.stdout)
        info = info_list[0]
        state_obj = info.get("State", {})
        labels = info.get("Config", {}).get("Labels") or {}
        run_token = tracked.run_token if tracked else str(labels.get("train_agent.run_token", ""))
        name = str(info.get("Name", "")).lstrip("/")
        raw_status = str(state_obj.get("Status", "exited"))
        if raw_status == "running":
            mapped_state = "running"
        elif raw_status == "created":
            mapped_state = "created"
        else:
            mapped_state = "exited"

        exit_code = int(state_obj.get("ExitCode", 0)) if mapped_state == "exited" else None
        oom_killed = bool(state_obj.get("OOMKilled", False))
        stop_requested = tracked.stop_requested if tracked else False
        stop_reason = tracked.stop_reason if tracked else None

        classification = classify_container_exit(
            state=mapped_state,
            exit_code=exit_code,
            oom_killed=oom_killed,
            stop_requested=stop_requested,
            stop_reason=stop_reason,
        )

        logs_proc = self._run_cmd(["logs", "--tail", str(tail_lines), container_id], timeout=10)
        tail_logs = (logs_proc.stdout + logs_proc.stderr)[-8192:] if logs_proc.returncode == 0 else ""

        return ContainerStatus(
            container_id=container_id,
            container_name=name,
            run_token=run_token,
            state=mapped_state,
            exit_code=exit_code,
            oom_killed=oom_killed,
            stop_requested=stop_requested,
            stop_reason=stop_reason,
            classification=classification,
            tail_logs=tail_logs,
        )

    def stop(self, container_id: str, *, timeout_sec: int = 15, reason: str = "user_cancel", remove: bool = True) -> ContainerStatus:
        with self._lock:
            tracked = self._tracked.get(container_id)
            if tracked is not None:
                tracked.stop_requested = True
                tracked.stop_reason = reason
        self._run_cmd(["stop", "-t", str(timeout_sec), container_id], timeout=timeout_sec + 15)
        status = self.inspect_status(container_id)
        if remove:
            self._run_cmd(["rm", "-f", container_id], timeout=15)
        return status

    def pull_image(self, image_ref: str) -> tuple[bool, str]:
        proc = self._run_cmd(["pull", image_ref], timeout=1800)
        if proc.returncode != 0:
            return False, proc.stderr.strip() or proc.stdout.strip()
        return True, proc.stdout.strip()

    def inspect_training_image(self, image_ref: str, *, timeout: int = 3) -> TrainingImageInfo | None:
        """Read the digest, immutable ID and label together, without pulling or running the image."""
        try:
            result = self._run_cmd(["image", "inspect", "--", image_ref], timeout=timeout)
            if result.returncode:
                return None
            (info,) = json.loads(result.stdout)
            repo_digests = info.get("RepoDigests") or []
            image_id = info["Id"]
            digest = image_id
            if repo_digests:
                # Docker can report several repositories for the same image ID.
                host, repo, _ = parse_image_ref(image_ref)
                prefix = (f"{host}/" if host else "") + repo + "@"
                match = next((s for s in repo_digests if s.startswith(prefix)), repo_digests[0])
                digest = match.partition("@")[2]
            labels = (info.get("Config") or {}).get("Labels") or {}
            return TrainingImageInfo(
                image_id=image_id, image_digest=digest,
                h3_micro_batch_sizes=labels.get("org.diffusionstation.h3.micro_batch_sizes"),
                qwen_image_21_micro_batch_sizes=labels.get("org.diffusionstation.qwen_image_21.micro_batch_sizes"),
                h3_flow_dpo=labels.get("org.diffusionstation.h3.flow_dpo"),
                model_profiles=labels.get("org.diffusionstation.model_profiles"),
                profile_tasks={
                    name.removeprefix("org.diffusionstation.profile."): value
                    for name, value in labels.items() if name.startswith("org.diffusionstation.profile.")
                },
            )
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError):
            return None

    def supports_generation(self, image_ref: str) -> bool:
        result = self._run_cmd(["image", "inspect", "--format",
                                '{{ index .Config.Labels "org.diffusionstation.generation" }}', image_ref])
        return result.returncode == 0 and result.stdout.strip() == "1"

    def remove_image(self, image_ref: str, expected_digest: str = "") -> tuple[bool, bool, str]:
        """Remove a local Docker image tag without forcing removal of in-use containers.

        Returns `(ok, existed, detail)`.
        """
        inspect_proc = self._run_cmd(["image", "inspect", "--", image_ref], timeout=15)
        if inspect_proc.returncode != 0:
            if "no such image" not in inspect_proc.stderr.lower() and "no such object" not in inspect_proc.stderr.lower():
                return False, False, "无法检查本地镜像，已保留登记"
            return True, False, "not present locally"
        if expected_digest:
            # The NUC may have been offline for a while. Recheck before untagging.
            (image,) = json.loads(inspect_proc.stdout)
            repo = image_ref.rsplit(":", 1)[0]
            if (image_ref not in (image.get("RepoTags") or [])
                    or f"{repo}@{expected_digest}" not in (image.get("RepoDigests") or [])):
                return False, True, "本地镜像标签或摘要已变化，未清理该节点"
        proc = self._run_cmd(["rmi", "--", image_ref], timeout=120)
        if proc.returncode != 0:
            return False, True, (proc.stderr.strip() or proc.stdout.strip())
        return True, True, proc.stdout.strip()

    def run_registry_gc(self, container_name: str = "train-registry") -> tuple[bool, str]:
        """Run Docker Registry v2 garbage collection inside the local registry container."""
        check = self._run_cmd(["inspect", "-f", "{{.State.Running}}", container_name], timeout=10)
        if check.returncode != 0 or check.stdout.strip().lower() != "true":
            return False, f"registry container {container_name} is not running"
        proc = self._run_cmd(
            ["exec", container_name, "registry", "garbage-collect", "--delete-untagged", "/etc/docker/registry/config.yml"],
            timeout=180,
        )
        if proc.returncode != 0:
            return False, (proc.stderr.strip() or proc.stdout.strip())[-500:]
        return True, (proc.stdout.strip() or proc.stderr.strip())[-500:]

    def cleanup_zombies(self, active_run_tokens: set[str], target_run_token: str | None = None) -> list[str]:
        proc = self._run_cmd(
            ["ps", "-a", "--filter", "label=train_agent.managed=true", "--format", "{{.ID}}|{{.Label \"train_agent.run_token\"}}"],
            timeout=15,
        )
        if proc.returncode != 0:
            return []
        removed: list[str] = []
        for line in proc.stdout.splitlines():
            cid, _, token = line.strip().partition("|")
            if not cid:
                continue
            should_remove = (target_run_token is not None and token == target_run_token) or (
                target_run_token is None and token not in active_run_tokens
            )
            if should_remove:
                self._run_cmd(["rm", "-f", cid], timeout=15)
                removed.append(cid)
        return removed
