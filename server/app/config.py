import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data"
DEFAULT_DEDUP_HAMMING_THRESHOLD = 3
DEFAULT_MAX_RUNNING = 1
MAX_WORKER_CONCURRENCY = 8


def project_path(value: str) -> Path:
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def read_roots(value: str) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(
        project_path(path.strip()) for path in value.split(os.pathsep) if path.strip()
    ))


@dataclass(frozen=True)
class TomlConfig:
    dedup_hamming_threshold: int = DEFAULT_DEDUP_HAMMING_THRESHOLD
    video_extract_max_running: int = DEFAULT_MAX_RUNNING
    image_caption_max_running: int = DEFAULT_MAX_RUNNING
    ffmpeg_max_parallel: int = DEFAULT_MAX_RUNNING


def _read_worker_limit(section: dict, key: str, path: Path) -> int:
    value = section.get(key, DEFAULT_MAX_RUNNING)
    if type(value) is not int or not 1 <= value <= MAX_WORKER_CONCURRENCY:
        raise ValueError(f"workers.{key} in {path} must be an integer between 1 and {MAX_WORKER_CONCURRENCY}")
    return value


def read_toml_config(config_override: str | None) -> TomlConfig:
    path = project_path(config_override or "config.toml")
    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
    except FileNotFoundError as error:
        if not config_override:
            return TomlConfig()
        raise ValueError(f"APP_CONFIG_PATH does not exist: {path}") from error
    except OSError as error:
        raise ValueError(f"Cannot read TOML configuration {path}: {error}") from error
    except ValueError as error:
        raise ValueError(f"Cannot parse TOML configuration {path}: {error}") from error

    dedup = config.get("deduplication", {})
    if not isinstance(dedup, dict):
        raise ValueError(f"[deduplication] in {path} must be a TOML table")
    threshold = dedup.get("hamming_threshold", DEFAULT_DEDUP_HAMMING_THRESHOLD)
    if type(threshold) is not int or not 0 <= threshold <= 64:
        raise ValueError(f"deduplication.hamming_threshold in {path} must be an integer between 0 and 64")

    workers = config.get("workers", {})
    if not isinstance(workers, dict):
        raise ValueError(f"[workers] in {path} must be a TOML table")
    video_extract_max = _read_worker_limit(workers, "video_extract_max_running", path)
    image_caption_max = _read_worker_limit(workers, "image_caption_max_running", path)

    return TomlConfig(
        dedup_hamming_threshold=threshold,
        video_extract_max_running=video_extract_max,
        image_caption_max_running=image_caption_max,
        ffmpeg_max_parallel=_read_worker_limit(workers, "ffmpeg_max_parallel", path),
    )


def read_dedup_hamming_threshold(config_override: str | None) -> int:
    return read_toml_config(config_override).dedup_hamming_threshold


@dataclass(frozen=True)
class Settings:
    password: str
    token: str
    input_roots: tuple[Path, ...]
    output_roots: tuple[Path, ...]
    db_path: Path
    scan_interval_seconds: float
    ffmpeg: str | None = None
    cookie_secure: bool = False
    dedup_hamming_threshold: int = DEFAULT_DEDUP_HAMMING_THRESHOLD
    video_extract_max_running: int = DEFAULT_MAX_RUNNING
    image_caption_max_running: int = DEFAULT_MAX_RUNNING
    train_agent_url: str = "http://127.0.0.1:9100"
    train_agent_token: str = ""
    train_callback_base_url: str = "http://127.0.0.1:8000"
    train_model_root: Path = PROJECT_ROOT / "data" / "srv" / "model"
    train_data_root: Path = PROJECT_ROOT / "data" / "srv" / "train-data"
    train_work_root: Path = PROJECT_ROOT / "data" / "srv" / "train-work"
    lora_assets_root: Path = PROJECT_ROOT / "data" / "srv" / "lora-assets"
    comfyui_loras_dir: Path | None = None
    ffmpeg_max_parallel: int = DEFAULT_MAX_RUNNING

    @property
    def references_dir(self) -> Path:
        return self.db_path.parent / "references"

    @property
    def effective_train_agent_token(self) -> str:
        return self.train_agent_token or self.token

    @classmethod
    def from_env(cls) -> "Settings":
        values = {**dotenv_values(PROJECT_ROOT / ".env", interpolate=False), **os.environ}
        password = values.get("APP_PASSWORD")
        token = values.get("APP_TOKEN")
        if not password or not token:
            raise ValueError("Set APP_PASSWORD and APP_TOKEN in .env or the process environment")
        if not re.fullmatch(r"[A-Za-z0-9_.~-]+", token):
            raise ValueError("APP_TOKEN must contain only URL-safe token characters")

        try:
            interval = float(values.get("APP_SCAN_INTERVAL_SECONDS") or "3")
        except ValueError as error:
            raise ValueError("APP_SCAN_INTERVAL_SECONDS must be a finite number of at least 1") from error
        if not math.isfinite(interval) or interval < 1:
            raise ValueError("APP_SCAN_INTERVAL_SECONDS must be a finite number of at least 1")

        cookie_secure = (values.get("APP_COOKIE_SECURE") or "false").lower()
        if cookie_secure not in {"true", "false", "1", "0"}:
            raise ValueError("APP_COOKIE_SECURE must be true or false")

        ffmpeg = values.get("APP_FFMPEG") or None
        if ffmpeg and any(separator in ffmpeg for separator in ("/", "\\")):
            ffmpeg = str(project_path(ffmpeg))

        input_shortcuts = values.get("APP_INPUT_ROOTS")
        output_config = values.get("APP_OUTPUT_ROOTS")
        output_roots = read_roots(output_config) if output_config else (DEFAULT_OUTPUT_ROOT.resolve(),)
        if not output_roots:
            raise ValueError("APP_OUTPUT_ROOTS must contain at least one directory")

        toml_cfg = read_toml_config(values.get("APP_CONFIG_PATH"))
        comfyui_loras_raw = (values.get("COMFYUI_LORAS_DIR") or "").strip()

        return cls(
            password=password,
            token=token,
            input_roots=read_roots(input_shortcuts if input_shortcuts is not None else "./data/input"),
            output_roots=output_roots,
            db_path=project_path(values.get("APP_DB_PATH") or "./data/tasks.sqlite3"),
            scan_interval_seconds=interval,
            ffmpeg=ffmpeg,
            cookie_secure=cookie_secure in {"true", "1"},
            dedup_hamming_threshold=toml_cfg.dedup_hamming_threshold,
            video_extract_max_running=toml_cfg.video_extract_max_running,
            image_caption_max_running=toml_cfg.image_caption_max_running,
            ffmpeg_max_parallel=toml_cfg.ffmpeg_max_parallel,
            train_agent_url=(values.get("TRAIN_AGENT_URL") or "http://127.0.0.1:9100").rstrip("/"),
            train_agent_token=(values.get("TRAIN_AGENT_TOKEN") or "").strip(),
            train_callback_base_url=(values.get("TRAIN_CALLBACK_BASE_URL") or "http://127.0.0.1:8000").rstrip("/"),
            train_model_root=project_path(values.get("TRAIN_MODEL_ROOT") or "./data/srv/model"),
            train_data_root=project_path(values.get("TRAIN_DATA_ROOT") or "./data/srv/train-data"),
            train_work_root=project_path(values.get("TRAIN_WORK_ROOT") or "./data/srv/train-work"),
            lora_assets_root=project_path(values.get("LORA_ASSETS_ROOT") or "./data/srv/lora-assets"),
            comfyui_loras_dir=project_path(comfyui_loras_raw) if comfyui_loras_raw else None,
        )
