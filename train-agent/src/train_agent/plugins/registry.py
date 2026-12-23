from __future__ import annotations

from pathlib import Path
from typing import Any

from .backend_base import TrainerBackend
from .backends.diffsynth_studio import DiffSynthStudioBackend
from .model_schema import ModelProfile


class PluginRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelProfile] = {}
        self._backends: dict[str, TrainerBackend] = {}

    def register_model(self, profile: ModelProfile) -> None:
        if profile.id in self._models:
            raise ValueError(f"Duplicate model_profile_id: {profile.id}")
        for backend_id in profile.compatible_backends:
            backend = self._backends.get(backend_id)
            if backend is None or profile.id not in backend.implemented_profiles:
                raise ValueError(f"No registered implementation for {backend_id}/{profile.id}")
        self._models[profile.id] = profile

    def register_backend(self, backend: TrainerBackend) -> None:
        if backend.id in self._backends:
            raise ValueError(f"Duplicate backend_id: {backend.id}")
        self._backends[backend.id] = backend

    def get_model(self, model_profile_id: str) -> ModelProfile:
        if model_profile_id not in self._models:
            raise KeyError(f"Unknown model_profile_id: {model_profile_id}")
        return self._models[model_profile_id]

    def get_backend(self, backend_id: str) -> TrainerBackend:
        if backend_id not in self._backends:
            raise KeyError(f"Unknown backend_id: {backend_id}")
        return self._backends[backend_id]

    def list_models(self) -> list[ModelProfile]:
        return list(self._models.values())

    def list_backends(self) -> list[TrainerBackend]:
        return list(self._backends.values())

    def discover_models_dir(self, directory: Path) -> None:
        if not directory.is_dir():
            return
        for toml_file in sorted(directory.glob("*.toml")):
            self.register_model(ModelProfile.from_toml(toml_file))

    def to_discovery_payload(self) -> dict[str, Any]:
        return {
            "models": [m.to_discovery_dict() for m in self.list_models()],
            "backends": [b.to_discovery_dict() for b in self.list_backends()],
        }

    @classmethod
    def default(cls, extra_models_dir: Path | None = None) -> PluginRegistry:
        registry = cls()
        registry.register_backend(DiffSynthStudioBackend())
        builtin_models_dir = Path(__file__).resolve().parent / "models"
        registry.discover_models_dir(builtin_models_dir)
        if extra_models_dir is not None:
            registry.discover_models_dir(extra_models_dir)
        return registry
