"""Base class for table services that share training transactions and resource locks."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .training import TrainingService


class TrainingTableService:
    def __init__(self, training: TrainingService):
        self.training = training
