"""Errors shared across the service, worker, HTTP and MCP entry points."""


class ServiceError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code

    @classmethod
    def not_found(cls, resource: str) -> "ServiceError":
        return cls(404, f"{resource}不存在")


class ResultDataError(RuntimeError):
    """An invalid extraction index. Internal details may include local paths."""


class MediaExtractionError(RuntimeError):
    def __init__(self, message: str, summary: dict):
        super().__init__(message)
        self.summary = summary


class TaskActionConflict(Exception):
    """The current task state prevents the requested action."""


class TaskDeleteConflict(Exception):
    """A running task or a remaining reference prevents deletion."""


class DeletionConflict(Exception):
    """The selected frames cannot be safely removed."""


class ValPromptSetConflict(Exception):
    """The set changed after the caller read it."""
