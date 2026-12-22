import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from threading import Lock
from time import time

from ..migrations import initialize_schema
from ..models import AUTH_MODELS, LoginLimit
from ..models.base_model import DatabaseService
from ..utils.errors import ServiceError

FAILURES_PER_LOCK = 3
LOCK_SECONDS = (5 * 60, 30 * 60, 5 * 3600, 24 * 3600)
RESET_AFTER_SECONDS = 24 * 3600


@dataclass(frozen=True)
class LoginResult:
    authenticated: bool
    retry_after: int = 0


class LoginLimitService(DatabaseService):
    def __init__(self, db_path: Path):
        super().__init__(db_path)
        self._verifying = Lock()

    def initialize(self) -> None:
        initialize_schema(self.db_path, AUTH_MODELS)

    def verify(self, account_id: str, check_password: Callable[[], bool]) -> LoginResult:
        # worker_lock permits one app per database. Serialize the entire check
        # here so rejected requests never need the task database's write lock.
        if not self._verifying.acquire(blocking=False):
            return LoginResult(False, retry_after=1)
        try:
            with self._database() as db:
                account = LoginLimit.account_id == account_id
                record = LoginLimit.select().where(account).first(db)
                now = time()
                if record and record.locked_until > now:
                    return LoginResult(False, retry_after=ceil(record.locked_until - now))

                if check_password():
                    if record:
                        LoginLimit.delete().where(account).execute(db)
                    return LoginResult(True)

                with db.atomic("IMMEDIATE"):
                    now = time()
                    failures = record.failures + 1 if record and record.expires_at > now else 1
                    rounds, remainder = divmod(failures, FAILURES_PER_LOCK)
                    delay = 0 if remainder else LOCK_SECONDS[min(rounds, len(LOCK_SECONDS)) - 1]
                    LoginLimit.delete().where(LoginLimit.expires_at <= now).execute(db)
                    LoginLimit.replace(
                        account_id=account_id,
                        failures=failures,
                        locked_until=now + delay,
                        expires_at=now + delay + RESET_AFTER_SECONDS,
                    ).execute(db)
                return LoginResult(False, retry_after=delay)
        except sqlite3.Error:
            raise ServiceError(503, "登录服务暂不可用，请稍后再试") from None
        finally:
            self._verifying.release()
