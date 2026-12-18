"""SQLite connection lifecycle shared by the Peewee models and services."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from peewee import Model, PeeweeException, SqliteDatabase


class BaseModel(Model):
    @staticmethod
    @contextmanager
    def connection(path: Path, *, timeout: int = 10) -> Iterator[SqliteDatabase]:
        # Pass this database to queries and schema managers explicitly. A global
        # model binding would mix concurrent app instances using different files.
        db = SqliteDatabase(str(path), timeout=timeout, pragmas={"foreign_keys": 1})
        try:
            with db.connection_context():
                db.connection().row_factory = sqlite3.Row
                yield db
        except PeeweeException as error:
            # Callers distinguish UNIQUE and FOREIGN KEY failures by SQLite code.
            if isinstance(getattr(error, "orig", None), sqlite3.Error):
                raise error.orig from error
            raise


@contextmanager
def sqlite_connection(path: Path, *, timeout: int = 10) -> Iterator[sqlite3.Connection]:
    """Preserve sqlite3's implicit write transactions for raw SQL."""
    with BaseModel.connection(path, timeout=timeout) as db:
        connection = db.connection()
        connection.isolation_level = ""
        yield connection


class DatabaseService:
    """Share one database path and timeout across related table operations."""

    timeout = 10

    def __init__(self, db_path: Path):
        self.db_path = db_path

    def _database(self):
        return BaseModel.connection(self.db_path, timeout=self.timeout)

    def _connect(self):
        return sqlite_connection(self.db_path, timeout=self.timeout)
