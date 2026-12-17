"""SQLite database connection, transaction management, and secret sanitization."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "api_key",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "credential",
)

# Non-secret LLM token count and limit configuration fields
_SAFE_TOKEN_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "total_prompt_tokens",
        "total_completion_tokens",
        "max_tokens",
        "openrouter_max_tokens",
    }
)


class StorageError(RuntimeError):
    """Base exception for database, persistence, and repository errors."""


class DuplicateRecordError(StorageError):
    """Raised when inserting a record whose unique ID or name already exists."""


class RecordNotFoundError(StorageError):
    """Raised when a requested run, experiment, or report does not exist."""


class IncompatibleComparisonError(StorageError):
    """Raised when attempting to compare incompatible run types (e.g. eval vs safety)."""


class ReportPathError(StorageError):
    """Raised when a report export target path is invalid or refuses overwrite."""


def sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strip or mask any sensitive credential keys before persisting metadata."""
    if not metadata:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        lowered = str(key).lower()
        if lowered not in _SAFE_TOKEN_COUNT_KEYS and any(
            frag in lowered for frag in _SENSITIVE_KEY_FRAGMENTS
        ):
            cleaned[str(key)] = "[REDACTED]"
        elif isinstance(value, Mapping):
            cleaned[str(key)] = sanitize_metadata(value)
        else:
            cleaned[str(key)] = value
    return cleaned


class SQLiteDatabase:
    """Lightweight SQLite connection and transaction manager."""

    def __init__(self, db_path: str | Path = Path("data/eval_runs.sqlite3")) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with Row factory and foreign-key enforcement."""
        if str(self.db_path) != ":memory:":
            if self.db_path.exists() and self.db_path.is_dir():
                raise StorageError(f"Database path points to a directory: {self.db_path}")
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to connect to SQLite database {self.db_path}: {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection inside an atomic transaction."""
        conn = self.connect()
        try:
            conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            raise DuplicateRecordError(f"Database integrity error: {exc}") from exc
        except StorageError:
            conn.rollback()
            raise
        except Exception as exc:
            conn.rollback()
            raise StorageError(f"Database transaction rolled back: {exc}") from exc
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only-intent SQLite connection that always closes cleanly."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()
