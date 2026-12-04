"""Publish one complete report per destination, with recovery on the next run."""
from contextlib import closing, contextmanager
from pathlib import Path
import shutil
import sqlite3


@contextmanager
def report_directory(destination: Path):
    parent = destination.parent
    staging = parent / f".{destination.name}.tmp"
    backup = parent / f".{destination.name}.old"
    lock = parent / f".{destination.name}.lock.sqlite"
    # An OS-backed SQLite lock is automatically released if the writer dies.
    with closing(sqlite3.connect(lock, timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorname", "") in {"SQLITE_BUSY", "SQLITE_LOCKED"} or "locked" in str(exc):
                raise RuntimeError(f"Another evaluation is writing {destination}") from exc
            raise
        if backup.exists():
            if destination.exists():
                shutil.rmtree(backup)
            else:
                backup.rename(destination)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        try:
            yield staging
            if destination.exists():
                destination.rename(backup)
            try:
                staging.rename(destination)
            except OSError:
                if backup.exists():
                    backup.rename(destination)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
