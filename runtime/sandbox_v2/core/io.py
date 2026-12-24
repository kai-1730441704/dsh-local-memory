"""Durable sandbox writes and shared cross-process advisory locking."""
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from file_lock import file_lock as _file_lock


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def norm_source_path(path):
    return (path or "").replace("\\", "/").strip().removeprefix("./")


def companion_path(path, name):
    prefix = "" if path.name == "mem.sqlite" else path.name + "."
    return path.parent / (prefix + name)


def sync_directory(path):
    if os.name == "nt":
        return
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def atomic_write_bytes(path, data, *, before_replace=None):
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=directory, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    pending = Path(temporary.name)
    try:
        with temporary as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if before_replace is not None:
            before_replace()
        pending.replace(path)
        sync_directory(directory)
    finally:
        pending.unlink(missing_ok=True)
