"""Shared cross-process advisory file lock for the memory worker."""

import errno
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(path: Path, deadline: float | None = None):
    def wait_for_lock():
        remaining = 0.05 if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Database guard deadline expired")
        time.sleep(min(0.05 if deadline is None else 0.005, remaining))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    wait_for_lock()
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            if deadline is None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        wait_for_lock()
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    try:
        with file_lock(Path(sys.argv[1]), deadline=time.monotonic()):
            sys.stdout.buffer.write(b"1")
            sys.stdout.buffer.flush()
            sys.stdin.buffer.read(1)
    except TimeoutError:
        sys.exit(1)
