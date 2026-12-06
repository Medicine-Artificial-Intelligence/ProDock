"""Opt-in fresh database construction on a caller-selected scratch filesystem."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import stat
import tempfile
from typing import Callable, Iterator


_BLOCK = 1024 * 1024


@contextmanager
def staged_database_path(destination: Path, scratch: Path) -> Iterator[Path]:
    """Build, close, copy, verify and publish without overwriting a destination.

    The caller must close every SQLite connection before exiting. Existing
    databases are deliberately unsupported: moving a live database or replacing
    one with concurrent readers would have different transaction semantics.
    Publication uses a same-filesystem hard link with exclusive destination
    creation. An unsupported filesystem raises instead of silently overwriting.
    """
    destination = Path(destination)
    scratch = Path(scratch).expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Fresh database destination already exists: {destination}")
    if not scratch.is_dir():
        raise NotADirectoryError(f"Database scratch directory does not exist: {scratch}")
    staged = None
    with tempfile.TemporaryDirectory(prefix="prodock-import-", dir=scratch) as directory:
        source = Path(directory) / "prodock.db"
        yield source
        wal = Path(str(source) + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise RuntimeError("Scratch database still has uncheckpointed WAL data")
        expected = hashlib.sha256()
        try:
            with tempfile.NamedTemporaryFile(mode="w+b", prefix=f".{destination.name}.import-",
                                             dir=destination.parent, delete=False) as output:
                staged = Path(output.name)
                # Set metadata before data writes: on network filesystems a
                # later chmod can force dirty-page flushing/invalidation.
                os.fchmod(output.fileno(), stat.S_IMODE(source.stat().st_mode))
                with source.open("rb") as input_file:
                    while block := input_file.read(_BLOCK):
                        output.write(block)
                        expected.update(block)
                output.flush()
                output.seek(0)
                actual = hashlib.sha256()
                while block := output.read(_BLOCK):
                    actual.update(block)
                if actual.digest() != expected.digest():
                    raise OSError("Scratch database copy failed SHA-256 verification")
                # Verify through the still-open destination handle, then wait
                # for filesystem completion before making it publicly visible.
                os.fsync(output.fileno())
            # Unlike replace()/rename(), link() cannot overwrite a database
            # created by another process while this import was running.
            os.link(staged, destination)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)


def build_fresh_database(destination: Path, scratch: Path, build: Callable[[Path], None]) -> None:
    """Callback form of staged_database_path, for internally owned imports."""
    with staged_database_path(destination, scratch) as path:
        build(path)
