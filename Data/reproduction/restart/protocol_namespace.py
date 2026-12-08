"""Runner-level protocol isolation; does not change ProDock's database schema."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def protocol_id(identity):
    return hashlib.sha256(canonical(identity)).hexdigest()


@contextmanager
def namespace(path, identity):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Namespace may not be a symlink")
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = path / "protocol.json"
        expected = {"protocol_id": protocol_id(identity), "identity": identity}
        if manifest.exists():
            if manifest.is_symlink() or json.loads(manifest.read_text()) != expected:
                raise ValueError("Protocol mismatch: select a new namespace; existing data unchanged")
        else:
            if any(p.name != ".writer.lock" for p in path.iterdir()):
                raise ValueError("Refusing an existing directory without a protocol manifest")
            with manifest.open("x") as f:
                f.write(json.dumps(expected, indent=2) + "\n")
                f.flush()
                import os

                os.fsync(f.fileno())
        yield path / "poses.sqlite"
