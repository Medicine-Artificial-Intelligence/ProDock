"""Shared instrumentation, not shared scientific expected-answer logic."""

from pathlib import Path
import hashlib
import json
import os
import datetime

R = Path(os.environ["PRODOCK_REVIEW_DATA"]).resolve() / "inspection"
A = R.parent / "egfr"
P = A


def read(p):
    return json.loads(Path(p).read_text())


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def filesizes(p):
    out = []
    for f in [Path(p), Path(str(p) + "-wal"), Path(str(p) + "-shm")]:
        if f.exists():
            s = f.stat()
            out.append({"name": f.name, "logical": s.st_size, "allocated": s.st_blocks * 512})
    return {
        "files": out,
        "logical": sum(f["logical"] for f in out),
        "allocated": sum(f["allocated"] for f in out),
    }
