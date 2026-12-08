"""Content-addressed, checksum-verified stage artifacts (no pickle loading)."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import errno
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_key(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _payload_hash(value):
    # Returned dictionary order is observable (e.g. event insertion/export order).
    # Recipe keys are canonicalized; successful payloads retain their exact order.
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def versions(*names):
    result = {}
    for name in ("prodock", *names):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "uninstalled"
    return result


def source_identity(directory):
    """Hash maintained Python implementation files once per stage invocation."""
    root = Path(directory)
    return content_key({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.py"))})


class ArtifactCache:
    """Immutable successful stage results; incomplete/corrupt entries are misses.

    Callers hold ``lock(key)`` over lookup, computation and publication, and only
    publish successful results. Files and JSON are validated on every hit. The
    cache is a disposable sidecar and does not change scientific database schemas.
    """

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".locks").mkdir(exist_ok=True)

    @staticmethod
    def _validate_key(key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid cache key")

    @contextmanager
    def lock(self, key):
        self._validate_key(key)
        with (self.root / ".locks" / (key + ".lock")).open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def get(self, key):
        self._validate_key(key)
        folder = self.root / key
        try:
            manifest = json.loads((folder / "manifest.json").read_text())
            if manifest["key"] != key or _payload_hash(manifest["payload"]) != manifest["payload_sha256"]:
                return None
            for name, digest in manifest["files"].items():
                if (Path(name).name != name or name in {".", ".."}) or file_hash(folder / name) != digest:
                    return None
            return manifest["payload"], {n: folder / n for n in manifest["files"]}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, key, payload, files=None):
        self._validate_key(key)
        staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.root))
        try:
            hashes = {}
            for name, source in (files or {}).items():
                if (Path(name).name != name or name in {".", ".."}) or name == "manifest.json":
                    raise ValueError("Cache filenames must be simple basenames")
                shutil.copyfile(source, staging / name)
                hashes[name] = file_hash(staging / name)
            record = {"key": key, "payload": payload, "payload_sha256": _payload_hash(payload), "files": hashes}
            manifest = staging / "manifest.json"
            with manifest.open("w") as stream:
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            target = self.root / key
            # A caller holding the key lock can replace an invalid/incomplete entry.
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".prodock-", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


_RENAME_OPERATION = "renamex_np_RENAME_EXCL" if sys.platform == "darwin" else "renameat2_RENAME_NOREPLACE"
# errno numbers in a saved manifest belong to the system that produced it.
# EINVAL, ENOSYS, ENOTSUP, EOPNOTSUPP (the last two alias on Linux x86-64).
_UNSUPPORTED_RENAME_ERRNOS = {
    "renameat2_RENAME_NOREPLACE": {22, 38, 95},
    "renamex_np_RENAME_EXCL": {22, 78, 45, 102},
}


def publish_directory(staged, destination):
    """Atomically rename a complete directory while preserving any existing destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    source, target = os.fsencode(staged), os.fsencode(destination)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        args = (source, target, 0x4)  # RENAME_EXCL
    else:
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            raise NotImplementedError("Exclusive atomic directory publication requires renameat2")
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        args = (-100, source, -100, target, 1)  # AT_FDCWD, RENAME_NOREPLACE
    rename.restype = ctypes.c_int
    if rename(*args):
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(destination)
        raise OSError(error, os.strerror(error), str(destination))


PUBLICATION_MANIFEST = ".prodock-publication.json"
PUBLICATION_PENDING = ".prodock-publication-pending.json"
PUBLICATION_SCHEMA = "prodock.artifact_publication.v1"


def atomic_copy_exclusive(source, destination):
    """Publish an independent complete file; never replace any destination path."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".prodock-exclusive-", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        expected = file_hash(temporary)
        os.link(temporary, destination, follow_symlinks=False)
        if file_hash(destination) != expected:
            raise ValueError("Published file changed before verification")
        return {
            "path": str(destination.absolute()),
            "sha256": expected,
            "mode": "atomic_exclusive_file",
            "independent_copy": True,
        }
    finally:
        os.unlink(temporary)


def _identity(value):
    return value.st_dev, value.st_ino


def _regular_hash(path):
    """Hash a real regular file without following a substituted leaf symlink."""
    import stat

    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise ValueError("Artifact is not a regular file: " + str(path))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Artifact is not a regular file: " + str(path))
        h = hashlib.sha256()
        while True:
            block = os.read(fd, 1024 * 1024)
            if not block:
                break
            h.update(block)
        after = os.fstat(fd)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("Artifact changed while hashing: " + str(path))
        if _identity(os.lstat(path)) != _identity(before):
            raise ValueError("Artifact path changed while hashing")
        return {"sha256": h.hexdigest(), "size": before.st_size}
    finally:
        os.close(fd)


def _directory_inventory(directory, *, omit_manifest=False):
    import stat

    directory = Path(directory)
    if not stat.S_ISDIR(os.lstat(directory).st_mode):
        raise ValueError("Artifact root must be a real directory")
    files, directories = {}, []

    def walk_error(error):
        raise error

    for current, children, names in os.walk(directory, followlinks=False, onerror=walk_error):
        for name in sorted(children):
            child = Path(current) / name
            if not stat.S_ISDIR(os.lstat(child).st_mode):
                raise ValueError("Artifact directory symlinks are forbidden")
            directories.append(child.relative_to(directory).as_posix())
        for name in sorted(names):
            child = Path(current) / name
            relative = child.relative_to(directory).as_posix()
            if omit_manifest and relative in {PUBLICATION_MANIFEST, PUBLICATION_PENDING}:
                continue
            files[relative] = _regular_hash(child)
    return {"files": dict(sorted(files.items())), "directories": sorted(directories)}


def _publication_inputs(staged, destination):
    """Reject malformed/cross-device requests before interpreting unsupported errno."""
    staged, destination = Path(staged).absolute(), Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_real = staged.resolve(strict=True)
    target_real = destination.parent.resolve(strict=True) / destination.name
    if source_real == target_real or source_real in target_real.parents or target_real in source_real.parents:
        raise ValueError("Publication source and destination must be disjoint")
    inventory = _directory_inventory(staged)
    if {PUBLICATION_MANIFEST, PUBLICATION_PENDING} & (set(inventory["files"]) | set(inventory["directories"])):
        raise ValueError("Staging contains a reserved publication manifest")
    if not inventory["files"]:
        raise ValueError("Cannot publish an empty artifact set")
    if staged.stat().st_dev != destination.parent.stat().st_dev:
        raise OSError(errno.EXDEV, "Publication staging must be on the destination filesystem")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    return staged, destination, inventory


def _publication_record(inventory, mode, fallback=None):
    import uuid

    return {
        "schema": PUBLICATION_SCHEMA,
        "publication_id": uuid.uuid4().hex,
        "mode": mode,
        "atomic_directory_visibility": mode == "atomic_directory",
        "atomic_file_visibility": True,
        "exclusive_destination": True,
        "completion_required": True,
        "crash_durability": "not_asserted",
        "fallback": fallback,
        **inventory,
    }


def _write_publication_manifest(staged, record):
    path = staged / PUBLICATION_MANIFEST
    with path.open("x") as stream:
        stream.write(canonical(record) + "\n")
    return _identity(os.lstat(path))


def _remove_owned_manifest(staged, identity):
    path = staged / PUBLICATION_MANIFEST
    try:
        if _identity(os.lstat(path)) == identity:
            path.unlink()
    except FileNotFoundError:
        pass


def verify_publication(directory, *, expected_manifest_sha256=None):
    """Require a complete, unchanged real-directory artifact set before use.

    The committed mode exposes a reserved directory before completion. A pathname
    or payload file alone is never proof of completion; readers call this method.
    This validates current content, not crash durability or future mutation.
    """
    import stat

    directory = Path(directory).absolute()
    before = os.lstat(directory)
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("Published root is not a real directory")
    manifest = directory / PUBLICATION_MANIFEST
    manifest_info = _regular_hash(manifest)
    if expected_manifest_sha256 is not None and manifest_info["sha256"] != expected_manifest_sha256:
        raise ValueError("Publication completion manifest changed")
    record = json.loads(manifest.read_text())
    if not isinstance(record, dict):
        raise ValueError("Invalid publication manifest object")
    mode = record.get("mode")
    if (
        record.get("schema") != PUBLICATION_SCHEMA
        or mode not in {"atomic_directory", "committed_directory"}
        or record.get("atomic_directory_visibility") is not (mode == "atomic_directory")
        or record.get("atomic_file_visibility") is not True
        or record.get("exclusive_destination") is not True
        or record.get("completion_required") is not True
        or record.get("crash_durability") != "not_asserted"
        or not isinstance(record.get("publication_id"), str)
        or len(record["publication_id"]) != 32
        or any(c not in "0123456789abcdef" for c in record["publication_id"])
    ):
        raise ValueError("Invalid publication completion contract")
    fallback = record.get("fallback")
    if mode == "atomic_directory" and fallback is not None:
        raise ValueError("Atomic publication cannot claim a fallback")
    if fallback is not None and (
        not isinstance(fallback, dict)
        or fallback.get("operation") not in ("renameat2_RENAME_NOREPLACE", "renamex_np_RENAME_EXCL")
        or not (
            (fallback.get("exception_type") == "NotImplementedError" and fallback.get("errno") is None)
            or (
                fallback.get("exception_type") == "OSError"
                and type(fallback.get("errno")) is int
                and fallback["errno"] in _UNSUPPORTED_RENAME_ERRNOS[fallback["operation"]]
            )
        )
    ):
        raise ValueError("Invalid unsupported-operation evidence")
    pending = directory / PUBLICATION_PENDING
    if mode == "committed_directory":
        if _regular_hash(pending) != manifest_info:
            raise ValueError("Pending/completion transaction differs")
    elif os.path.lexists(pending):
        raise ValueError("Unexpected pending marker for atomic publication")
    actual = _directory_inventory(directory, omit_manifest=True)
    if actual != {key: record.get(key) for key in ("files", "directories")} or not actual["files"]:
        raise ValueError("Incomplete, changed or unexpected publication payload")
    if (
        (mode == "committed_directory" and _regular_hash(pending) != manifest_info)
        or _regular_hash(manifest) != manifest_info
        or _identity(os.lstat(directory)) != _identity(before)
    ):
        raise ValueError("Publication changed during verification")
    return {
        key: record[key]
        for key in (
            "schema",
            "publication_id",
            "mode",
            "atomic_directory_visibility",
            "atomic_file_visibility",
            "exclusive_destination",
            "completion_required",
            "crash_durability",
            "fallback",
        )
    } | {
        "manifest": {"path": str(manifest), "sha256": manifest_info["sha256"]},
        "files": record["files"],
        "directories": record["directories"],
    }


def _commit_reserved(staged, destination, inventory, fallback=None):
    """Keep incomplete owned destinations as evidence; never adopt or remove them."""
    record = _publication_record(inventory, "committed_directory", fallback)
    marker_identity = _write_publication_manifest(staged, record)
    marker_hash = _regular_hash(staged / PUBLICATION_MANIFEST)["sha256"]
    descriptors = {}
    committed = False
    try:
        destination.mkdir()  # Atomic reservation, authoritative for all collisions.
        reserved_identity = _identity(os.lstat(destination))
        descriptors[""] = os.open(destination, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        if _identity(os.fstat(descriptors[""])) != reserved_identity:
            raise ValueError("Destination replaced during reservation")
        owned_root = _identity(os.fstat(descriptors[""]))

        def ownership():
            if _identity(os.lstat(destination)) != owned_root or destination.is_symlink():
                raise ValueError("Reserved destination ownership changed")
            for name, fd in descriptors.items():
                if name and (
                    _identity(os.lstat(destination / name)) != _identity(os.fstat(fd))
                    or (destination / name).is_symlink()
                ):
                    raise ValueError("Reserved child directory ownership changed")

        ownership()
        os.link(
            staged / PUBLICATION_MANIFEST, PUBLICATION_PENDING, dst_dir_fd=descriptors[""], follow_symlinks=False
        )
        for name in sorted(inventory["directories"], key=lambda value: (value.count("/"), value)):
            relative = Path(name)
            parent = relative.parent.as_posix()
            parent = "" if parent == "." else parent
            os.mkdir(relative.name, dir_fd=descriptors[parent])
            descriptors[name] = os.open(
                relative.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptors[parent]
            )
        for name, expected in inventory["files"].items():
            ownership()
            if _regular_hash(staged / name) != expected:
                raise ValueError("Staged payload changed before publication")
            relative = Path(name)
            parent = relative.parent.as_posix()
            parent = "" if parent == "." else parent
            os.link(staged / name, relative.name, dst_dir_fd=descriptors[parent], follow_symlinks=False)
        ownership()
        if _directory_inventory(destination, omit_manifest=True) != inventory:
            raise ValueError("Reserved payload changed before completion")
        if _directory_inventory(staged, omit_manifest=True) != inventory:
            raise ValueError("Staged payload changed before completion")
        os.link(
            staged / PUBLICATION_MANIFEST, PUBLICATION_MANIFEST, dst_dir_fd=descriptors[""], follow_symlinks=False
        )
        committed = True
        ownership()
        result = verify_publication(destination, expected_manifest_sha256=marker_hash)
        # Staging is caller-owned and deliberately retained until its context
        # cleanup; payload links survive that cleanup. Do not delete any path
        # after the commit point based on a potentially replaced pathname.
        return result
    finally:
        for fd in descriptors.values():
            os.close(fd)
        if not committed:
            _remove_owned_manifest(staged, marker_identity)


def publish_committed_directory(staged, destination):
    """Reserve a real directory, link complete files, commit a verified receipt last.

    Existing files/directories/symlinks are never replaced. Interrupted copies
    remain uncommitted and cannot be implicitly reused. Staging is retained;
    callers must end its private lifetime after successful publication. Directory
    visibility is not atomic, and no crash-durability guarantee is asserted.
    """
    staged, destination, inventory = _publication_inputs(staged, destination)
    return _commit_reserved(staged, destination, inventory)


def publish_artifact_directory(staged, destination, *, policy="auto"):
    """Publish verified artifacts using strict atomic rename or an explicit commit.

    ``strict`` requires exclusive atomic complete-directory visibility. ``auto``
    first attempts exactly that operation and uses committed-directory semantics
    only when a validated same-filesystem request reports an unsupported primitive.
    Returned metadata always states the actual mode and visibility guarantees.
    """
    if policy not in {"auto", "strict"}:
        raise ValueError("Publication policy must be auto or strict")
    staged, destination, inventory = _publication_inputs(staged, destination)
    marker_identity = _write_publication_manifest(staged, _publication_record(inventory, "atomic_directory"))
    marker_hash = _regular_hash(staged / PUBLICATION_MANIFEST)["sha256"]
    try:
        publish_directory(staged, destination)
    except (OSError, NotImplementedError) as error:
        _remove_owned_manifest(staged, marker_identity)
        unsupported = isinstance(error, NotImplementedError) or getattr(error, "errno", None) in {
            errno.ENOSYS,
            errno.EOPNOTSUPP,
            errno.ENOTSUP,
            errno.EINVAL,
        }
        if policy == "strict" or not unsupported:
            raise
        # Revalidate after the rejected operation. In particular, EINVAL from a
        # malformed, changed, overlapping or cross-filesystem request never gets
        # reinterpreted as permission to use the weaker visibility mode.
        staged, destination, current = _publication_inputs(staged, destination)
        if current != inventory:
            raise ValueError("Staging changed after unsupported atomic publication") from error
        fallback = {
            "operation": _RENAME_OPERATION,
            "exception_type": type(error).__name__,
            "errno": getattr(error, "errno", None),
        }
        return _commit_reserved(staged, destination, inventory, fallback)
    except BaseException:
        _remove_owned_manifest(staged, marker_identity)
        raise
    return verify_publication(destination, expected_manifest_sha256=marker_hash)


def verify_managed_publication(directory, *, expected_manifest_sha256=None):
    """Verify a marked artifact directory, retaining unmarked legacy inputs."""
    directory = Path(directory)
    if expected_manifest_sha256 is not None or any(
        os.path.lexists(directory / name) for name in (PUBLICATION_MANIFEST, PUBLICATION_PENDING)
    ):
        return verify_publication(directory, expected_manifest_sha256=expected_manifest_sha256)
    return None
