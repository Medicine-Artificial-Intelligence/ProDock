"""Run-local executable identity for bounded scoring and cache publication."""
from pathlib import Path

from prodock.reuse import file_hash


class ExecutableIdentity:
    """Hash bytes at entry/exit; reject filesystem changes between operations.

    This object never survives a public scoring call. Fast checks include the
    resolved path and inode/size/mtime/ctime, so replacing an executable or
    retargeting a symlink cannot reuse the initial digest. Full end verification
    remains mandatory before returning a successful public result.
    """

    def __init__(self, executable):
        self.path = Path(executable).absolute()
        self.signature = self._signature()
        self.sha256 = file_hash(self.path)
        self.validate()

    def _signature(self):
        resolved = self.path.resolve(strict=True)
        stat = resolved.stat()
        link = self.path.lstat()
        return (str(resolved), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns, link.st_dev, link.st_ino,
                link.st_size, link.st_mtime_ns, link.st_ctime_ns)

    @staticmethod
    def _changed():
        from .gnina_rescore import RescoringError
        return RescoringError("GNINA executable changed during scoring")

    def validate(self, executable=None):
        if executable is not None and Path(executable).absolute() != self.path:
            raise self._changed()
        try:
            signature = self._signature()
        except OSError as error:
            raise self._changed() from error
        if signature != self.signature:
            raise self._changed()

    def finish(self):
        self.validate()
        actual = file_hash(self.path)
        self.validate()
        if actual != self.sha256:
            raise self._changed()
