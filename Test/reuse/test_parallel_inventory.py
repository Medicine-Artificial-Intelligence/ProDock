import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from prodock import reuse


class Inventory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "staged"
        self.src.mkdir()
        for i in range(8):
            (self.src / str(i)).write_bytes(bytes([i]) * 1000)

    def test_all_hashes_and_order(self):
        v = reuse._directory_inventory(self.src)
        self.assertEqual(list(v["files"]), [str(i) for i in range(8)])
        for k, h in v["files"].items():
            self.assertEqual(h["sha256"], reuse.file_hash(self.src / k))

    def test_reader_error_propagates(self):
        original = reuse._regular_hash

        def fail(p):
            if Path(p).name == "3":
                raise ValueError("injected read failure")
            return original(p)

        with (
            patch.object(reuse, "_regular_hash", side_effect=fail),
            self.assertRaisesRegex(ValueError, "injected"),
        ):
            reuse._directory_inventory(self.src)

    def test_committed_and_tampering(self):
        target = self.root / "published"
        reuse.publish_committed_directory(self.src, target)
        reuse.verify_publication(target)
        (target / "5").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            reuse.verify_publication(target)

    def test_symlink_rejected(self):
        (self.src / "2").unlink()
        (self.src / "2").symlink_to(self.src / "1")
        with self.assertRaises((ValueError, OSError)):
            reuse._directory_inventory(self.src)


if __name__ == "__main__":
    unittest.main()
