"""Verify and extract the reviewer data archives, optionally fetching a published Zenodo record."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Directory containing the three downloaded ZIP files")
    p.add_argument("--record", type=int, help="Numeric ID of the published version-specific Zenodo record")
    p.add_argument("--extract", type=Path, help="Create a new directory containing the extracted datasets")
    args = p.parse_args()
    expected = dict(reversed(line.split()) for line in (HERE / "zenodo-sha256.txt").read_text().splitlines())
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.record:
        with urlopen(f"https://zenodo.org/api/records/{args.record}", timeout=60) as stream:
            record = json.load(stream)
        files = {f["key"] for f in record["files"]}
        if not expected.keys() <= files:
            raise ValueError("The record does not contain this study’s three archives")
        for name in expected:
            path = args.directory / name
            if not path.exists():
                tmp = path.with_suffix(".part")
                with (
                    urlopen(
                        f"https://zenodo.org/api/records/{args.record}/files/{quote(name)}/content",
                        timeout=120,
                    ) as src,
                    tmp.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
                if digest(tmp) != expected[name]:
                    tmp.unlink()
                    raise ValueError(f"Downloaded file differs from study archive: {name}")
                tmp.replace(path)
    for name, sha in expected.items():
        path = args.directory / name
        if digest(path) != sha:
            raise ValueError(f"Checksum mismatch: {name}")
        print("verified", name, flush=True)
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=False)
        for name in expected:
            with ZipFile(args.directory / name) as z:
                z.extractall(args.extract)


if __name__ == "__main__":
    main()
