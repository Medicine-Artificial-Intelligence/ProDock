"""Run the original eight-task, four-interruption study with local inputs and a dedicated work directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smina", default="smina")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    exe = shutil.which(args.smina)
    if not exe:
        p.error("Install Smina or supply --smina")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(HERE / "data/recovery.zip") as z:
        z.extractall(out / "inputs")
        tasks = json.loads(z.read("tasks.json"))
    for t in tasks:
        for key in ("ligand", "receptor"):
            t[key] = str(out / "inputs" / t[key])
            t[key + "_sha256"] = digest(Path(t[key]))
        t.update(executable=str(Path(exe).resolve()), executable_sha256=digest(Path(exe)))
    scripts = {str(f): digest(f) for f in sorted((HERE / "restart").glob("*.py"))}
    manifest = {"tasks": tasks, "source_hashes": scripts, "source_identity": scripts}
    (out / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2))
    subprocess.run(
        [sys.executable, str(HERE / "restart/fault_study.py")],
        check=True,
        env={**os.environ, "PRODOCK_RECOVERY_RUN": str(out)},
    )


if __name__ == "__main__":
    main()
