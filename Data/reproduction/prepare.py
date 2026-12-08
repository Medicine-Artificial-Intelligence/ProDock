"""Replay the frozen difficult-structure panel with the installed release."""

import argparse
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def one(pdb, out):
    from openmm import Platform
    from prodock.preprocess.receptor import minimizers
    from prodock.preprocess.receptor.prep import ReceptorPrep

    # The preparation challenge ran both PDBFixer and minimization on a single CPU thread.
    cpu = Platform.getPlatformByName("CPU")

    class CpuFixer(minimizers.PDBFixer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "platform": cpu})

    minimizers.PDBFixer = CpuFixer
    minimizers._choose_platform = lambda: (cpu, {"Threads": "1"})

    prep = ReceptorPrep()
    prep.prep(str(pdb), str(out), out_fmt="pdbqt")
    atoms = [
        line
        for line in Path(prep.final_artifact).read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    types = "H HD HS C A N NA NS OA OS F MG P SA S CL CA MN FE ZN BR I CU".split()
    if not atoms or any(
        line.split()[-1].upper() not in types
        or not all(math.isfinite(float(line[i : i + 8])) for i in (30, 38, 46))
        for line in atoms
    ):
        raise ValueError("Output failed the study's finite-coordinate and atom-type check")
    status = "fallback" if prep.used_obabel or prep.conversion_fallback else "direct"
    (out.parent / "result.json").write_text(json.dumps({"status": status, "atoms": len(atoms)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdb", help="One PDB ID; omit to run all 58")
    args = parser.parse_args()
    observed = Counter()
    with ZipFile(HERE / "data/preparation.zip") as z:
        panel = json.loads(z.read("manifest.json"))
        for row in panel:
            pdb_id = row["pdb_id"]
            if args.pdb and pdb_id != args.pdb.upper():
                continue
            work = args.out.resolve() / pdb_id
            work.mkdir(parents=True, exist_ok=False)
            pdb = Path(z.extract(pdb_id + ".pdb", work))
            if hashlib.sha256(pdb.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Input checksum failed")
            with (work / "preparation.log").open("w") as log:
                try:
                    proc = subprocess.run(
                        [sys.executable, __file__, "_one", pdb, work / "prepared"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=900,
                    )
                    status = (
                        "failed"
                        if proc.returncode
                        else json.loads((work / "result.json").read_text())["status"]
                    )
                except subprocess.TimeoutExpired:
                    status = "timeout"
            observed[status] += 1
            print(pdb_id, status, "study", row["observed"], flush=True)
    if not observed:
        parser.error("Unknown PDB identifier")
    print(dict(observed))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_one"]:
        one(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
