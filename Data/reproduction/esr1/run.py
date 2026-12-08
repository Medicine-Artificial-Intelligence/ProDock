"""Run one ESR1 validation workflow, including identity checks, contact profiling and shortlist export."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=["prodock", "easydock", "dockm8"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gnina", default="gnina")
    parser.add_argument("--gypsum", type=Path, help="Root of Gypsum-DL 1.2.1 source tree")
    parser.add_argument(
        "--report-python", default=sys.executable, help="Python with ProDock for the shared profile report"
    )
    parser.add_argument("--smoke", type=int, help="Use the first N parents as an installation check")
    args = parser.parse_args()
    executable = shutil.which(args.gnina)
    if not executable:
        parser.error("Install GNINA 1.3.3 or supply --gnina")
    if args.platform == "dockm8" and (not args.gypsum or not args.gypsum.is_dir()):
        parser.error("DockM8 requires --gypsum")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    with ZipFile(HERE.parent / "data/esr1-inputs.zip") as z:
        z.extractall(inputs)
    spec = json.loads((inputs / "protocol.json").read_text())
    smiles = inputs / "validation.smi"
    sdf = inputs / "validation.sdf"
    if args.smoke is not None:
        if not 1 <= args.smoke <= spec["n"]:
            parser.error("--smoke must be between 1 and 819")
        smiles.write_text("\n".join(smiles.read_text().splitlines()[: args.smoke]) + "\n")
        records = sdf.read_bytes().split(b"$$$$\n")
        sdf.write_bytes(b"$$$$\n".join(records[: args.smoke]) + b"$$$$\n")
        spec.update(
            n=args.smoke,
            input_sha256=hashlib.sha256(smiles.read_bytes()).hexdigest(),
            sdf_sha256=hashlib.sha256(sdf.read_bytes()).hexdigest(),
        )
    spec.update(
        arm=args.platform,
        binary=str(Path(executable).resolve()),
        input=str(smiles),
        sdf_input=str(sdf),
        receptor=str(inputs / "receptor.pdbqt"),
        profiling_receptor=str(inputs / "profiling.pdb"),
        reference_contacts=str(inputs / "reference.json"),
        wrapper=str(HERE / "engine_guard.py"),
    )
    if args.gypsum:
        spec["gypsum_source"] = str(args.gypsum.resolve())
    spec_path = out / "protocol.json"
    spec_path.write_text(json.dumps(spec, indent=2))
    events = out / "engine-events"
    events.mkdir()
    env = {**os.environ, "ESR_ENGINE_CONFIG": str(spec_path), "ESR_ENGINE_EVENTS": str(events)}
    native, gate, report = out / "native", out / "identity.json", out / "report"
    for python, script, argv in [
        (sys.executable, "native_runner.py", [spec_path, native]),
        (sys.executable, "preparation_check.py", [spec_path, native, gate]),
        (args.report_python, "profile_report.py", [spec_path, native, report, "--preparation-check", gate]),
        (args.report_python, "export.py", [native, report, inputs / "labels.json"]),
    ]:
        subprocess.run([python, str(HERE / script), *argv], env=env, check=True)


if __name__ == "__main__":
    main()
