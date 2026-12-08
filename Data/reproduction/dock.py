"""Repeat the study's docking searches from frozen, prepared receptor and ligand inputs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def vinardo(config):
    from vina import Vina

    t = json.loads(Path(config).read_text())
    engine = Vina(sf_name="vinardo", seed=t["seed"], cpu=t["cpu"], verbosity=0)
    engine.set_receptor(t["receptor"])
    engine.set_ligand_from_file(t["ligand"])
    engine.compute_vina_maps(center=t["center"], box_size=t["size"])
    engine.dock(exhaustiveness=t["exhaustiveness"], n_poses=t["modes"])
    engine.write_poses(t["out"], n_poses=t["modes"], overwrite=True)


def run_task(t, cache, directory, executables):
    directory.mkdir(parents=True, exist_ok=False)
    out = directory / "poses.pdbqt"
    result = {"id": t["id"], "status": "input_gate", "settings": t}
    if t["ligand"]:
        inputs = {k: str(cache / t[k]) for k in ("receptor", "ligand")}
        if t["engine"] == "vinardo":
            config = directory / "settings.json"
            config.write_text(json.dumps({**t, **inputs, "out": str(out)}))
            cmd = [sys.executable, str(Path(__file__).resolve()), "_vinardo", str(config)]
        else:
            cmd = [executables[t["engine"]], "--receptor", inputs["receptor"], "--ligand", inputs["ligand"]]
            for key in ("center", "size"):
                for axis, value in zip("xyz", t[key]):
                    cmd.extend([f"--{key}_{axis}", str(value)])
            for flag, key in [
                ("cpu", "cpu"),
                ("seed", "seed"),
                ("num_modes", "modes"),
                ("exhaustiveness", "exhaustiveness"),
            ]:
                cmd.extend(["--" + flag, str(t[key])])
            cmd.extend(["--out", str(out)])
        with (directory / "engine.log").open("w") as log:
            try:
                p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=t["timeout"])
                result["exit_code"] = p.returncode
                returned = p.returncode == 0 and out.is_file() and "ENDMDL" in out.read_text()
                result["status"] = "returned" if returned else "engine_failure"
            except subprocess.TimeoutExpired:
                result["status"] = "timeout"
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(t["id"], result["status"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["heldout", "fresh", "egfr1000", "egfr48"])
    parser.add_argument("--out", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--task", help="One task ID from the manifest")
    choice.add_argument("--first", action="store_true")
    choice.add_argument("--all", action="store_true")
    parser.add_argument("--smina", default="smina")
    parser.add_argument("--qvina", default="qvina")
    args = parser.parse_args()
    with ZipFile(HERE / "data/docking.zip") as z, tempfile.TemporaryDirectory() as tmp:
        rows = json.loads(z.read("tasks.json"))[args.panel]
        rows = rows[:1] if args.first else [t for t in rows if not args.task or t["id"] == args.task]
        if not rows:
            parser.error("unknown task ID")
        executables = {}
        for engine in {t["engine"] for t in rows} - {"vinardo"}:
            executables[engine] = shutil.which(getattr(args, engine))
            if not executables[engine]:
                parser.error(f"Supply --{engine} or install {engine} on PATH")
        for name in {t[k] for t in rows for k in ("receptor", "ligand") if t[k]}:
            z.extract(name, tmp)
        for t in rows:
            run_task(t, Path(tmp), args.out.resolve() / t["id"], executables)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_vinardo"]:
        vinardo(sys.argv[2])
    else:
        main()
