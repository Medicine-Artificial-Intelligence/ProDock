"""External-environment worker; does not import the ProDock dependency stack."""

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys


def rtmscore(request, work):
    repo = Path(request["repository"])
    sys.path.insert(0, str(repo / "example"))
    sys.path.insert(0, str(repo))
    import torch

    torch.set_num_threads(request["workers"])
    device = "cpu" if request["device"] == "cpu" else "cuda:" + request["device"]
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA unavailable; no CPU fallback")
    from rtmscore import scoring

    combined = work / "poses.sdf"
    with combined.open("w") as out:
        for row in request["inputs"]:
            out.write(Path(row["sdf"]).read_text())
    ids, values = scoring(
        prot=request["inputs"][0]["pdb"],
        lig=str(combined),
        modpath=str(repo / "trained_models" / request["model_name"]),
        cut=10.0,
        gen_pocket=False,
        explicit_H=False,
        use_chirality=True,
        parallel=False,
        batch_size=request["batch_size"],
        num_workers=0,
        device=device,
        num_node_featsp=41,
        num_node_featsl=41,
        num_edge_featsp=5,
        num_edge_featsl=10,
        hidden_dim0=128,
        hidden_dim=128,
        n_gaussians=10,
        dropout_rate=0.10,
        dist_threhold=5,
    )
    identity = {row["token"] + "-" + str(i): row["token"] for i, row in enumerate(request["inputs"])}
    if len(ids) != len(values):
        raise ValueError("RTMScore output length mismatch")
    return [{"token": identity[key], "score": float(value)} for key, value in zip(ids, values)]


def aev_plig(request, work):
    import subprocess

    repo = Path(request["repository"])
    run = work / "native"
    run.mkdir()
    (run / "data/processed").mkdir(parents=True)
    (run / "output/predictions").mkdir(parents=True)
    shutil.copyfile(repo / "data/PDB_Atom_Keys.csv", run / "data/PDB_Atom_Keys.csv")
    (run / "output/trained_models").symlink_to(repo / "output/trained_models", target_is_directory=True)
    inputs = run / "inputs.csv"
    with inputs.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["unique_id", "sdf_file", "pdb_file"])
        writer.writeheader()
        writer.writerows(
            {"unique_id": r["token"], "sdf_file": r["sdf"], "pdb_file": r["pdb"]} for r in request["inputs"]
        )
    subprocess.run(
        [
            sys.executable,
            str(repo / "process_and_predict.py"),
            "--dataset_csv",
            "inputs.csv",
            "--data_name",
            "prodock",
            "--trained_model_name",
            request["model_name"],
            "--num_workers",
            str(request["workers"]),
            "--device",
            request["device"],
        ],
        cwd=run,
        check=True,
    )
    with (run / "output/predictions/prodock_predictions.csv").open() as stream:
        return [{"token": row["unique_id"], "score": float(row["preds"])} for row in csv.DictReader(stream)]


def main(path):
    request = json.loads(path.read_text())
    work = path.parent
    scores = (rtmscore if request["backend"] == "rtmscore" else aev_plig)(request, work)
    versions = {}
    for name in ["torch", "rdkit", "dgl", "torch-geometric", "torchani", "MDAnalysis"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    environment = {
        "python": list(sys.version_info[:3]),
        "packages": {
            d.metadata["Name"].lower().replace("_", "-"): d.version
            for d in importlib.metadata.distributions()
            if d.metadata.get("Name")
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (work / "response.json").write_text(
        json.dumps({"scores": scores, "versions": versions, "environment_sha256": fingerprint}, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
