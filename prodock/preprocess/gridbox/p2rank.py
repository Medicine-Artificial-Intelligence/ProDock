"""Optional local unknown-site prediction; supplied docking boxes remain unchanged."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
import tempfile
import json

from prodock.reuse import file_hash
from prodock.dock.gpu_common import run_captured
from prodock.dock.runtime import cpu_allocation
from prodock.reuse import publish_artifact_directory


def _read_predictions(path, box_size):
    pockets = []
    with Path(path).open(newline="") as stream:
        for raw in csv.DictReader(stream):
            row = {k.strip(): v.strip() for k, v in raw.items() if k is not None and v is not None}
            try:
                rank = int(row["rank"])
                center = [float(row["center_" + axis]) for axis in "xyz"]
                score = float(row["score"])
                probability = float(row["probability"])
            except (KeyError, ValueError) as exc:
                raise ValueError("Invalid P2Rank prediction columns/values") from exc
            if (
                rank < 1
                or not all(math.isfinite(x) for x in [*center, score, probability])
                or not 0 <= probability <= 1
            ):
                raise ValueError("Invalid P2Rank rank/coordinates/score/probability")
            item = {
                "rank": rank,
                "name": row.get("name"),
                "center": center,
                "score": score,
                "probability": probability,
                "residue_ids": row.get("residue_ids", "").split(),
                "surface_atom_ids": row.get("surf_atom_ids", "").split(),
            }
            if box_size is not None:
                item["box"] = {"center": center, "size": list(box_size)}
            pockets.append(item)
    if len({p["rank"] for p in pockets}) != len(pockets):
        raise ValueError("Duplicate pocket ranks")
    return sorted(pockets, key=lambda p: p["rank"])


def predict_pockets(
    input_structure,
    output_directory,
    *,
    executable="prank",
    threads=1,
    configuration=None,
    box_size=None,
    timeout=600,
    publication_policy="auto",
):
    """Return P2Rank pocket centers and evidence, without silently choosing a site.

    A caller may supply an explicit three-axis box size. Prediction confidence
    does not determine a docking box extent. External P2Rank/Java remain optional.
    """
    source = Path(input_structure).resolve()
    destination = Path(output_directory).absolute()
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if threads > cpu_allocation():
        raise ValueError("P2Rank threads exceed allocated CPU budget")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if configuration not in {None, "alphafold"}:
        raise ValueError("configuration must be None or alphafold")
    if box_size is not None:
        box_size = tuple(float(x) for x in box_size)
        if len(box_size) != 3 or not all(math.isfinite(x) and x > 0 for x in box_size):
            raise ValueError("box_size requires three positive finite lengths")
    exe = shutil.which(str(executable))
    if exe is None:
        raise FileNotFoundError(executable)
    install = Path(exe).resolve().parent
    resources = {}
    # Capture installed code/models/config content, rather than a launcher alone.
    for folder in ["lib", "models", "config"]:
        for p in sorted((install / folder).rglob("*")):
            if p.is_file():
                resources[str(p.relative_to(install))] = file_hash(p)
    if not resources:
        raise ValueError("P2Rank installation has no adjacent lib/models/config resources to fingerprint")
    recipe = {
        "input_sha256": file_hash(source),
        "executable": str(Path(exe).resolve()),
        "executable_sha256": file_hash(exe),
        "resources": resources,
        "threads": threads,
        "configuration": configuration,
        "box_size": box_size,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".p2rank-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "complete"
        staged.mkdir()
        command = [
            exe,
            "predict",
            "-f",
            str(source),
            "-o",
            str(staged),
            "-threads",
            str(threads),
            "-visualizations",
            "0",
        ]
        if configuration is not None:
            command += ["-c", configuration]
        code = run_captured(command, log=staged / "p2rank.log", timeout=timeout)
        if code:
            raise RuntimeError(
                f"P2Rank exited {code}: " + (staged / "p2rank.log").read_text(errors="replace")[-6000:]
            )
        predicted = staged / (source.name + "_predictions.csv")
        if not predicted.is_file():
            raise RuntimeError("P2Rank did not produce the requested predictions file")
        pockets = _read_predictions(predicted, box_size)
        if file_hash(source) != recipe["input_sha256"]:
            raise ValueError("Receptor input changed during P2Rank prediction")
        if file_hash(exe) != recipe["executable_sha256"] or any(
            file_hash(install / name) != digest for name, digest in resources.items()
        ):
            raise ValueError("P2Rank installation changed during prediction")
        result = {
            "state": "predicted",
            "task": "unknown_site",
            "input": str(source),
            "recipe": recipe,
            "pockets": pockets,
            "command": command,
            "selected_pocket": None,
            "predictions_path": str(destination / predicted.name),
            "prediction_sha256": file_hash(predicted),
            "scientific_qualification_issued": False,
        }
        (staged / "prediction.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        result["publication"] = publish_artifact_directory(staged, destination, policy=publication_policy)
    return result
