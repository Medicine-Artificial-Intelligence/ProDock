"""Bounded score-only GNINA calls with named correspondence and verified reuse."""

from pathlib import Path
import hashlib
from itertools import islice
import os
import re
import tempfile

from rdkit import Chem

from prodock.reuse import ArtifactCache, atomic_copy, content_key, file_hash, versions


def parse_named_scores(stdout, tokens):
    from .gnina_rescore import RescoringError, _parse_scores

    expected = set(tokens)
    result = {}
    start = 0
    for match in re.finditer(r"^##\s+(\S+)[^\n]*$", stdout, re.M):
        token = match.group(1)
        if token == "Name":
            start = match.end()
            continue
        if token not in expected or token in result:
            raise RescoringError("GNINA batch returned an unknown or duplicate pose token")
        result[token] = _parse_scores(stdout[start : match.start()])
        start = match.end()
    if set(result) != expected or re.search(r"^\s*(?:Affinity|CNNscore|CNNaffinity):", stdout[start:], re.M):
        raise RescoringError("GNINA batch pose/score correspondence is incomplete")
    return result


def score_rows(scorer, rows, receptors, *, _executable_identity=None):
    """Return pose-keyed values/provenance. Original molecule objects are untouched.

    A batch shares a receptor and model process; this amortizes startup/model load
    on CPU or GPU. It does not request tensor mini-batching from GNINA itself.
    Every output token must occur once; no assumption about output order is made.
    """
    from .gnina_rescore import RescoringError, _check_gpu_execution
    from ._execution_identity import ExecutableIdentity

    cache = ArtifactCache(Path(scorer.reuse_cache_dir) / "gnina") if scorer.reuse_cache_dir else None
    owns_identity = _executable_identity is None
    executable_identity = _executable_identity or ExecutableIdentity(scorer.executable)
    executable_identity.validate(scorer.executable)
    exe_hash = executable_identity.sha256
    identity = {
        "stage": "gnina-score-only-v1",
        "executable": exe_hash,
        "adapter": file_hash(__file__),
        "versions": versions("rdkit"),
        "cnn": scorer.cnn,
        "cpu": scorer.cpu,
        "seed": scorer.seed,
        "gpu": scorer.gpu,
        "device": scorer.gpu_device,
        "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    # CUDA hardware/driver identity is a dependency: cross-device cached floating
    # point results must not masquerade as a newly executed GPU calculation.
    if scorer.gpu:
        import subprocess

        try:
            inventory = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RescoringError("Cannot establish GPU hardware identity") from exc
        identity["gpu_inventory"] = inventory.stdout.strip()
    model_path = Path(scorer.cnn).resolve() if scorer.cnn and Path(scorer.cnn).is_file() else None
    if model_path:
        identity["model_sha256"] = file_hash(model_path)
    scores, provenance, calls = {}, {}, []
    with tempfile.TemporaryDirectory(prefix="prodock-gnina-batch-") as temporary:
        work = Path(temporary)
        cnn = scorer.cnn
        if model_path:
            model = work / ("model" + model_path.suffix)
            atomic_copy(model_path, model)
            if file_hash(model) != identity["model_sha256"]:
                raise RescoringError("CNN model changed while snapshotting")
            cnn = str(model)
        for rid in dict.fromkeys(row["receptor_id"] for row in rows):
            source = Path(receptors[rid])
            digest = file_hash(source)
            receptor = work / ("receptor" + source.suffix)
            atomic_copy(source, receptor)
            if file_hash(receptor) != digest:
                raise RescoringError("Receptor changed while snapshotting")

            def pending_records():
                for row in (r for r in rows if r["receptor_id"] == rid):
                    token = "pd_" + hashlib.sha256(row["pose_id"].encode()).hexdigest()
                    mol = Chem.Mol(row["mol"])
                    mol.SetProp("_Name", token)
                    sdf = Chem.SDWriter.GetText(mol)
                    sdf_hash = hashlib.sha256(sdf.encode()).hexdigest()
                    key = content_key({**identity, "receptor": digest, "input_sdf": sdf_hash})
                    entry = cache.get(key) if cache else None
                    if entry:
                        payload, _ = entry
                        scores[row["pose_id"]] = payload["scores"]
                        provenance[row["pose_id"]] = {**payload["provenance"], "reuse": {"hit": True, "key": key}}
                    else:
                        yield (row["pose_id"], token, sdf, sdf_hash, key)

            pending = iter(pending_records())
            while True:
                batch = list(islice(pending, scorer.batch_size))
                if not batch:
                    break
                ligand = work / "batch.sdf"
                ligand.write_text("".join(item[2] for item in batch))
                args = [
                    "--receptor",
                    str(receptor),
                    "--ligand",
                    str(ligand),
                    "--score_only",
                    "--cnn_scoring",
                    "rescore",
                    "--cpu",
                    str(scorer.cpu),
                    "--seed",
                    str(scorer.seed),
                ]
                args += ["--device", str(scorer.gpu_device)] if scorer.gpu else ["--no_gpu"]
                if cnn:
                    args += ["--cnn", cnn]
                executable_identity.validate()
                stdout, stderr = scorer._run(args)
                executable_identity.validate()
                if scorer.gpu:
                    _check_gpu_execution(stdout, stderr)
                values = parse_named_scores(stdout, [item[1] for item in batch])
                call = {
                    "command": [scorer.executable, *args],
                    "stdout": stdout,
                    "stderr": stderr,
                    "pose_ids": [item[0] for item in batch],
                    "batch_size": len(batch),
                    "input_sdf_sha256": file_hash(ligand),
                }
                calls.append(call)
                for pid, token, _, sdf_hash, key in batch:
                    detail = {
                        "input_sdf_sha256": sdf_hash,
                        "token": token,
                        "command": call["command"],
                        "stdout": stdout,
                        "stderr": stderr,
                        "batch_pose_ids": call["pose_ids"],
                        "reuse": {"hit": False, "key": key},
                    }
                    scores[pid], provenance[pid] = values[token], detail
                    if cache:
                        with cache.lock(key):
                            executable_identity.validate()
                            cache.put(key, {"scores": values[token], "provenance": detail})
    if owns_identity:
        executable_identity.finish()
    else:
        executable_identity.validate()
    return scores, provenance, calls
