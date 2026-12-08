"""Full-cohort native preparation/docking adapters; labels are never opened."""

import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import traceback


def write(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temp.replace(path)


class Trace:
    def __init__(self, root):
        self.root = root

    @contextmanager
    def stage(self, name, identity=None):
        start = time.time_ns()
        status = "failed"
        try:
            yield
            status = "completed"
        finally:
            with (self.root / f"events-{os.getpid()}.jsonl").open("a") as f:
                f.write(
                    json.dumps({
                        "stage": name,
                        "identity": identity,
                        "start_ns": start,
                        "end_ns": time.time_ns(),
                        "status": status,
                        "pid": os.getpid(),
                    })
                    + "\n"
                )

    def wrap(self, module, name, stage):
        original = getattr(module, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            with self.stage(stage):
                return original(*args, **kwargs)

        setattr(module, name, wrapped)


def pose_record(parent, state, rank, score, mol, arm):
    assert math.isfinite(score) and 1 <= rank <= 20 and mol is not None
    return {
        "parent_id": parent,
        "state_id": state,
        "rank": rank,
        "score": score,
        "pose_id": f"5UFX_A:{state}:{arm}:{rank}",
    }


def add_pose(writer, stream, record, mol):
    mol.SetProp("_Name", record["pose_id"])
    for key, value in record.items():
        mol.SetProp("esr1_" + key, str(value))
    writer.write(mol)
    stream.write(json.dumps(record, allow_nan=False) + "\n")


def prodock(spec, rows, out, trace):
    import pandas as pd
    from rdkit import Chem
    from prodock.core import ProDockPipeline
    from prodock.dock.batch import BatchDock

    workers = spec["cores"]
    pipeline = ProDockPipeline(
        out / "project",
        engines=["gnina"],
        cpu=1,
        n_jobs=workers,
        seed=1,
        exhaustiveness=16,
        n_poses=20,
        progress=False,
        ligand_output_format="sdf",
        ligand_workers=workers // 2,
        ligand_embedding_workers=2,
        log_colored=False,
        execution_mode="sequential",
    )
    with trace.stage("native_ligand_preparation"):
        directory = pipeline.prepare_ligands(
            ligands=[{"id": r["parent_id"], "smiles": r["smiles"]} for r in rows]
        )
        records = json.loads((directory / "preparation_manifest.json").read_text())
        readiness = json.loads((directory / "engine_readiness.json").read_text())["gnina"]
    parents = {r["parent_id"] for r in rows}
    by_prep = {r["name"]: r for r in records}
    ready = {r["name"]: r for r in readiness["records"]}
    assert len(records) == len(by_prep) == len(parents) and set(by_prep) == set(ready) == parents
    paths = {str(Path(p).resolve()) for p in readiness["paths"]}
    (out / "native_poses").mkdir()
    (out / "engine_logs").mkdir()
    requests = [
        {
            "id": r["name"],
            "ligand": r["out_path"],
            "receptor": spec["receptor"],
            "center": spec["box"]["center"],
            "size": spec["box"]["size"],
            "out": str(out / "native_poses" / (r["name"] + ".sdf")),
            "log": str(out / "engine_logs" / (r["name"] + ".log")),
        }
        for r in records
        if r["status"] == "ok" and r.get("out_path") and str(Path(r["out_path"]).resolve()) in paths
    ]
    # The common executable enforces 3600s. Outer allowance includes observer I/O
    # and never shortens this limit for ProDock alone.
    batch = BatchDock(
        n_jobs=workers,
        cpu_budget=workers,
        progress=False,
        timeout=3660,
        manifest_path=out / "batch-manifest.json",
    )
    tasks = batch.create_tasks(
        requests,
        engine="gnina",
        cpu=1,
        seed=1,
        exhaustiveness=16,
        n_poses=20,
        retries=1,
        executable=spec["wrapper"],
        engine_options={"no_gpu": True, "cnn_scoring": "none", "sdf_resonance_normalization": True},
    )
    with trace.stage("native_docking"):
        results = batch.run_tasks(tasks)
    result_map = {r.ligand_id: r for r in results}
    assert len(result_map) == len(results) == len(requests)
    ledger = []
    table = []
    with (
        trace.stage("native_pose_loading_and_persistence"),
        Chem.SDWriter(str(out / "poses.sdf")) as writer,
        (out / "poses.jsonl").open("w") as stream,
    ):
        for row in rows:
            parent = row["parent_id"]
            result = result_map.get(parent)
            count = 0
            error = None
            if result is not None and result.success:
                try:
                    molecules = list(Chem.SDMolSupplier(str(result.out_path), removeHs=False))
                    assert 1 <= len(molecules) <= 20 and all(m is not None for m in molecules)
                    scores = [float(m.GetProp("minimizedAffinity")) for m in molecules]
                    assert all(math.isfinite(s) for s in scores) and scores == sorted(scores)
                    for rank, (mol, score) in enumerate(zip(molecules, scores), 1):
                        item = pose_record(parent, parent, rank, score, mol, "prodock")
                        add_pose(writer, stream, item, mol)
                        table.append({
                            "pose_id": item["pose_id"],
                            "receptor_id": "5UFX_A",
                            "ligand_id": parent,
                            "engine": "gnina",
                            "pose_rank": rank,
                            "affinity": score,
                            "mol": mol,
                        })
                        count += 1
                except Exception as exc:
                    error = repr(exc)
            ledger.append({
                "parent_id": parent,
                "prepared": by_prep[parent]["status"] == "ok",
                "preparation": by_prep[parent],
                "readiness": ready[parent],
                "docking_attempted": result is not None,
                "docking_success": bool(result and result.success),
                "docking_error": str(result.error) if result else None,
                "poses": count,
                "pose_load_error": error,
                "transport": result.metadata if result else None,
            })
        db = pipeline.save_database(df=pd.DataFrame(table)) if table else None
    if db:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            assert conn.execute("select count(*) from poses").fetchone()[0] == len(table)
    return ledger, {"database": str(db) if db else None, "prepared_directory": str(directory)}


def easydock(spec, rows, out, trace):
    from rdkit import Chem
    from easydock import run_dock
    from easydock.dock import gnina_dock
    from easydock.dock.preparation_for_docking import pdbqt2molblock

    (out / "tmp").mkdir()
    grid = out / "grid.txt"
    grid.write_text(
        "".join(
            f"{kind}_{axis} = {v}\n"
            for kind in ("center", "size")
            for axis, v in zip("xyz", spec["box"][kind])
        )
    )
    config = out / "gnina.json"
    write(
        config,
        {
            "protein": spec["receptor"],
            "protein_setup": str(grid),
            "script_file": spec["wrapper"],
            "scoring": "vina",
            "cnn_scoring": "none",
            "cnn": "default",
            "addH": True,
            "seed": 1,
            "exhaustiveness": 16,
            "n_poses": 20,
            "ncpu": 1,
        },
    )
    for name, stage in [
        ("create_db", "native_database_creation"),
        ("init_db", "native_input_stereoisomers"),
        ("update_db", "native_database_commit"),
        ("save_sdf", "native_best_parent_export"),
    ]:
        trace.wrap(run_dock, name, stage)
    original = gnina_dock.ligand_preparation

    def prepare(mol, *args, **kwargs):
        name = mol.GetProp("_Name")
        boron = any(a.GetAtomicNum() == 5 for a in mol.GetAtoms()) and kwargs.get("boron_replacement", False)
        with trace.stage("native_conformer_preparation", name):
            result = original(mol, *args, **kwargs)
        write(
            out / f"prepared-{name}.json",
            {
                "state_id": name,
                "prepared": bool(result),
                "boron_to_carbon_for_engine": boron,
                "template_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
            },
        )
        return result

    gnina_dock.ligand_preparation = prepare
    db = out / "easydock.db"
    sys.argv = [
        "easydock.run_dock",
        "-i",
        spec["input"],
        "-o",
        str(db),
        "--program",
        "gnina",
        "--config",
        str(config),
        "-c",
        str(spec["cores"]),
        "--max_stereoisomers",
        "1",
        "--sdf",
        "--tmpdir",
        str(out / "tmp"),
    ]
    with trace.stage("native_preparation_docking_persistence"):
        run_dock.main()
    grouped = {r["parent_id"]: [] for r in rows}
    with (
        trace.stage("native_full_pose_export"),
        sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn,
        Chem.SDWriter(str(out / "poses.sdf")) as writer,
        (out / "poses.jsonl").open("w") as stream,
    ):
        records = conn.execute(
            "select id,stereo_id,smi,docking_score,raw_block,mol_block,dock_time from mols"
        ).fetchall()
        for parent, stereo, smi, score, raw, block, dock_time in records:
            parent = str(parent)
            assert parent in grouped
            state = f"{parent}_{stereo}"
            count = 0
            errors = []
            models = re.findall(r"^MODEL\s+(\d+)[^\n]*\n(.*?)^ENDMDL\s*$", raw or "", re.M | re.S)
            if models:
                assert [int(rank) for rank, _ in models] == list(range(1, len(models) + 1)) and len(
                    models
                ) <= 20
                template = Chem.MolFromSmiles(smi)
                for rank, body in models:
                    try:
                        values = re.findall(r"^REMARK\s+minimizedAffinity\s+(\S+)", body, re.M)
                        assert len(values) == 1
                        value = float(values[0])
                        converted = pdbqt2molblock(body, template, state)
                        mol = Chem.MolFromMolBlock(converted, removeHs=False) if converted else None
                        item = pose_record(parent, state, int(rank), value, mol, "easydock")
                        add_pose(writer, stream, item, mol)
                        count += 1
                    except Exception as exc:
                        errors.append({"rank": int(rank), "error": repr(exc)})
            grouped[parent].append({
                "state_id": state,
                "state_smiles": smi,
                "score": score,
                "raw_pose_count": len(models),
                "poses": count,
                "conversion_errors": errors,
                "native_dock_seconds": dock_time,
                "native_rank1_persisted": bool(block),
            })
    ledger = []
    for row in rows:
        parent = row["parent_id"]
        states = grouped[parent]
        preparation = [json.loads(p.read_text()) for p in sorted(out.glob(f"prepared-{parent}_*.json"))]
        ledger.append({
            "parent_id": parent,
            "states": states,
            "preparation": preparation,
            "prepared": any(p["prepared"] for p in preparation),
            "poses": sum(s["poses"] for s in states),
            "docking_success": any(s["raw_pose_count"] for s in states),
        })
    return ledger, {
        "database": str(db),
        "chemistry_note": (
            "Native seed43; at most one enumerated stereoisomer; no protonation stage; native boron"
            " substitution recorded"
        ),
    }


def dockm8(spec, rows, out, trace):
    from rdkit import Chem
    from rdkit.Chem import PandasTools
    from scripts.library_preparation import library_preparation
    from scripts.docking.smina_docking import SminaDocking

    toolbin = out / "software"
    toolbin.mkdir()
    (toolbin / "gnina").symlink_to(spec["wrapper"])
    (toolbin / "gypsum_dl-1.2.1").symlink_to(spec["gypsum_source"], target_is_directory=True)

    def snapshot(function, path):
        @wraps(function)
        def capture(*args, **kwargs):
            result = function(*args, **kwargs)
            PandasTools.WriteSDF(result, str(path), molColName="Molecule", idName="ID")
            return result

        return capture

    for name, stage, retained in [
        ("standardize_library", "native_standardization", "standardized"),
        ("protonate_GypsumDL", "native_protonation", "protonated"),
        ("generate_conformers_GypsumDL", "native_conformer_generation", None),
    ]:
        trace.wrap(library_preparation, name, stage)
        if retained is not None:
            setattr(
                library_preparation,
                name,
                snapshot(getattr(library_preparation, name), out / f"{retained}.sdf"),
            )
    validation = Path(spec["sdf_input"])
    assert hashlib.sha256(validation.read_bytes()).hexdigest() == spec["sdf_sha256"]
    with trace.stage("native_ligand_preparation"):
        prepared = library_preparation.prepare_library(
            validation,
            protonation="GypsumDL",
            conformers="GypsumDL",
            software=toolbin,
            n_cpus=spec["cores"],
            standardize_ids=False,
            remove_salts=True,
            min_ph=6.4,
            max_ph=8.4,
            pka_precision=1.0,
        )
        identifiers = list(map(str, prepared.ID))
        assert len(identifiers) == len(set(identifiers)) and set(identifiers) <= {
            r["parent_id"] for r in rows
        }
        PandasTools.WriteSDF(prepared, str(out / "prepared.sdf"), molColName="Molecule", idName="ID")
    target = out / "ranked.sdf"
    with trace.stage("native_docking_and_persistence"):
        if identifiers:
            result = SminaDocking(toolbin).dock(
                out / "prepared.sdf",
                Path(spec["receptor"]),
                spec["box"],
                16,
                20,
                spec["cores"],
                output_sdf=target,
                split_mode="single",
            )
            assert result == target and target.is_file(), "DockM8 did not publish ranked output"
    counts = {r["parent_id"]: 0 for r in rows}
    with (
        trace.stage("native_full_pose_export"),
        Chem.SDWriter(str(out / "poses.sdf")) as writer,
        (out / "poses.jsonl").open("w") as stream,
    ):
        for mol in Chem.SDMolSupplier(str(target), removeHs=False) if target.is_file() else []:
            assert mol is not None
            parent, sep, rank = mol.GetProp("_Name").rpartition("_SMINA_")
            assert sep and parent in counts and parent in identifiers and rank.isdigit()
            rank = int(rank)
            assert rank == counts[parent] + 1
            item = pose_record(parent, parent, rank, float(mol.GetProp("SMINA_Affinity")), mol, "dockm8")
            add_pose(writer, stream, item, mol)
            counts[parent] += 1
    return [
        {"parent_id": p, "prepared": p in identifiers, "poses": n, "docking_success": n > 0}
        for p, n in counts.items()
    ], {
        "native_ranked_sdf": str(target),
        "chemistry_note": (
            "Unmodified DockM8 v1.1.1; verified 2D SDF; native ChEMBL and Gypsum-DL 1.2.1 at pH 6.4-8.4"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    rows = [
        {"smiles": s, "parent_id": p}
        for line in Path(spec["input"]).read_text().splitlines()
        for s, p in [line.split()]
    ]
    assert len(rows) == len({r["parent_id"] for r in rows}) == spec["n"]
    assert hashlib.sha256(Path(spec["input"]).read_bytes()).hexdigest() == spec["input_sha256"]
    trace = Trace(out)
    started = time.time_ns()
    write(out / "start.json", {"arm": spec["arm"], "n": len(rows), "start_ns": started, "spec": spec})
    try:
        ledger, metadata = globals()[spec["arm"]](spec, rows, out, trace)
        assert len(ledger) == len(rows) and {r["parent_id"] for r in ledger} == {r["parent_id"] for r in rows}
        write(out / "ledger.json", ledger)
        write(
            out / "receipt.json",
            {
                "status": "completed",
                "start_ns": started,
                "end_ns": time.time_ns(),
                "requested_parents": len(rows),
                "prepared": sum(r["prepared"] for r in ledger),
                "poses": sum(r["poses"] for r in ledger),
                "metadata": metadata,
            },
        )
    except BaseException:
        write(
            out / "receipt.json",
            {
                "status": "failed",
                "start_ns": started,
                "end_ns": time.time_ns(),
                "error": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
