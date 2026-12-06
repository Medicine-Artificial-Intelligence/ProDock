import json
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem

from prodock.core import PreparedReceptorSpec, ProDockPipeline
from prodock.preprocess.ligand import audited
from prodock.preprocess.ligand.prep import LigandPrep
from prodock.preprocess.ligand.reuse import prepare_cached_result


def test_cached_sdf_preserves_charge_without_meeko(tmp_path):
    def unexpected_meeko(*args, **kwargs):
        raise AssertionError("SDF-only preparation called Meeko")

    with patch.object(audited, "MoleculePreparation", unexpected_meeko):
        options = {
            "cache_dir": tmp_path / "cache",
            "name": "acetate",
            "engine": "gnina",
            "output_format": "sdf",
            "seed": 1,
        }
        first, cold = prepare_cached_result("CC(=O)[O-]", output_dir=tmp_path / "first", **options)
        second, warm = prepare_cached_result("CC(=O)[O-]", output_dir=tmp_path / "second", **options)
    assert first.pdbqt is second.pdbqt is first.atom_map is second.atom_map is None
    assert not cold["reuse"]["hit"] and warm["reuse"]["hit"]
    assert cold["hashes"] == warm["hashes"]
    assert set(warm["hashes"]) == {"generated.sdf", "graph_reference.sdf"}
    for path in warm["paths"].values():
        molecule = Chem.SDMolSupplier(path, removeHs=False)[0]
        assert Chem.GetFormalCharge(molecule) == -1


def test_public_sdf_campaign_uses_backend_format_and_worker_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    receptor = tmp_path / "receptor.pdbqt"
    receptor.touch()
    pipeline = ProDockPipeline(
        tmp_path / "project", engines=["gnina", "vina"], ligand_output_format="sdf",
        ligand_workers=2, ligand_embedding_workers=2, seed=1, progress=False,
    )
    directory = pipeline.prepare_ligands(ligands=[{"id": "ethanol", "smiles": "CCO"}])
    readiness = json.loads((directory / "engine_readiness.json").read_bytes())
    assert readiness["gnina"]["counts"] == {"ready": 1}
    assert readiness["vina"]["counts"] == {"unsupported": 1}
    assert json.loads(pipeline._preparation_context_bytes)["embedding_workers"] == 2

    specification = PreparedReceptorSpec("test", receptor, (0., 0., 0.), (10., 10., 10.))
    campaign = pipeline.build_campaign(receptor_specs=[specification], ligand_dir=directory)
    software, = campaign.receptors[0].softwares
    ligand, = software.ligands
    assert software.name == "gnina"
    assert Path(ligand.ligand).name == "ethanol.sdf"


def test_custom_sdf_without_audited_metadata_checks_elements(tmp_path):
    ligand = tmp_path / "boron.sdf"
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(Chem.MolFromSmiles("OB(O)c1ccccc1"))
    with LigandPrep(output_dir=tmp_path) as preparer:
        preparer._records = [{"index": 0, "name": "boron", "status": "ok", "out_path": ligand}]
        result = preparer.select_engine_inputs("gnina")
    row, = result["records"]
    assert result["paths"] == []
    assert row["status"] == "unverified_backend"
    assert row["readiness"]["unverified_elements"] == ["B"]
