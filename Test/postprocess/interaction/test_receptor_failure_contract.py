"""Receptor conversion failures stay unknown through persistence and caching."""

from unittest.mock import patch, MagicMock
import pandas as pd
import pytest
from rdkit import Chem
from prodock.postprocess.interaction.core import extract_pose_table_interactions
from prodock.postprocess.interaction.exceptions import InvalidReceptorInputError, InteractionProcessingError
from prodock.postprocess.interaction.persistence import prepare_interaction_storage
from prodock.core import ProDockPipeline, PreparedReceptorSpec, prodock


def poses():
    return pd.DataFrame(
        [
            {
                "receptor_id": "R",
                "ligand_id": "L",
                "engine": "vina",
                "pose_rank": 1,
                "affinity": -6.0,
                "mol": Chem.MolFromSmiles("CC"),
            }
        ]
    )


def test_receptor_failure_is_preserved_and_never_empty(tmp_path):
    with patch(
        "prodock.postprocess.interaction.core.load_receptor_molecule",
        side_effect=InvalidReceptorInputError("partial hydrogen input"),
    ):
        result = extract_pose_table_interactions(poses(), {"R": tmp_path / "bad.pdb"}, fail_fast=False)
    assert len(result.merged_df) == 1
    assert len(result.errors) == 1
    assert result.errors[0]["stage"] == "receptor_conversion"
    assert result.interaction_df["has_interactions"].isna().all()
    frame, payload, settings = prepare_interaction_storage(result.merged_df, result, enabled=True)
    state = frame.iloc[0].pose_metadata["interaction_analysis"]
    assert state["status"] == "failed" and state["event_count"] is None


def test_receptor_failure_fail_fast_has_original_cause(tmp_path):
    with patch(
        "prodock.postprocess.interaction.core.load_receptor_molecule",
        side_effect=InvalidReceptorInputError("partial hydrogen input"),
    ):
        with pytest.raises(InteractionProcessingError, match="Receptor conversion failed") as error:
            extract_pose_table_interactions(poses(), {"R": tmp_path / "bad.pdb"}, fail_fast=True)
    assert isinstance(error.value.__cause__, InvalidReceptorInputError)


def test_explicit_profiling_receptor_and_provenance(tmp_path):
    receptor = tmp_path / "profile.pdb"
    receptor.write_text("test receptor")
    pipeline = ProDockPipeline(tmp_path / "p", engines=["vina"])
    specs = [PreparedReceptorSpec("R", tmp_path / "dock.pdbqt", (0, 0, 0), (20, 20, 20))]
    fake = MagicMock()
    fake.settings = {}
    with patch("prodock.core.extract_pose_table_interactions", return_value=fake) as run:
        result, mapping = pipeline.extract_interactions(
            poses=poses(), receptor_specs=specs, interaction_receptor_pdb_by_id={"R": receptor}
        )
    assert run.call_args.kwargs["receptor_pdb_by_id"] == {"R": str(receptor)}
    assert result.settings["profiling_receptor_source"] == "explicit"
    assert result.settings["profiling_receptors"]["R"]["sha256"]


def test_explicit_mapping_must_be_complete(tmp_path):
    pipeline = ProDockPipeline(tmp_path / "p", engines=["vina"])
    specs = [PreparedReceptorSpec("R", tmp_path / "dock.pdbqt", (0, 0, 0), (20, 20, 20))]
    with pytest.raises(ValueError, match="match all receptor IDs"):
        pipeline.extract_interactions(poses=poses(), receptor_specs=specs, interaction_receptor_pdb_by_id={})


def test_wrapper_forwards_profiling_receptor(tmp_path):
    with patch("prodock.core.ProDockPipeline") as cls:
        prodock(tmp_path, interaction_receptor_pdb_by_id={"R": "profile.pdb"})
        assert cls.return_value.run.call_args.kwargs["interaction_receptor_pdb_by_id"] == {"R": "profile.pdb"}


def test_fail_fast_pipeline_persists_docking_and_failure(tmp_path):
    from contextlib import ExitStack
    from unittest.mock import MagicMock
    from prodock.postprocess.interaction.exceptions import InteractionProcessingError

    pipeline = ProDockPipeline(tmp_path / "project", engines=["vina"], cpu=1)
    campaign = MagicMock()
    batch = MagicMock()
    batch.run_from_config.return_value = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(pipeline, "prepare_receptors", return_value=[]))
        stack.enter_context(patch.object(pipeline, "prepare_ligands", return_value=tmp_path))
        stack.enter_context(patch.object(pipeline, "build_campaign", return_value=campaign))
        stack.enter_context(patch.object(pipeline, "save_campaign", return_value=tmp_path / "campaign.json"))
        stack.enter_context(patch("prodock.core.BatchConfig.from_file", return_value=MagicMock()))
        stack.enter_context(patch("prodock.core.BatchDock", return_value=batch))
        stack.enter_context(patch.object(pipeline, "crawl_poses", return_value=poses()))
        stack.enter_context(
            patch.object(pipeline, "extract_interactions", side_effect=InteractionProcessingError("bad receptor"))
        )
        save = stack.enter_context(patch.object(pipeline, "save_database", return_value=tmp_path / "poses.db"))
        with pytest.raises(InteractionProcessingError, match="bad receptor"):
            pipeline.run(ligands=[], extract_interaction=True)
    saved = save.call_args.kwargs["df"]
    assert len(saved) == 1 and saved.iloc[0].pose_metadata["interaction_analysis"]["status"] == "failed"
    assert (pipeline.project_dir / "profiling-failure.json").is_file()


def test_failed_receptor_is_never_reused_as_empty(tmp_path):
    from prodock.postprocess.interaction.reuse import cached_interactions

    receptor = tmp_path / "bad.pdb"
    receptor.write_text("invalid receptor fixture")
    with patch(
        "prodock.postprocess.interaction.core.load_receptor_molecule",
        side_effect=InvalidReceptorInputError("partial hydrogen input"),
    ) as load:
        for _ in range(2):
            result = cached_interactions(
                extract_pose_table_interactions,
                poses=poses(),
                receptor_pdb_by_id={"R": receptor},
                cache_dir=tmp_path / "cache",
                fail_fast=False,
            )
            assert result.errors and result.settings["reuse"]["hits"] == 0
        assert load.call_count == 2


def test_explicit_preparation_rejects_heterogens_before_work(tmp_path):
    from prodock.postprocess.interaction.receptor_preparation import prepare_profiling_receptor

    source = tmp_path / "cofactor.pdb"
    source.write_text("HETATM    1  ZN   ZN A   1       0.000   0.000   0.000  1.00  0.00          ZN\nEND\n")
    with pytest.raises(ValueError, match="protein-only input"):
        prepare_profiling_receptor(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_fully_hydrogenated_control_remains_valid(tmp_path):
    from rdkit.Chem import AllChem
    from prodock.postprocess.interaction.io import load_receptor_molecule

    molecule = Chem.AddHs(Chem.MolFromFASTA("AG"), addResidueInfo=True)
    assert AllChem.EmbedMolecule(molecule, randomSeed=23) == 0
    path = tmp_path / "complete-control.pdb"
    Chem.MolToPDBFile(molecule, str(path))
    converted = load_receptor_molecule(path, guess_bonds=False)
    assert converted.GetNumAtoms() == molecule.GetNumAtoms()
    assert sum(a.GetFormalCharge() for a in converted.GetAtoms()) == Chem.GetFormalCharge(molecule)
    assert not any(a.GetNumRadicalElectrons() for a in converted.GetAtoms())


@pytest.mark.parametrize("use_profiler", [False, True])
def test_explicit_batch_mode_is_forwarded(tmp_path, use_profiler):
    receptor = tmp_path / "profile.pdb"
    receptor.write_text("test receptor")
    pipeline = ProDockPipeline(tmp_path / "p", engines=["vina"])
    specs = [PreparedReceptorSpec("R", tmp_path / "dock.pdbqt", (0, 0, 0), (20, 20, 20))]
    fake = MagicMock()
    fake.settings = {}
    with (
        patch("prodock.core.extract_pose_table_interactions", return_value=fake) as run,
        patch("prodock.core.InteractionProfiler") as cls,
    ):
        cls.return_value.run_pose_table.return_value = fake
        pipeline.extract_interactions(
            poses=poses(),
            receptor_specs=specs,
            interaction_receptor_pdb_by_id={"R": receptor},
            interaction_ultra_safe=False,
            batch_size=100,
            n_jobs=1,
            use_profiler=use_profiler,
        )
        runner = cls.return_value.run_pose_table if use_profiler else run
        assert runner.call_args.kwargs["ultra_safe"] is False
        assert runner.call_args.kwargs["batch_size"] == 100


def test_wrapper_forwards_explicit_batch_mode(tmp_path):
    with patch("prodock.core.ProDockPipeline") as cls:
        prodock(tmp_path, interaction_ultra_safe=False)
        assert cls.return_value.run.call_args.kwargs["interaction_ultra_safe"] is False
