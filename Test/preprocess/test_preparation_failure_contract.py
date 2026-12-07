"""Typed failure controls; runtime execution belongs to Slurm qualification."""

import pickle
import hashlib
import csv
import json

import pytest
from rdkit import Chem
from prodock.preprocess.ligand import audited
from prodock.preprocess.ligand.errors import (
    CHEMICAL_REJECTION_STAGES,
    PreparationError,
    preparation_failure,
)
from prodock.preprocess.ligand.policy import select_parent


def chemical(code="invalid_input_graph"):
    return PreparationError(
        "A message is not the evidence",
        failure_class="chemical_rejection",
        reason_code=code,
        stage=CHEMICAL_REJECTION_STAGES[code],
    )


def test_public_failure_record_binds_input_and_producer_sources():
    from prodock.preprocess.ligand.prep import _record_preparation_failure

    record = {"index": 4, "name": "original", "smiles": "invalid", "lineage": {"state_id": "x"}}
    _record_preparation_failure(record, chemical())
    diagnosis = record["failure_diagnosis"]
    assert record["failure_class"] == "chemical_rejection"
    assert diagnosis["input_binding"]["smiles_sha256"] == hashlib.sha256(b"invalid").hexdigest()
    assert diagnosis["input_binding"]["lineage"] == {"state_id": "x"}
    assert set(diagnosis["source_sha256"]) == {"prep.py", "errors.py", "audited.py", "policy.py"}
    _record_preparation_failure(record, OSError(22, "publication failed"))
    assert record["failure_class"] == "infrastructure_or_unclassified"


def test_public_invalid_input_and_manifest_preserve_typed_failure(tmp_path):
    from prodock.preprocess.ligand.prep import LigandPrep

    prep = LigandPrep(output_dir=tmp_path / "output").from_smiles_list(["invalid smiles"], names=["original"])
    prep.process_all()
    record = prep.records[0]
    assert record["status"] == "failed" and record["failure_class"] == "chemical_rejection"
    assert record["failure_diagnosis"]["reason_code"] == "invalid_input_graph"
    target = tmp_path / "manifest.csv"
    prep.save_manifest(target)
    with target.open() as stream:
        row = next(csv.DictReader(stream))
    assert row["failure_class"] == record["failure_class"]
    assert json.loads(row["failure_diagnosis"]) == record["failure_diagnosis"]


def test_missing_failure_source_never_certifies_chemical_exclusion(monkeypatch):
    from pathlib import Path
    from prodock.preprocess.ligand.prep import _record_preparation_failure

    def unavailable(self):
        raise OSError("source unavailable")

    monkeypatch.setattr(Path, "read_bytes", unavailable)
    record = {"smiles": "invalid"}
    _record_preparation_failure(record, chemical())
    assert record["failure_class"] == "infrastructure_or_unclassified"
    assert record["failure_diagnosis"]["source_binding_error"]


def test_existing_import_and_value_error_api_preserved():
    assert audited.PreparationError is PreparationError
    value = audited.PreparationError("legacy message", diagnostics={"stage": "legacy"})
    assert isinstance(value, ValueError)
    assert str(value) == "legacy message" and value.diagnostics == {"stage": "legacy"}
    assert value.failure_class == "infrastructure_or_unclassified"


@pytest.mark.parametrize("code", list(CHEMICAL_REJECTION_STAGES))
def test_only_explicit_registered_reason_and_stage_establish_protocol_rejection(code):
    error = chemical(code)
    diagnosis = preparation_failure(error)
    assert diagnosis["schema"] == "prodock.preparation.failure.v1"
    assert error.failure_class == diagnosis["failure_class"] == "chemical_rejection"
    assert diagnosis["reason_code"] == code and diagnosis["stage"] == CHEMICAL_REJECTION_STAGES[code]


def test_matching_message_or_known_code_alone_cannot_establish_chemistry():
    for error in (
        ValueError("Invalid/empty SMILES"),
        RuntimeError("Invalid/empty SMILES"),
        PreparationError("Invalid/empty SMILES"),
        PreparationError("x", reason_code="invalid_input_graph", stage="input_parsing"),
        PreparationError("x", failure_class="chemical_rejection", reason_code="invented", stage="input_parsing"),
        PreparationError(
            "x", failure_class="chemical_rejection", reason_code="invalid_input_graph", stage="wrong"
        ),
    ):
        assert preparation_failure(error)["failure_class"] == "infrastructure_or_unclassified"


@pytest.mark.parametrize(
    "cause",
    [
        OSError(22, "Invalid argument"),
        MemoryError("allocation"),
        RuntimeError("dependency setup"),
        ImportError("missing model package"),
        ValueError("unknown upstream condition"),
    ],
)
def test_any_untyped_cause_downgrades_known_rejection(cause):
    error = chemical()
    error.__cause__ = cause
    assert error.failure_class == "infrastructure_or_unclassified"
    assert len(preparation_failure(error)["exception_chain"]) == 2


def test_suppressed_or_parallel_unknown_context_is_not_hidden():
    error = chemical()
    error.__cause__ = chemical("ambiguous_parent")
    error.__context__ = OSError("unclassified context")
    error.__suppress_context__ = True
    assert error.failure_class == "infrastructure_or_unclassified"
    assert len(preparation_failure(error)["exception_chain"]) == 3


def test_cyclic_or_subclassed_diagnosis_cannot_promote_unknown_failure():
    error = chemical()
    error.__cause__ = error
    assert error.failure_class == "infrastructure_or_unclassified"

    class ForeignError(PreparationError):
        pass

    foreign = ForeignError(
        "x", failure_class="chemical_rejection", reason_code="invalid_input_graph", stage="input_parsing"
    )
    assert foreign.failure_class == "infrastructure_or_unclassified"


def test_pickle_preserves_chemical_diagnosis_and_diagnostics():
    error = chemical()
    error.diagnostics["attempts"] = [{"return_code": -1}]
    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, audited.PreparationError)
    assert restored.failure_class == "chemical_rejection"
    assert restored.reason_code == error.reason_code and restored.stage == error.stage
    assert restored.diagnostics == error.diagnostics


def test_pickle_cannot_promote_dropped_unknown_cause():
    error = chemical()
    error.__cause__ = RuntimeError("upstream model initialization")
    restored = pickle.loads(pickle.dumps(error))
    assert restored.__cause__ is None  # Standard exception transport omits it.
    assert restored.failure_class == "infrastructure_or_unclassified"
    assert restored._transport_diagnosis["exception_chain"][1]["type"] == "RuntimeError"
    assert pickle.loads(pickle.dumps(restored)).failure_class == "infrastructure_or_unclassified"


@pytest.mark.parametrize(
    "code,stage",
    [
        ("specified_tetrahedral_mismatch", "stereo_validation"),
        ("pdbqt_element_mismatch", "serialization"),
        ("pdbqt_partial_charge_sum_mismatch", "serialization"),
        ("nonfinite_generated_geometry", "optimization"),
        ("meeko_writer_failure", "serialization"),
    ],
)
def test_invalid_generated_output_is_not_input_rejection(code, stage):
    error = PreparationError("Invalid generated result", reason_code=code, stage=stage)
    assert code not in CHEMICAL_REJECTION_STAGES
    assert error.failure_class == "infrastructure_or_unclassified"


def test_actual_invalid_input_uses_explicit_reason():
    with pytest.raises(PreparationError) as caught:
        audited.prepare_ligand_result("not-a-smiles", name="invalid")
    assert caught.value.failure_class == "chemical_rejection"
    assert caught.value.reason_code == "invalid_input_graph"


@pytest.mark.parametrize(
    "smiles,policy,reason",
    [
        ("CCO.CCCC", "strict", "multifragment_disallowed"),
        ("CCCC.CCCN", "known_salts", "ambiguous_parent"),
        ("CCCC.[Cu+2]", "known_salts", "unknown_companion_fragment"),
    ],
)
def test_actual_parent_policy_exclusions_are_typed(smiles, policy, reason):
    with pytest.raises(PreparationError) as caught:
        select_parent(Chem.MolFromSmiles(smiles), policy)
    assert caught.value.reason_code == reason and caught.value.failure_class == "chemical_rejection"


def test_config_and_override_errors_remain_unclassified():
    for call in (
        lambda: select_parent(Chem.MolFromSmiles("CCO"), "invented"),
        lambda: select_parent(Chem.MolFromSmiles("CCO"), parent_override="CCO"),
        lambda: audited.prepare_ligand_result("CCO", name="x", seed=-1),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        assert preparation_failure(caught.value)["failure_class"] == "infrastructure_or_unclassified"


def test_explicit_embedding_return_exhaustion_is_typed(monkeypatch):
    monkeypatch.setattr(audited.AllChem, "EmbedMolecule", lambda *args, **kwargs: -1)
    with pytest.raises(PreparationError) as caught:
        audited.prepare_ligand_result("CCO", name="x")
    assert caught.value.reason_code == "bounded_embedding_exhausted"
    assert caught.value.failure_class == "chemical_rejection"
    assert len(caught.value.diagnostics["embedding_attempts"]) == 3


def test_raised_embedding_exception_is_not_return_code_exhaustion(monkeypatch):
    def broken(*args, **kwargs):
        raise MemoryError("allocation")

    monkeypatch.setattr(audited.AllChem, "EmbedMolecule", broken)
    with pytest.raises(MemoryError) as caught:
        audited.prepare_ligand_result("CCO", name="x")
    assert preparation_failure(caught.value)["failure_class"] == "infrastructure_or_unclassified"


def test_actual_parameter_exclusion_is_typed(monkeypatch):
    monkeypatch.setattr(audited.AllChem, "MMFFHasAllMoleculeParams", lambda *args: False)
    monkeypatch.setattr(audited.AllChem, "UFFHasAllMoleculeParams", lambda *args: False)
    with pytest.raises(PreparationError) as caught:
        audited.prepare_ligand_result("CCO", name="x")
    assert caught.value.reason_code == "forcefield_parameters_unavailable"
    assert caught.value.failure_class == "chemical_rejection"


def test_meeko_exception_wrapper_preserves_infrastructure(monkeypatch):
    class BrokenPreparation:
        def __init__(self, **kwargs):
            pass

        def prepare(self, *args):
            raise RuntimeError("model import/setup failure")

    monkeypatch.setattr(audited, "MoleculePreparation", BrokenPreparation)
    with pytest.raises(PreparationError) as caught:
        audited.prepare_ligand_result("CCO", name="x")
    assert caught.value.reason_code == "meeko_preparation_exception"
    assert caught.value.stage == "meeko_preparation"
    assert caught.value.failure_class == "infrastructure_or_unclassified"
    assert isinstance(caught.value.__cause__, RuntimeError)
