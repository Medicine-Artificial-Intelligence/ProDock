"""Scientific terminal failures require an explicit, input-bound diagnosis.

No engine stderr text, exception message or generic preparation exception is
used to infer chemistry. Unclassified execution failures remain retryable.
"""

from __future__ import annotations
import ast
import json
from pathlib import Path
import subprocess
import sys

from .runtime import atomic_json, file_digest


class ChemicalRejection(ValueError):
    """A producer supplied a separately persisted molecular diagnosis receipt."""

    def __init__(self, diagnosis):
        super().__init__("Explicit molecular rejection diagnosis supplied")
        self.diagnosis = diagnosis


class CaseInfrastructureFailure(RuntimeError):
    """Evidence was persisted, but this invocation cannot complete science."""


def _checked(item):
    path = Path(item["path"]).expanduser().resolve()
    if not path.is_file() or file_digest(path) != item["sha256"]:
        raise ValueError("Molecular diagnosis dependency is absent or changed")
    return path


def preparation_failure_issuer(path):
    """Freeze the central registry literally, without molecular imports."""
    path = Path(path).resolve()
    tree = ast.parse(path.read_text())
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name not in {"CHEMICAL_REJECTION_STAGES", "FAILURE_SCHEMA"}:
            continue
        if name in values:
            raise ValueError("Ambiguous preparation failure registry")
        value = node.value
        if name == "CHEMICAL_REJECTION_STAGES":
            if (
                not isinstance(value, ast.Call)
                or not isinstance(value.func, ast.Name)
                or value.func.id != "MappingProxyType"
                or len(value.args) != 1
                or value.keywords
            ):
                raise ValueError("Failure registry must be a literal MappingProxyType")
            value = value.args[0]
        values[name] = ast.literal_eval(value)
    stages = values.get("CHEMICAL_REJECTION_STAGES")
    if (
        values.get("FAILURE_SCHEMA") != "prodock.preparation.failure.v1"
        or not isinstance(stages, dict)
        or not stages
        or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in stages.items())
    ):
        raise ValueError("Unrecognized central preparation failure registry")
    source_files = [path.parent / name for name in ("errors.py", "audited.py", "policy.py", "prep.py")]
    if path.name != "errors.py" or any(not item.is_file() for item in source_files):
        raise ValueError("Freeze all four central preparation producer sources")
    return {
        "issuer_source": {"path": str(path), "sha256": file_digest(path)},
        "producer_sources": [{"path": str(item), "sha256": file_digest(item)} for item in source_files],
        "producer_type": "prodock.preprocess.ligand.errors.PreparationError",
        "producer_schema": values["FAILURE_SCHEMA"],
        "reason_codes_by_stage": {
            stage: sorted(code for code, value in stages.items() if value == stage)
            for stage in sorted(set(stages.values()))
        },
    }


def _producer_valid(failure, policy, depth=0):
    if (
        not isinstance(failure, dict)
        or depth > 16
        or failure.get("schema") != policy["producer_schema"]
        or failure.get("failure_class") != "chemical_rejection"
        or failure.get("repeated_exception_reference") is not False
        or failure.get("reason_code") not in policy["reason_codes_by_stage"].get(failure.get("stage"), [])
        or not isinstance(failure.get("exception_chain"), list)
        or not failure["exception_chain"]
    ):
        return False
    for item in failure["exception_chain"]:
        if (
            not isinstance(item, dict)
            or f"{item.get('module')}.{item.get('type')}" != policy["producer_type"]
            or item.get("declared_failure_class") != "chemical_rejection"
            or item.get("reason_code") not in policy["reason_codes_by_stage"].get(item.get("stage"), [])
        ):
            return False
        if item.get("transport_diagnosis") and not _producer_valid(item["transport_diagnosis"], policy, depth + 1):
            return False
    first = failure["exception_chain"][0]
    return (first["reason_code"], first["stage"]) == (failure["reason_code"], failure["stage"])


def diagnosed_rejection(item, request):
    data = json.loads(_checked(item).read_text())
    if (
        data.get("schema") != "prodock.parent_rejection.v1"
        or data.get("failure_class") != "chemical_rejection"
        or data.get("request_id") != request["request_id"]
        or data.get("parent_id") != request["parent_id"]
        or data.get("stage") != "input_preparation"
        or not isinstance(data.get("reason_code"), str)
        or not data["reason_code"]
        or not data.get("evidence")
    ):
        raise ValueError("Molecular rejection diagnosis is incomplete or belongs to another parent")
    issuers = request.get("failure_issuers", [])
    matching = [policy for policy in issuers if policy.get("issuer_source") == data.get("issuer_source")]
    if len(matching) != 1:
        raise ValueError("Molecular rejection issuer was not uniquely pre-frozen for this request")
    policy = matching[0]
    expected_policy = preparation_failure_issuer(_checked(data["issuer_source"]))
    if any(policy.get(key) != value for key, value in expected_policy.items()):
        raise ValueError("Pre-frozen failure policy differs from its exact central source registry")
    if data.get("producer_sources") != policy["producer_sources"]:
        raise ValueError("Molecular rejection lacks all pre-frozen producer source bindings")
    if data["reason_code"] not in policy["reason_codes_by_stage"].get(data.get("producer_stage"), []):
        raise ValueError("Unregistered molecular rejection reason/stage")
    states = [request, request.get("raw_input_state", {}), *request.get("states", {}).values()]
    inputs = [
        state[key]
        for state in states
        for key in ("ligand_pdbqt", "ligand_sdf", "graph_reference")
        if isinstance(state.get(key), dict)
    ]
    raw_record = request.get("raw_input_record")
    if isinstance(raw_record, dict):
        inputs.append(raw_record)
    if data.get("input") not in inputs:
        raise ValueError("Molecular rejection diagnosis does not bind a frozen ligand input")
    if data["input"] == raw_record:
        raw = json.loads(_checked(raw_record).read_text())
        if (
            raw.get("schema") != "prodock.raw_parent_input.v1"
            or raw.get("request_id") != request["request_id"]
            or raw.get("parent_id") != request["parent_id"]
            or not isinstance(request.get("smiles"), str)
            or raw.get("smiles") != request["smiles"]
        ):
            raise ValueError("Raw parent input record differs from frozen request IDs/SMILES")
    for evidence in [data["input"], data["issuer_source"], *data["producer_sources"], *data["evidence"]]:
        _checked(evidence)
    if data.get("producer_evidence") not in data["evidence"]:
        raise ValueError("Molecular rejection lacks typed producer evidence")
    produced = json.loads(_checked(data["producer_evidence"]).read_text())
    if (
        any(
            produced.get(key) != data[key]
            for key in ("request_id", "parent_id", "input", "issuer_source", "producer_sources")
        )
        or not _producer_valid(produced.get("typed_failure", {}), policy)
        or produced["typed_failure"]["reason_code"] != data["reason_code"]
        or produced["typed_failure"]["stage"] != data["producer_stage"]
    ):
        raise ValueError("Typed producer evidence does not establish this registered request rejection")
    return data


def _typed_preparation_diagnosis(exc, request, directory):
    """Bridge the central producer type without importing molecular packages."""
    module = sys.modules.get("prodock.preprocess.ligand.errors")
    cls = getattr(module, "PreparationError", None)
    if cls is None or not isinstance(exc, cls):
        return None
    failure = module.preparation_failure(exc)
    if (
        failure.get("schema") != "prodock.preparation.failure.v1"
        or failure.get("failure_class") != "chemical_rejection"
    ):
        return None
    states = [request.get("raw_input_state", {}), *request.get("states", {}).values(), request]
    ligand = next(
        (
            state[key]
            for state in states
            for key in ("graph_reference", "ligand_sdf", "ligand_pdbqt")
            if isinstance(state.get(key), dict)
        ),
        None,
    )
    if ligand is None and isinstance(request.get("raw_input_record"), dict):
        ligand = request["raw_input_record"]
    if ligand is None:
        raise ValueError("Typed preparation rejection lacks a frozen ligand input binding")
    _checked(ligand)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = {"path": str(Path(module.__file__).resolve()), "sha256": file_digest(module.__file__)}
    producer_sources = preparation_failure_issuer(module.__file__)["producer_sources"]
    evidence_path = directory / "producer-failure.json"
    atomic_json(
        evidence_path,
        {
            "typed_failure": failure,
            "request_id": request["request_id"],
            "parent_id": request["parent_id"],
            "input": ligand,
            "issuer_source": source,
            "producer_sources": producer_sources,
        },
    )
    diagnosis_path = directory / "diagnosis.json"
    atomic_json(
        diagnosis_path,
        {
            "schema": "prodock.parent_rejection.v1",
            "failure_class": "chemical_rejection",
            "request_id": request["request_id"],
            "parent_id": request["parent_id"],
            "stage": "input_preparation",
            "producer_stage": failure["stage"],
            "reason_code": failure["reason_code"],
            "input": ligand,
            "issuer_source": source,
            "producer_sources": producer_sources,
            "producer_evidence": {"path": str(evidence_path), "sha256": file_digest(evidence_path)},
            "evidence": [{"path": str(evidence_path), "sha256": file_digest(evidence_path)}],
        },
    )
    return {"path": str(diagnosis_path), "sha256": file_digest(diagnosis_path)}


def record_exception(row, exc, request, *, diagnosis_directory=None):
    if not isinstance(exc, ChemicalRejection) and diagnosis_directory is not None:
        try:
            item = _typed_preparation_diagnosis(exc, request, diagnosis_directory)
            if item is not None:
                exc = ChemicalRejection(item)
        except Exception as invalid:
            exc = invalid
    if isinstance(exc, ChemicalRejection):
        try:
            diagnosis = diagnosed_rejection(exc.diagnosis, request)
        except Exception as invalid:
            exc = invalid
        else:
            row.update(
                status="failed",
                failure_class="chemical_rejection",
                failure_diagnosis=exc.diagnosis,
                reason_code=diagnosis["reason_code"],
                terminal=True,
                invocation_valid=True,
                failure_evidence=[
                    exc.diagnosis,
                    diagnosis["input"],
                    diagnosis["issuer_source"],
                    *diagnosis["producer_sources"],
                    *diagnosis["evidence"],
                ],
                error="Diagnosed molecular rejection: " + diagnosis["reason_code"],
            )
            return
    row.update(
        status="timeout" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "failed",
        failure_class="infrastructure_or_unclassified",
        terminal=False,
        invocation_valid=False,
        error=f"{type(exc).__name__}: {exc}",
    )


def finalize_outcome(row, request):
    """Normalize adapter rows before publication; never infer from error text."""
    if row.get("status") == "success":
        row.update(failure_class=None, terminal=True, invocation_valid=True)
    elif row.get("status") == "unsupported":
        row.update(failure_class="unsupported", terminal=False, invocation_valid=True)
    elif row.get("failure_class") == "chemical_rejection" and row.get("failure_diagnosis"):
        record_exception(row, ChemicalRejection(row["failure_diagnosis"]), request)
    else:
        row.update(failure_class="infrastructure_or_unclassified", terminal=False, invocation_valid=False)
        if not row.get("error"):
            row["error"] = "No diagnosed molecular outcome for this invocation"
    return row
