"""Synthetic evidence/exception controls; no molecules or engines are run."""

import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

from prodock.dock.runtime import file_digest
from prodock.dock.failure_contract import (
    ChemicalRejection,
    diagnosed_rejection,
    finalize_outcome,
    record_exception,
    preparation_failure_issuer,
)


def descriptor(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_digest(path)}


class FailureContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "input.txt"
        self.input.write_text("synthetic frozen graph")
        self.source = self.root / "errors.py"
        self.source.write_text(
            "CHEMICAL_REJECTION_STAGES ="
            " MappingProxyType({'synthetic_declared_rejection':'synthetic_preparation_stage'})\n"
            "FAILURE_SCHEMA='prodock.preparation.failure.v1'\n"
        )
        for name in ("audited.py", "policy.py", "prep.py"):
            (self.root / name).write_text("# synthetic producer source")
        self.proof = self.root / "proof.json"
        self.proof.write_text('{"synthetic_control": true}')
        self.request = {
            "request_id": "one:17",
            "parent_id": "one",
            "complex_id": "complex",
            "seed": 17,
            "states": {
                "state": {"graph_reference": descriptor(self.input), "ligand_pdbqt": descriptor(self.input)}
            },
            "failure_issuers": [preparation_failure_issuer(self.source)],
        }

    def tearDown(self):
        self.temp.cleanup()

    def diagnosis(self):
        path = self.root / "diagnosis.json"
        self.proof.write_text(
            json.dumps({
                "typed_failure": self.typed_failure(),
                "request_id": self.request["request_id"],
                "parent_id": self.request["parent_id"],
                "input": descriptor(self.input),
                "issuer_source": descriptor(self.source),
                "producer_sources": self.request["failure_issuers"][0]["producer_sources"],
            })
        )
        path.write_text(
            json.dumps({
                "schema": "prodock.parent_rejection.v1",
                "failure_class": "chemical_rejection",
                "request_id": self.request["request_id"],
                "parent_id": self.request["parent_id"],
                "stage": "input_preparation",
                "reason_code": "synthetic_declared_rejection",
                "input": descriptor(self.input),
                "producer_stage": "synthetic_preparation_stage",
                "issuer_source": descriptor(self.source),
                "producer_sources": self.request["failure_issuers"][0]["producer_sources"],
                "producer_evidence": descriptor(self.proof),
                "evidence": [descriptor(self.proof)],
            })
        )
        return descriptor(path)

    def typed_failure(self):
        return {
            "schema": "prodock.preparation.failure.v1",
            "failure_class": "chemical_rejection",
            "reason_code": "synthetic_declared_rejection",
            "stage": "synthetic_preparation_stage",
            "repeated_exception_reference": False,
            "exception_chain": [{
                "module": "prodock.preprocess.ligand.errors",
                "type": "PreparationError",
                "declared_failure_class": "chemical_rejection",
                "reason_code": "synthetic_declared_rejection",
                "stage": "synthetic_preparation_stage",
            }],
        }

    def test_error_text_cannot_create_molecular_failure(self):
        for exc in (
            ValueError("Invalid/empty SMILES"),
            OSError("No space"),
            FileNotFoundError("model"),
            RuntimeError("CUDA device unavailable"),
            TimeoutError("deadline"),
            subprocess.TimeoutExpired("engine", 1),
        ):
            with self.subTest(kind=type(exc).__name__):
                row = {}
                record_exception(row, exc, self.request)
                finalize_outcome(row, self.request)
                self.assertEqual(row["failure_class"], "infrastructure_or_unclassified")
                self.assertFalse(row["terminal"])
                self.assertFalse(row["invocation_valid"])

    def test_explicit_diagnosis_binds_parent_input_source_and_evidence(self):
        item = self.diagnosis()
        row = {}
        record_exception(row, ChemicalRejection(item), self.request)
        self.assertEqual(row["failure_class"], "chemical_rejection")
        self.assertTrue(row["terminal"])
        self.assertTrue(row["invocation_valid"])
        self.assertEqual(len(row["failure_evidence"]), 8)
        other = {**self.request, "parent_id": "other"}
        with self.assertRaises(ValueError):
            diagnosed_rejection(item, other)
        self.proof.write_text("mutated evidence")
        row = {}
        record_exception(row, ChemicalRejection(item), self.request)
        self.assertFalse(row["terminal"])
        self.assertEqual(row["failure_class"], "infrastructure_or_unclassified")

    def test_claimed_rejection_without_receipt_and_timeout_stay_nonterminal(self):
        for row in (
            {"status": "failed", "failure_class": "chemical_rejection"},
            {"status": "timeout", "error": "search budget expired"},
            {"status": "unsupported"},
        ):
            finalize_outcome(row, self.request)
            self.assertFalse(row["terminal"])
        success = {"status": "success"}
        finalize_outcome(success, self.request)
        self.assertTrue(success["terminal"])

    def test_unfrozen_issuer_unregistered_reason_and_arbitrary_evidence_are_rejected(self):
        item = self.diagnosis()
        with self.assertRaisesRegex(ValueError, "pre-frozen"):
            diagnosed_rejection(item, {**self.request, "failure_issuers": []})
        data = json.loads(Path(item["path"]).read_text())
        data["reason_code"] = "unregistered"
        Path(item["path"]).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            diagnosed_rejection(descriptor(item["path"]), self.request)
        item = self.diagnosis()
        data = json.loads(Path(item["path"]).read_text())
        self.proof.write_text('{"arbitrary":"hashed text is not a typed diagnosis"}')
        data["producer_evidence"] = descriptor(self.proof)
        data["evidence"] = [descriptor(self.proof)]
        Path(item["path"]).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Typed producer"):
            diagnosed_rejection(descriptor(item["path"]), self.request)

    def test_exact_typed_preparation_producer_is_bridged_without_message_inference(self):
        module = types.ModuleType("prodock.preprocess.ligand.errors")
        module.__file__ = str(self.source)
        module.PreparationError = type("PreparationError", (ValueError,), {})
        module.preparation_failure = lambda exc: self.typed_failure()
        with patch.dict("sys.modules", {module.__name__: module}):
            row = {}
            record_exception(
                row,
                module.PreparationError("message is not interpreted"),
                self.request,
                diagnosis_directory=self.root / "typed",
            )
            self.assertEqual(row["failure_class"], "chemical_rejection")
            self.assertTrue(row["terminal"])
            self.assertEqual(
                diagnosed_rejection(row["failure_diagnosis"], self.request)["producer_stage"],
                "synthetic_preparation_stage",
            )
            row = {}
            untyped = ValueError("same text")
            untyped.failure_class = "chemical_rejection"
            record_exception(row, untyped, self.request, diagnosis_directory=self.root / "not-typed")
            self.assertEqual(row["failure_class"], "infrastructure_or_unclassified")

    def test_typed_no_artifact_rejection_binds_original_raw_smiles_record(self):
        record = self.root / "raw.json"
        record.write_text(
            json.dumps({
                "schema": "prodock.raw_parent_input.v1",
                "request_id": self.request["request_id"],
                "parent_id": self.request["parent_id"],
                "smiles": "synthetic invalid input",
            })
        )
        request = {
            **self.request,
            "states": {},
            "smiles": "synthetic invalid input",
            "raw_input_record": descriptor(record),
        }
        module = types.ModuleType("prodock.preprocess.ligand.errors")
        module.__file__ = str(self.source)
        module.PreparationError = type("PreparationError", (ValueError,), {})
        module.preparation_failure = lambda exc: self.typed_failure()
        with patch.dict("sys.modules", {module.__name__: module}):
            row = {}
            record_exception(
                row, module.PreparationError("opaque"), request, diagnosis_directory=self.root / "raw-failure"
            )
        self.assertEqual(row["failure_class"], "chemical_rejection")
        self.assertTrue(row["terminal"])
        with self.assertRaisesRegex(ValueError, "Raw parent"):
            diagnosed_rejection(row["failure_diagnosis"], {**request, "smiles": "different input"})
