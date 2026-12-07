"""Explicit preparation failure classes; messages never establish chemistry evidence.

Callers must separately bind a diagnosis to their exact request, input and source.
A recognized chemical rejection describes exclusion by the declared preparation
protocol, not biological invalidity. Unknown causes and invalid generated output
remain infrastructure_or_unclassified.
"""

from types import MappingProxyType


CHEMICAL_REJECTION_STAGES = MappingProxyType(
    {
        "invalid_input_graph": "input_parsing",
        "multifragment_disallowed": "parent_selection",
        "ambiguous_parent": "parent_selection",
        "unknown_companion_fragment": "parent_selection",
        "bounded_embedding_exhausted": "embedding",
        "forcefield_parameters_unavailable": "parameterization",
    }
)
FAILURE_SCHEMA = "prodock.preparation.failure.v1"


class PreparationError(ValueError):
    """ValueError-compatible failure with a conservative, explicit diagnosis.

    ``failure_class`` is evaluated from the whole cause/context chain. Merely
    supplying a known reason code does not opt into chemical classification.
    Legacy ``PreparationError(message, diagnostics=...)`` remains unclassified.
    """

    def __init__(
        self,
        message,
        *,
        diagnostics=None,
        failure_class="infrastructure_or_unclassified",
        reason_code="unclassified_preparation_error",
        stage="unknown",
    ):
        super().__init__(message)
        self.diagnostics = diagnostics if diagnostics is not None else {}
        self._declared_failure_class = failure_class
        self.reason_code = reason_code
        self.stage = stage

    @property
    def failure_class(self):
        return preparation_failure(self)["failure_class"]

    def __reduce__(self):
        # Python exception transport drops __cause__/__context__. Snapshot the
        # effective class first so worker transport can never promote an unknown
        # chained failure into a chemical rejection.
        diagnosis = preparation_failure(self)
        return (
            _restore_preparation_error,
            (str(self), self.diagnostics, diagnosis["failure_class"], self.reason_code, self.stage, diagnosis),
        )


def _restore_preparation_error(message, diagnostics, failure_class, reason_code, stage, diagnosis):
    error = PreparationError(
        message, diagnostics=diagnostics, failure_class=failure_class, reason_code=reason_code, stage=stage
    )
    error._transport_diagnosis = diagnosis
    return error


def preparation_failure(error):
    """Return JSON-compatible classification without inferring from error text.

    Only exact registered PreparationError instances with registered stages may
    establish a protocol rejection. Every actual cause and context is visited;
    unknown exceptions, including suppressed context, block that classification.
    No request/source binding is invented here: persist those at the call site.
    """
    pending = [error]
    seen = set()
    chain = []
    recognized = True
    cycle = False
    while pending:
        item = pending.pop()
        if id(item) in seen:
            cycle = True
            continue
        seen.add(id(item))
        typed = type(item) is PreparationError
        declared = getattr(item, "_declared_failure_class", None) if typed else None
        reason = item.reason_code if typed else "unclassified_exception"
        stage = item.stage if typed else "unknown"
        valid = (
            typed
            and declared == "chemical_rejection"
            and isinstance(reason, str)
            and CHEMICAL_REJECTION_STAGES.get(reason) == stage
        )
        recognized = recognized and valid
        row = {
            "type": type(item).__name__,
            "module": type(item).__module__,
            "message": str(item),
            "reason_code": reason,
            "stage": stage,
            "declared_failure_class": declared or "infrastructure_or_unclassified",
            "errno": getattr(item, "errno", None),
        }
        if typed and hasattr(item, "_transport_diagnosis"):
            row["transport_diagnosis"] = item._transport_diagnosis
        chain.append(row)
        cause, context = item.__cause__, item.__context__
        if context is not None and context is not cause:
            pending.append(context)
        if cause is not None:
            pending.append(cause)
    recognized = recognized and not cycle
    first = chain[0]
    return {
        "schema": FAILURE_SCHEMA,
        "failure_class": "chemical_rejection" if recognized else "infrastructure_or_unclassified",
        "reason_code": first["reason_code"],
        "stage": first["stage"],
        "exception_chain": chain,
        "repeated_exception_reference": cycle,
        "binding_scope": "Caller must persist exact input/request/source/evidence bindings",
    }
