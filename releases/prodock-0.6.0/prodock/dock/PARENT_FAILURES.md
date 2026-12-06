# Parent outcome validity

The parent outcome format records one result per request. `success` is
terminal. A failed request is terminal only when `failure_class` is
`chemical_rejection` and its explicit diagnosis validates. Unknown exceptions,
missing files/models/devices, unclassified native exit codes, timeouts and
unqualified input contracts are `infrastructure_or_unclassified`, with
`terminal:false` and `invocation_valid:false`. Their rows and evidence are
published before the case exits nonzero. They cannot be recovered as completed
science. Unsupported methods remain explicit, nonterminal dispositions.

Neither exception text nor engine stderr establishes molecular rejection.
The first supported typed producer is the exact central
`prodock.preprocess.ligand.errors.PreparationError`, through
`preparation_failure()`. Its registered reason/stage registry and all cause,
context and transport classifications must agree. This requires a newly
qualified candidate containing the typed producer; old preparation receipts
and generic historical errors remain unclassified.

Before predicting, the registry/configuration freezes `failure_issuers`.
`preparation_failure_issuer(errors_py)` reads the literal central registry with
AST and returns this policy without importing molecular packages:

* `issuer_source`: path/SHA256 of `errors.py`.
* `producer_sources`: path/SHA256 of `errors.py`, `audited.py`, `policy.py`, and
  `prep.py`, in that order.
* `producer_type`: `prodock.preprocess.ligand.errors.PreparationError`.
* `producer_schema`: `prodock.preparation.failure.v1`.
* `reason_codes_by_stage`: the exact registered mapping, with sorted code lists.

This policy belongs to the exact qualified candidate and is copied into each
case configuration and assessment request. All source descriptors are frozen
session dependencies. No issuer policy means no accepted chemical failure.
Do not modify existing frozen plans; generate a new registry/plan version.

The parent diagnosis schema is `prodock.parent_rejection.v1`. It contains
`failure_class`, exact `request_id` and `parent_id`, `stage=input_preparation`,
the original `producer_stage` and registered `reason_code`, `input` (a frozen
ligand graph/SDF/PDBQT descriptor), `issuer_source`, `producer_sources`,
`producer_evidence` and an `evidence` descriptor list. The producer-evidence
JSON binds the same request/input/sources and its full `typed_failure` record.
Every chain entry must be the declared typed producer with registered codes;
unknown, repeated or contradictory transported exceptions invalidate it.

For a rejection that produces no graph artifact, `input` may instead be the
pre-frozen `request.raw_input_record` descriptor. That JSON must have schema
`prodock.raw_parent_input.v1` and exactly match `request_id`, `parent_id`, and
the request's original `smiles` string. An empty/invalid SMILES can therefore
retain a typed input-parsing diagnosis without manufacturing a molecule or
silently substituting a prepared state. New request freezes must create this
record before execution; existing frozen inputs are not rewritten.

The result row records `failure_diagnosis` and every dependency in
`failure_evidence`, so completion recovery checks underlying evidence bytes as
well as the containing JSON. `diagnosed_rejection(descriptor, request)` verifies
these bindings and the pre-frozen issuer policy. It cannot infer a chemical
failure from arbitrary hashed text or a nonempty reason string. Native engines
without a separately implemented typed producer remain unclassified on failure.

These contracts have synthetic tests. Actual preparation chemistry and new
engine outcomes remain subject to Slurm qualification and independent assessment.
