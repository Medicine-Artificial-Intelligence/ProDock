# Candidate scheduling modes

`ProDockPipeline(..., execution_mode="auto")` and `prodock(..., execution_mode="auto")`
request automatic scheduling. In this candidate, omission remains sequential.
The CPU overlap qualification gate is not yet passed, so auto currently uses the
compatible sequential route and records `cpu_overlap_qualification_pending`.
Prepared ligand directories go directly to validation/docking without preparation.

`execution_mode="sequential"` explicitly disables overlap.
`execution_mode="streaming"` explicitly requests supported CPU overlap. Unsupported
streaming combinations fail before receptor or ligand computation. Supplied-state
preparation, supported CPU engines, CPU-only GNINA settings, valid execution
options, and sufficient allocation are required. No engine, seed, chemistry,
search effort, or pose-count substitution occurs.

The legacy `pipeline_streaming=False/True` arguments mean sequential/streaming.
Matching explicit modes are allowed. Conflicting values, including auto with an
explicit boolean, are errors. Explicit `None` remains invalid.

`execution-route.json` records requested mode, resolved route, reason, scheduler
version, input kind and resources. Database run provenance includes the same
record. Changing the recorded route, input kind or scheduler version requires a
new project or `run_namespace`; no checkpoint migration is implied.

The candidate includes the isolated feeder-capacity reservation correction.
Dynamic retry reservations, automatic overlap eligibility, GPU overlap, and
state-enumeration overlap remain gated on separate implementation and validation.
