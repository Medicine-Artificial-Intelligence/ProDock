# CPU preparation and docking overlap

`pipeline_streaming=True` allows prepared ligands to start docking while other
ligands are still being prepared. This is optional; the default pipeline retains
its existing sequence. The chemistry recipe, seeds, search settings and original
input identifiers remain unchanged.

```python
pipeline = ProDockPipeline(
    project_dir,
    engines=["gnina"],
    cpu=1,
    n_jobs=4,
    ligand_workers=2,
    ligand_embedding_workers=2,
    ligand_output_format="sdf",
    docking_output_format="sdf",
    pipeline_streaming=True,
    engine_options={"gnina": {"no_gpu": True, "cnn_scoring": "none"}},
    docking_execution={"cpu_budget": 4, "ordered": True},
)
```

The example reserves one shared allocation of four CPUs. Preparation and docking
share one process pool, and each task holds its native CPU reservation until it
finishes. Ready docking work takes priority. Results retain canonical campaign
order; failures and inputs excluded by engine readiness remain in the ledger.

The initial implementation supports raw ligand records, the supplied chemical
state, audited robust preparation, and independent CPU Vina-family/GNINA tasks.
Unsupported GPU, state-enumeration or execution settings raise an explicit error.

`docking_output_format="sdf"` is separately available for Smina/GNINA. The default
remains `"pdbqt"`. Native SDF loading preserves molecules and their properties;
finite `minimizedAffinity`, `CNNscore`, `CNNaffinity` and `CNN_VS` values are also
stored in `score_data` for database queries. Missing CNN fields are not invented.
Incomplete records, nonfinite coordinates/affinity and files changed during
loading are rejected.

The `.streaming` directory retains the parent/task declaration, preparation
receipts and docking checkpoint. Verified preparations and completed docking can
be resumed. Input, recipe or source changes require a new project or
`run_namespace`. Uncertified owned remnants are quarantined rather than reused.
An advisory lock prevents concurrent coordinators from owning the same project.

`WorkflowTiming` reports the overlap as one
`preparation_docking_overlapped` wall-time stage. Do not sum overlapping task
durations. Submitted-task timings include queue/startup costs and are not CPU
time. Execution records and their hash are retained in database run provenance.

Native qualification retained all six control inputs, reproduced 198 poses for
the four ready ligands, and verified interruption/resume against unchanged
scientific payloads. This is correctness evidence; full-workload performance
measurements determine whether streaming improves throughput on a given setup.
