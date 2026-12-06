# Explicit preparation for interaction profiling

Docking PDB/PDBQT files can contain only polar hydrogens. MDAnalysis bond-order
and charge inference requires complete explicit hydrogens. Reusing a docking
companion PDB for profiling can therefore fail or infer incorrect chemistry.
The default loader now explains conversion failures and preserves their cause.
It never suppresses sanitization or automatically changes preparation.

Use the explicit preparation helper when a protein-only receptor needs complete
hydrogens and chain-break connectivity:

```python
from prodock.postprocess.interaction.receptor_preparation import prepare_profiling_receptor

receipt = prepare_profiling_receptor(
    "retained-receptor.pdb", "new-profiling-preparation",
    chain="A", pH=7.4, threads=2, seed=42,
)
```

This uses the existing Amber14/PDBFixer preparation route, fixes observed heavy
atoms, prepares each observed segment with explicit termini, rebuilds hydrogens
at the declared pH, relaxes added atoms, and validates conversion. It may add
terminal or missing heavy atoms and changes hydrogen/protonation assignments.
These are explicit scientific preparation choices. Review applicability for your
system; validation of conversion does not establish biological correctness.
Missing loops are not modeled. Heterogens, multiple models and unresolved
alternate locations are rejected by this helper. Existing output is never replaced.

The output restores author chain/residue labels and keeps explicit connectivity.
`profiling-receptor.json` records settings, input/output hashes, segmentation,
atom mapping and observed-heavy-atom coordinate checks. Large artifacts should
remain on the compute cluster.

Supply that receptor separately from the docking receptor:

```python
result = pipeline.run(
    prepared_receptors=docking_receptors,
    ligand_dir="prepared-ligands",
    extract_interaction=True,
    interaction_receptor_pdb_by_id={"receptor-id": receipt["receptor_pdb"]},
    interaction_batch_size=100,
    interaction_ultra_safe=False,  # explicit single-worker batching
    interaction_n_jobs=1,
)
```

The same keyword is available on `prodock()` and `pipeline.extract_interactions()`.
It must match the complete receptor-ID set. Profiling input hashes and preparation
receipt settings are recorded in analysis provenance. With no explicit mapping,
the existing companion-PDB behavior remains.

For existing poses, call `extract_pose_table_interactions(poses, receptor_pdb_by_id)`
with the validated profiling-receptor path; no docking rerun is required.
With `fail_fast=False`, receptor-load failures now retain every affected pose,
report the failing stage and propagate unknown interaction state to storage.
With `fail_fast=True`, the pipeline preserves docked poses in the requested
database with failure metadata before re-raising and writes `profiling-failure.json`.
Failures are never accepted as valid empty contact profiles or cached successes.

The retained 2BTR_A input is a regression fixture for partial hydrogen coverage
and absent chain-break treatment. The correction has no PDB-ID special case.

The legacy `interaction_ultra_safe=True` default forces one pose per batch. Set
`interaction_ultra_safe=False` explicitly to honor `interaction_batch_size` and
worker settings. Use `interaction_n_jobs=1` for the qualified single-worker batch
route. No interaction definitions, geometry thresholds, molecular coordinates,
or selected docking settings are changed by this batching request.
