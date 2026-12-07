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

## Bundled 4WKQ example

For the saved 4WKQ poses, use `Data/testcase/post/4WKQ/receptor/4WKQ.pdb`.
The original docking receptor has distorted backbone coordinates at the chain
break between Asp984 and Met1007. The profiling receptor preserves this break
and uses the deposited chain A residue numbers.

To reproduce the preparation, start with the [deposited 4WKQ PDB](https://files.rcsb.org/download/4WKQ.pdb).
Keep chain A `ATOM` records with a blank alternate-location identifier or
conformer A, clear the retained alternate-location identifiers, and end the
file with `TER` and `END`. This selects the same 296 standard residues as
the example's docking receptor. It excludes waters, the bound ligand and
the modified cysteine (CSX A797). Contacts with CSX A797 are outside this
example's scope.

Pass this protein-only file to `prepare_profiling_receptor` with
`chain="A", pH=7.4, threads=2, seed=42`. The helper preserves all 2,310
selected heavy-atom coordinates and writes the bonds used for profiling.
