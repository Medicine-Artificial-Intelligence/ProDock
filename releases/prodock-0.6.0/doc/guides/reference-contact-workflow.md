# Reference contact comparisons

Supply `interaction_reference_poses` to `ProDockPipeline.extract_interactions`,
`ProDockPipeline.run`, or `prodock`. This optional DataFrame must contain exactly
one explicitly selected reference pose per receptor, with `receptor_id`,
`ligand_id`, `engine`, `pose_rank`, and an RDKit `mol` with coordinates in that
receptor's frame. Supply prepared reference chemistry; this option performs no
alignment or reference-ligand preparation. The same profiling receptor and
interaction settings are used for references and candidates.

```python
interaction_result, receptors = pipeline.extract_interactions(
    poses=pose_df,
    receptor_specs=receptor_specs,
    interaction_receptor_pdb_by_id=profiling_receptors,
    interaction_reference_poses=reference_pose_df,
    interaction_ultra_safe=False,
    batch_size=100,
    n_jobs=1,
)
comparison = interaction_result.contact_comparison_df
```

Every supplied candidate pose is compared. Select a pose policy explicitly for
compound-level analysis (for example, engine rank 1); avoid choosing a pose after
seeing which gives the most reference contacts. Reference poses are profiled
separately and never added to the docked candidate table.

Comparison features are `(protein residue, interaction type)` pairs. Shared,
absent-reference, and additional-candidate pairs are listed separately. Repeated
atom-level events do not inflate pair counts. Original event records preserve
atom indices, distances and angles for inspection. Reference events, molecular
hashes and profiling settings are recorded in run provenance. Comparisons are
stored in `pose_metadata.contact_comparison` when the pipeline writes SQLite.

A successful empty profile establishes measured absence; failed reference or
candidate profiling makes the comparison unavailable. This API compares against
the same receptor, so it does not infer correspondence across different receptor
structures or substitutions. A missing receptor region remains outside the
observed structural scope.

Jaccard and reference recall are descriptors, not affinity scores. Additional
contacts can lower Jaccard despite preserving all reference interactions. Recall
and pocket coverage may favor larger molecules. No automatic ranking or
candidate rejection is performed. Use declared score/pose-quality criteria and
justified mechanistic interaction predicates, then inspect additional contacts.

A geometric neighborhood (e.g., residues within 5 angstroms of a reference) is
not a detected reference fingerprint. The existing `summarize_contact_coverage`
helper remains an explicit, separate analysis with a frozen pocket, mapped
residue availability and missingness bounds. It does not construct pockets or
replace candidate selection with coverage ranking.
