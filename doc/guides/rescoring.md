# Multiple-method pose rescoring

This optional interface scores existing poses without docking, fitting or
minimization. It is available in the unpublished development candidate
`0.5.0+review.20261119.3`. The earlier `GninaRescorer` and `prodock-rescore`
interfaces remain compatible.

## Implemented score outputs

| Method ID | Implementation | Better value | Interpretation |
|---|---|---|---|
| `gnina_cnnscore` | GNINA | Higher | Pose score, unitless |
| `gnina_cnnaffinity` | GNINA | Higher | Predicted affinity, pK |
| `gnina_affinity` | GNINA default empirical score | Lower | Empirical energy, kcal/mol |
| `vina` | Smina/GNINA `--scoring vina` | Lower | Vina energy |
| `vinardo` | Smina/GNINA `--scoring vinardo` | Lower | Vinardo energy |
| `ad4_scoring` | Smina/GNINA AD4-style function | Lower | AD4-style energy; not an AutoGrid-backed AutoDock4 run |
| `dkoes_fast` | Smina/GNINA | Lower | Dkoes fast empirical score |
| `dkoes_scoring` | Smina/GNINA | Lower | Dkoes empirical score |
| `dkoes_scoring_old` | Smina/GNINA | Lower | Legacy Dkoes score |
| `linf9` | Lin_F9 fork of Smina | Lower | LinF9 empirical energy |
| `rfscorevs` | RF-Score-VS standalone v1.0 binary, v2 model | Higher | Predicted affinity |
| `korp_pl` | KORP-PL | Lower | Knowledge-based potential |
| `convex_pl` | Convex-PL | Higher | Knowledge-based potential |
| `convex_plr` | Convex-PL `--regscore` | Higher | Regression score |

These are **14 score outputs, not 14 separate tools or independent predictors**.
GNINA's empirical output can duplicate Vina, and model variants share an engine.
Changing a model name does not add another tool to a manuscript inventory.
Installed binary versions determine availability; `available_methods()` lists
implemented adapters, not a claim that every external dependency is installed.

## Python API

```python
from prodock.postprocess import RescoringPipeline

scorer = RescoringPipeline(
    ['gnina_cnnscore', 'vinardo', 'linf9', 'rfscorevs', 'korp_pl', 'convex_plr'],
    executables={
        'gnina': '/opt/scoring/gnina',
        'smina': '/opt/scoring/smina',
        'linf9': '/opt/scoring/LinF9',
        'rfscorevs': '/opt/scoring/rf-score-vs',
        'korp_pl': '/opt/scoring/KORP-PL',
        'convex_pl': '/opt/scoring/Convex-PL',
        'obabel': '/opt/bin/obabel',
    },
    cpu=1, timeout=300, on_error='raise',
)
print(scorer.check_dependencies())
result = scorer.rescore(
    poses,  # DataFrame: pose_id, receptor_id, ligand_id, engine, mol
    {'R': {'pdb': 'receptor.pdb', 'pdbqt': 'receptor.pdbqt'}},
)
best = result.top_poses('gnina_cnnscore')
consensus = result.consensus(['gnina_cnnscore', 'vinardo', 'rfscorevs'])
result.export('rescored_results', consensus=consensus)
```

Each `mol` must contain one finite 3D conformer in the prepared receptor frame.
All original pose IDs must be unique. Other input columns (including affinity
and pose_rank) survive. Input molecules, properties, ranks and scores are never
modified. Scores are returned separately in a long-form table with `method`,
`score`, `direction`, `rank`, `status` and `error` columns. The original score
columns are not overwritten with rescoring values.

When both executable paths are supplied, empirical methods use Smina; if only
GNINA is supplied, they use GNINA with CNN disabled. Otherwise they use bundled
Smina. KORP-PL and Convex-PL require a prepared receptor **PDB**; the other adapters
accept PDB/PDBQT. Supply receptor representations of the same system in the same
coordinate frame. ProDock does not silently prepare or convert the receptor.

KORP/Convex ligand conversion uses the external Open Babel executable, with no
hydrogen addition or geometry generation flags. Converted MOL2 heavy-atom order,
elements, connectivity and coordinates are checked. All engines consume a
private single-pose input; there is no association by parallel completion order.
GNINA's three outputs share one inference call per pose.

KORP-PL 0.1.2.2 and Convex-PL 0.5 return exit code 1 even on successful
scoring. ProDock accepts this only for the exact tested executable SHA-256,
one finite model-0 record, a one-decoy count, and no diagnostic output. Unknown
nonzero exits remain failures. Original return codes remain in provenance.
Protein PDB inputs require finite ATOM coordinates and a residue with N/CA/C
backbone atoms; this also blocks Convex-PL's numeric output for an empty receptor.
These checks are input validation, not a protein completeness assessment.

## Database and failure handling

```python
from prodock.database import PoseDatabase
with PoseDatabase('poses.sqlite') as db:
    result = scorer.rescore_database(
        db,
        {'R': {'pdb': 'receptor.pdb', 'pdbqt': 'receptor.pdbqt'}},
        receptor_id='R',
    )
    run_id = result.provenance['run_id']
    rows = db.connection.execute(
        'SELECT * FROM rescore_results WHERE run_id=?', (run_id,)
    ).fetchall()
```

`rescore_runs` and `rescore_results` retain separate runs and results. Original
`poses`, `pose_scores` and existing GNINA history are untouched. Writes use
nested savepoints; a caller-owned transaction remains under the caller's control.
Changed original pose/score rows are detected before results are committed.

Default `on_error='raise'` aborts before database writes. Explicit
`on_error='record'` retains failed method/pose rows with a missing score and an
error. A failed method within one receptor/ligand/engine group makes that whole
method/group ineligible for ranking. Missing results never become zero scores.
Successful methods in other groups remain usable. Consensus refuses incomplete
groups. Inspect failures before exporting or selecting candidates.

## Ranking and consensus

Ranks are per receptor/ligand/engine group; `pool_engines=True` explicitly pools
engines within a receptor/ligand group. Equal scores use stable pose IDs to break
ranking ties. Consensus uses average ranks for ties and normalizes ranks within
each group to [0,1], then averages the selected methods (optionally with explicit
positive weights). Lower consensus is better. A constant scorer gives every
pose the same contribution; it does not manufacture discrimination.

There is no default consensus across all outputs. Affinity prediction, pose
selection and virtual screening are different endpoints; a score trained for
one is not automatically validated for the others. No raw energy/pK averaging or
new recovery improvement is claimed. The previously measured 37.5% to 50.0%
recovery result belongs only to the separately frozen GNINA 1.1 experiment.

## Command line

`prodock-rescore-many --list-methods` lists adapter metadata. Example config:

```json
{
  "methods": ["gnina_cnnscore", "vinardo", "rfscorevs"],
  "executables": {
    "gnina": "/opt/scoring/gnina",
    "rfscorevs": "/opt/scoring/rf-score-vs"
  },
  "cpu": 1,
  "timeout": 300,
  "on_error": "raise",
  "consensus_methods": ["gnina_cnnscore", "vinardo", "rfscorevs"]
}
```

```bash
prodock-rescore-many --config scoring.json --poses poses.sdf \
  --receptor-pdb receptor.pdb --receptor-pdbqt receptor.pdbqt \
  --receptor-id R --ligand-id L --engine smina --output-dir rescored_results
```

This CLI accepts poses of **one ligand**. Source SDF record order becomes
`pose_rank`; original score properties remain in `poses.sdf`. The output directory
contains original-order poses, pose metadata, per-method scores, provenance and
optional consensus. Existing output directories are refused.

## Dependencies and references

External executables are optional and are not downloaded by the package or
redistributed with these adapters. Install them according to their upstream
instructions and terms. Pin binaries and model settings for comparative work.
Provenance records executable/input hashes, adapter-source hash, package version,
commands, return codes, raw output and run settings. Input receptor snapshots
protect scoring against concurrent file changes.

- GNINA: https://github.com/gnina/gnina (McNutt et al., 2021, doi:10.1186/s13321-021-00522-2).
- Smina: https://sourceforge.net/projects/smina/ (Koes et al., 2013, doi:10.1021/ci300604z).
- Vina: https://github.com/ccsb-scripps/AutoDock-Vina (Trott and Olson, 2010, doi:10.1002/jcc.21334).
- Vinardo: https://doi.org/10.1371/journal.pone.0155183.
- LinF9: https://github.com/cyangNYU/Lin_F9_test and https://yzhang.hpc.nyu.edu/Lin_F9/.
- RF-Score-VS: https://github.com/oddt/rfscorevs_binary (doi:10.1038/srep46710).
- KORP-PL: https://github.com/chaconlab/KORP-PL.
- Convex-PL: https://team.inria.fr/nano-d/software/convex-pl/.

Third-party adapters and score outputs must be distinguished from comparative
accuracy evidence when updating manuscript tables. Heavy model pipelines such
as RTMScore/GenScore and user-licensed PLANTS are not counted in this implementation.

## GNINA GPU support

```python
scorer = RescoringPipeline(
    ['gnina_cnnscore', 'gnina_cnnaffinity', 'vinardo'],
    executables={'gnina': '/opt/scoring/gnina'},
    gpu=True, gpu_device=0, cpu=1,
)
# The earlier interface also supports this:
# GninaRescorer('/opt/scoring/gnina', gpu=True, gpu_device=0)
```

In the multi-method JSON config, add `"gpu": true, "gpu_device": 0`.
For `prodock-rescore`, pass `--gpu --gpu-device 0`. Omitting `gpu_device`
with GPU enabled selects visible device zero. An explicit device requires GPU
mode. Negative indices, booleans and noninteger device values are rejected.

GNINA CNN inference uses the selected GPU; Smina and other empirical adapters
keep their own execution behavior. GPU mode requires a GNINA CNN method in the
multi-method pipeline. The requested device, CUDA visibility and exact command
are recorded. No-GPU/CPU-fallback messages cause an explicit failure rather than
being reported as successful GPU execution. Raw logs remain available. This
check cannot certify every unrecognized third-party binary's behavior; validate
new executable builds on the intended GPU hardware.

Under Slurm, request a GPU (for example `#SBATCH --gres=gpu:1`) and leave
`CUDA_VISIBLE_DEVICES` under Slurm's control. Use `gpu_device=0` for the first
allocated, visible GPU; it may have a different physical index. Do not disable
CUDA with `CUDA_VISIBLE_DEVICES=-1` in a GPU job. GPU use follows GNINA's
`--device`/`--no_gpu` interface: https://github.com/gnina/gnina.

The current wrapper starts one GNINA process per pose. GPU model startup can
dominate small runs; GPU availability alone is not a throughput guarantee.

## Compound ranking

For supervised ranking of compounds from saved scores or residue contacts, see [Compound gradient boosting](compound-gb.md).
