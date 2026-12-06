# Optional GPU engines

ProDock's MIT core invokes separately installed engines. It does not bundle their
executables, kernels, model weights, or licenses into its core license. These
adapters are opt-in and do not replace existing engines or scientific settings.
Scientific qualification requires same-hardware measurements and quality checks;
passing the adapter contract is not evidence of equivalent docking quality.

## Bounded batch execution

`BatchDock(..., ordered=True, cpu_budget=8, gpu_batch_size=16,
checkpoint_path="run.sqlite", manifest_path="manifest.json")` retains caller
ordering and records output identity. The historical API default remains
completion order. `gpu_batch_size` accepts 1 (default), 16, 64, or 256 and currently
batches only Uni-Dock. Adjacent tasks must share receptor, box, executable, seed,
model/options, device and runtime settings. At most two batches per worker are
pending; incompatible input needs at most one lookahead task. The returned list
and manifest necessarily retain one small record per input.

`BatchDock.run_from_config(..., execution_options={...})` accepts `cpu_budget`,
`max_pending_per_worker` (1 or 2), `checkpoint_path`, `resume`, `manifest_path`,
`ordered`, and `gpu_batch_size`. Settings such as seed and exhaustiveness remain
in the scientific configuration, not the scheduler options. Thread counts are
bounded by Slurm, CPU affinity, and the optional explicit budget. A missing/zero
CPU count resolves to allocation divided by workers. Oversubscription is an
error. GPU ownership uses node-shared `/tmp` advisory locks and physical visible
device tokens. Slurm must still allocate the requested GPUs explicitly.

Checkpoint records commit after each completed task. Resume requires matching
task settings, input/executable/model hashes, and intact output hashes. Shared
dependencies are hashed once per scheduler call with inode/size/mtime/ctime
mutation guards; a fresh call always rehashes them. Failed, missing, corrupt, or
changed tasks rerun. Checkpoints are not a substitute for versioned input data.
Externally time the entire call to include checkpoint and manifest I/O.

Binary deadlines kill the subprocess group. Native Python Vina deadlines use a
fresh supervised process so a running C++ call can be killed safely; this explicit
option adds startup cost and prevents reuse of a warm in-process Vina context.
Normal calls without a timeout retain their existing execution path.

## Uni-Dock 1.2.0

Register key: `unidock`. Input/output: prepared PDBQT, rigid receptor, explicit
box no larger than 30 Å per axis. Boron, macrocycle glue atoms, and receptor
flexibility are explicitly rejected by this initial adapter. No chemistry is
converted or repaired. The CUDA path uses `--gpu_batch`; upstream `--ligand`
enters CPU search. Existing seed, exhaustiveness and pose count are forwarded.
Leaving exhaustiveness unset retains the external engine's own batch default.

### Explicit search policies

`engine_options={"search_policy": "balanced", ...}` selects an experimental GPU
search policy. The default is `legacy`, preserving previous command-line flags
and scientific settings. The resolved values enter grouping and checkpoint
identities before execution and are recorded in each result's `search_policy`
metadata, including retries after an out-of-memory failure.

| Policy | Independent search chains | Maximum Monte Carlo steps per chain |
| --- | ---: | ---: |
| `legacy` | Existing `exhaustiveness` argument | Existing `max_step` argument |
| `fast` | 128 | 20 |
| `balanced` | 384 | 40 |
| `detailed` | 512 | 40 |
| `custom` | Explicit positive integer `exhaustiveness` | Explicit nonnegative integer `max_step`; 0 keeps the native heuristic |

For a named policy, pass `exhaustiveness=None` or its matching chain count.
Contradictory explicit values, including an inherited CPU value of 8, fail with
an actionable error. `max_step` must likewise be omitted or match the policy.
For example, a pipeline configuration uses `exhaustiveness=None` together with
`engine_options={"unidock": {"search_policy": "balanced", ...}}`; other engines
in the same campaign still need their own explicit scientific settings.

Uni-Dock 1.2's native batch default is 384 chains / 40 steps only when the
`exhaustiveness` flag is absent; that native default also overrides an explicitly
supplied `max_step`. Legacy mode preserves this behavior and records the
effective values. Explicit `exhaustiveness=8` with no step cap instead selects
eight potentially long search chains. These settings are not interchangeable
with Vina's CPU search budget. Uni-Dock emits at most one candidate per chain
before clustering and filtering; `n_poses=50` cannot make eight chains produce
50 candidates, and 50 or more chains do not guarantee 50 distinct returned poses.

The named policies change the search distribution and remain experimental until
pose recovery, validity and screening checks qualify them. Their names convey
the upstream search settings, not measured ProDock speed or accuracy guarantees.
These policies have not completed the required quality qualification and remain
optional research configurations. Successful execution or faster docking does
not promote them to the compatibility default. CNN reranking, screening and
held-out quality qualification are separate evaluations.

For example, configure the named policy explicitly through the public API:

```python
from prodock.core import ProDockPipeline

pipeline = ProDockPipeline(
    "balanced_gpu_campaign",
    engines=["unidock"],
    cpu=1,
    n_jobs=1,
    exhaustiveness=None,  # Do not inherit the common CPU default of 8.
    n_poses=50,
    engine_executables={"unidock": "/qualified/bin/unidock"},
    engine_options={"unidock": {
        "search_policy": "balanced",
        "device": 0,
        "headroom": 0.20,
        "capability_receipt": "/qualified/unidock-capability.json",
    }},
    docking_execution={"cpu_budget": 4, "gpu_batch_size": 256},
)
```

Use a separately allocated GPU and qualified executable/capability receipt;
this configuration does not request cluster hardware. For a custom policy,
replace `"balanced"` with `"custom"`, supply an integer `exhaustiveness` at
pipeline level and an integer `max_step` in the Uni-Dock options. For example,
`exhaustiveness=256` and `max_step=30` explicitly select 256 chains with a
30-step cap. Booleans, floating-point values and numeric strings are rejected.
Changing a resolved search setting changes the checkpoint identity, so cached
results from a different policy cannot be reused as the new calculation.

The adapter stages uniquely named input copies and matches outputs to job IDs,
never completion position or the original ligand basename. It publishes only
complete PDBQT models with matching input atom identifiers. On an explicitly
reported OOM, it retains completed tasks and splits only unfinished tasks. Other
errors do not trigger OOM retries. Batch-size changes can affect an engine's
random stream even with the same CLI seed; pose equality is not promised.

Checkpoint identities also bind the original ordered group and its input
fingerprints. Reordering a group or changing a neighbour's input invalidates
that group's cached results. Partial resume preserves original group boundaries
and reruns only missing or invalid records; those reruns can still have different
sampling because their actual group is smaller. Results retain actual batch
membership and position. A resumed campaign must not be described as identical
to an uninterrupted campaign without comparing its scientific outputs.

**Upstream memory-cap defect:** the 1.2.0 source overwrites `max_gpu_memory` with
95% of free VRAM. Therefore an unmodified binary cannot satisfy the configured
20% headroom through that flag. ProDock requires an external JSON capability
receipt, passed through `engine_options["capability_receipt"]`, with:

```json
{
  "binary_sha256": "SHA256 of the actual executable",
  "capabilities": ["unidock_max_gpu_memory_respected"],
  "upstream_version": "1.2.0",
  "source_commit": "pinned upstream commit",
  "patch_sha256": "SHA256 of the external memory-cap correction",
  "validation_receipt": "cluster path to verification evidence"
}
```

The receipt must be issued only after verifying the corrected source/build.
ProDock checks its binary hash and capability, queries free/total VRAM, and passes
a budget that leaves at least 20% of total VRAM unused. The upstream scheduler's
allocation estimate is not a hardware reservation; measure actual peak VRAM in
qualification and retain sufficient headroom for the CUDA context.

Primary sources: [1.2.0 release limitations](https://github.com/dptech-corp/Uni-Dock/releases/tag/1.2.0),
[pinned CLI and GPU dispatch source](https://github.com/dptech-corp/Uni-Dock/blob/1.2.0/unidock/src/main/main.cpp).

## Vina-GPU 2.1 (experimental)

Register key: `vina-gpu`. This adapter uses the external AutoDock-Vina-GPU 2.1
variant and **OpenCL**. NVIDIA's CUDA toolkit can provide its OpenCL libraries;
that does not make this engine's search CUDA. Set `experimental=True`, provide
`opencl_binary_path` containing both precompiled kernels, and supply the binary
explicitly. `thread` defaults to 8000; `search_depth` retains the engine default
unless explicitly supplied. `exhaustiveness` is rejected because this engine
does not implement that option. CPU allocation is not translated into GPU lanes.

Upstream provides no CLI device selector or native memory cap. The adapter
rejects nodes exposing multiple physical GPUs; `CUDA_VISIBLE_DEVICES` alone does
not establish OpenCL isolation. An engine-specific memory qualification receipt
must contain capability `vina_gpu_memory_envelope` and `memory_envelope` with
`device_uuid`, `receptor_sha256`, `thread`, `search_depth`, `rilc_bfgs`,
`max_box` (three values), `max_ligand_atoms`, `max_ligand_torsions`,
`max_n_poses`, and measured positive `peak_vram_mib`. Set `n_poses` explicitly.
The requested run must fall
inside that measured envelope and leave 20% VRAM headroom. This is an empirical
envelope, not a hard runtime memory cap. Boron, macrocycle glue atoms and receptor
flexibility remain unqualified and are rejected.

Primary sources: [upstream README](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1),
[CLI source](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1/blob/main/AutoDock-Vina-GPU-2.1/main/main.cpp).

## GNINA 1.3.3 presets

`gnina` preserves the legacy binary/default-model behavior. `gnina-1.3.3` requires
version 1.3.3 and explicitly uses CNN rescoring with its default ensemble;
`gnina-1.3.3-fast` selects `--cnn fast`; `gnina-1.3.3-default1.0` selects the legacy
1.0 ensemble in the 1.3.3 binary. They do not alter the configured search effort.
The metadata identifies the model preset and CNN role. These presets do not
constitute evidence of GPU-accelerated search. Compare model versions separately
and do not pool their raw CNN scores.

Primary source: [GNINA 1.3.3 documentation](https://github.com/gnina/gnina/blob/v1.3.3/README.md).

## Isolated experimental pose engines

`prodock.dock.experimental.ExperimentalRequest`, `plan_experimental` and
`run_experimental` expose `unidock2-free`, `unidock2-constrained`, `diffdock-l`
and `surfdock` separately from the PDBQT backend registry. They are unqualified
interfaces, not interchangeable scoring functions. An existing external Python
environment, explicit `experimental=True`, job ID, seed and unused output
directory are required. No external software or weights ship with ProDock.

The JSON CLI is `python -m prodock.dock.experimental request.json --plan-only`;
remove `--plan-only` only inside the intended GPU allocation. All input hashes,
model/source hashes, options and output identity are recorded. Successful output
requires one-parent graph identity (charge, isotope and stereochemistry), finite
coordinates and an identified pose manifest. Raw logs and failed outputs remain
available. These checks do not establish pose accuracy or physical validity.

The asset manifest names `engine` (`unidock2`, `diffdock-l` or `surfdock`),
`source_commit`, isolated `python`, `source_directory` and `source_files` mapping
every Python source-relative path to SHA-256. UniDock2 also requires `executable`
and `binary_sha256`. Learned engines require `models`, a mapping of asset roles
to `{ "path": "absolute path", "sha256": "digest" }`: `score_checkpoint`,
`score_config`, `confidence_checkpoint` and `confidence_config`. Each model
configuration must be `model_parameters.yml` beside its checkpoint. Transferred
confidence configurations additionally require `confidence_original_config`.
DiffDock-L requires its pinned `inference_config`, `esm_checkpoint` and
`esm_regression`; the latter two must occupy the exact ESM2 650M cache locations
inside the declared `torch_home`. Missing assets fail preflight. The child checks
source/model/input mutation before and after inference; that IO is part of the
whole-run cost. Scientific dependencies are imported only in the external child.

Ordinary execution requires `assets.memory_qualification` with `signature`
equal to preflight's `memory_signature`, exact `device_uuid`, measured
`peak_vram_mib`, `allocator_budget_mib`, and `evidence: {path, sha256}`. The measured envelope must fit
current free VRAM while leaving 20% of total VRAM unused. This evidence must come
from a separately instrumented qualification allocation. PyTorch allocator
limits cover neither every CUDA allocation nor UniDock2, so these interfaces do
not claim a hard device-wide cap.

The bootstrap route is `--qualify-memory` (or `run_experimental(request,
qualify_memory=True)`). Set `PRODOCK_QUALIFICATION_NODES` to the comma-separated compute nodes approved by your site. It requires an approved Slurm node, explicit one-GPU
allocation and no pre-existing compute process on that GPU. It reserves 30% for
supported allocators and stops the entire process group if sampled device use
reaches 75%. A failed, interrupted, timed-out, identity-invalid or insufficiently
sampled run never issues a receipt. Successful evidence records exact inputs,
model/settings signature, UUID, allocation budget, measured peak, sample count
and maximum sample interval. The receipt is returned for writing to a new asset
manifest; frozen originals are never edited. Future execution cannot increase
the qualified allocator budget. Sampling may miss short spikes: this is an
explicit first-run qualification procedure, not a guarantee of a hardware cap.

UniDock2 free mode requires a prepared DMS receptor, one-parent generic UD2LIG v1
library, one-parent SDF `ligand_reference`, explicit center and size. Constrained
mode requires a one-parent SDF ligand, explicit core `atom_mapping`, a reference
SDF and `allow_engine_preparation=True`: UD2LIG v1 rejects template preparation.
Output graph changes fail the run. Covalent/Hermite modes are excluded.
Constrained mode explicitly disables upstream center recomputation; all UniDock2
runs pass the allocated CPU count and supported native memory-budget field.
Generic native receptor preparation is a separate opt-in recipe: upstream's
OpenMM/PDBFixer/Amber fallback removes heterogens, adds missing atoms, replaces
nonstandard residues and renames CYS to CYX. Those changes require recorded
preparation lineage and independent quality assessment; they cannot silently
replace the frozen prepared receptor.

DiffDock-L uses a PDB receptor and one-parent SDF and rejects rectangular search
boxes. Its upstream conformer generator discards input coordinates; the wrapper
seeds Python, NumPy and PyTorch, but RDKit conformer and CUDA reproducibility
remain unqualified. SurfDock additionally requires prepared pocket PDB, surface
PLY, ESM embeddings, pocket center and `pocket_definition` (`user`, `predicted`
or `native_ligand`). It uses screening mode and records native-ligand-derived
pockets explicitly; they are not blind-docking evidence. The wrapper does not
perform pocket/embedding preparation or replace any scientific settings silently.

Primary sources: [UniDock2 input/template contracts](https://github.com/dptech-corp/Uni-Dock2),
[UD2LIG v1 validation](https://github.com/dptech-corp/Uni-Dock2/blob/main/unidock2/io/ud2lig.py),
[DiffDock inference](https://github.com/gcorso/DiffDock/blob/main/inference.py),
[DiffDock conformer generation](https://github.com/gcorso/DiffDock/blob/main/datasets/process_mols.py),
[SurfDock inference](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/master/inference_accelerate.py).

## High-level pipeline configuration

`ProDockPipeline` and `prodock()` accept `engine_options` and
`engine_executables` mappings keyed by the configured engine name. Options are
copied into the saved campaign and reach the same validated backend used by
`BatchDock`; they do not bypass capability, device-ownership or input gates.
Omitting both mappings retains the previous configuration. Unknown engine keys,
non-finite option values and invalid executable values fail explicitly.

For an already qualified Uni-Dock installation in a four-CPU, one-GPU allocation:

```python
pipeline = ProDockPipeline(
    project_dir,
    engines=["unidock"],
    cpu=1,
    n_jobs=1,
    ligand_workers=2,
    ligand_embedding_workers=2,
    engine_executables={"unidock": "/qualified/bin/unidock"},
    engine_options={"unidock": {
        "device": 0,
        "headroom": 0.20,
        "capability_receipt": "/qualified/unidock-capability.json",
    }},
    docking_execution={"cpu_budget": 4, "gpu_batch_size": 256},
)
```

The batch size is a capacity, not a promised actual group size. Receptor, box,
seed and engine settings must match before requests share a native batch.
Switching from CPU GNINA/Vina to Uni-Dock changes the search implementation;
speed measurements alone do not qualify its scientific performance. Cached
reruns, prepared-input docking and complete cold workflows must be reported
separately.
