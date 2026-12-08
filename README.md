# ProDock 0.6.0

ProDock prepares molecular inputs, runs docking campaigns, ranks saved poses and stores the results with their molecular and interaction evidence. The Python API coordinates the workflow; native docking engines and RDKit perform the molecular calculations. A compiled database helper accelerates supported bulk operations while retaining the Python fallback.

This release preserves the existing scientific defaults, public calls, database schema version 2 and molecular encoding. It includes bounded database writes, audited ligand preparation, verified reuse and checkpoints, native SDF loading, and GNINA batching with execution provenance.

## Install

Use the Linux x86-64 wheel with GIL-enabled CPython 3.11 or later. The release qualification uses CPython 3.11; a wheel tag alone does not establish compatibility with every later interpreter or dependency combination. Follow [the installation guide](doc/guides/installation.md) for the validated environment and explicit engine setup.

Intel and Apple Silicon Macs can install ProDock from source using the [macOS installation instructions](doc/guides/installation.md#install-from-a-checkout-on-macos).

Installing ProDock on Linux x86-64 also installs the `gnina` command, the GNINA 1.3.3 executable and its CPU-scoring runtime libraries. Run `gnina --version` to check the installation. The default Smina and QuickVina engines still require separate installations.

```python
from prodock.core import ProDockPipeline

pipeline = ProDockPipeline(
    "campaign",
    engines=["gnina"],
    cpu=4,
    seed=42,
)
# Pass your ligands, prepared receptors and explicit docking boxes to pipeline.run().
```

## Available features

| Area | Release behavior |
| --- | --- |
| Preparation | Audited parent selection, deterministic embedding retries, parameter-checked force fields, atom maps and engine-readiness records. A created file is not automatically a docking-ready molecule. |
| Docking | Existing engine adapters, bounded submission, explicit resource settings and checksum-verified checkpoints. Engines and models remain separately supplied. |
| Database | Bulk pose/score/event import, detailed interaction occurrences, geometry queries and reproducible evidence exports. Schema and stored molecular encoding are unchanged. |
| GNINA scoring | CPU by default; optional GPU use and receptor-grouped batches. Original poses and scores are retained alongside CNN scores and ranks. |
| Reuse | Explicit run namespaces and verified caches for supported preparation, execution and analysis paths. |
| Optional execution modes | CPU preparation/docking overlap and GPU search policies remain opt-in. Their performance and scientific suitability depend on the workload and configuration. |

See [feature status and limits](doc/guides/feature-status.md), [release notes](doc/guides/release-notes-0.6.0.md), [CPU overlap](doc/guides/pipeline-streaming.md), [GPU adapters](prodock/dock/GPU_ENGINES.md) and [scorer execution](doc/guides/scorer-execution.md).

## Batch saved poses for GNINA scoring

Supply one combined DataFrame and a receptor-path mapping to avoid repeated calls for individual ligands. Each row needs `pose_id`, `receptor_id`, `ligand_id`, `engine` and a molecule in the receptor's coordinate frame.

```python
from prodock.postprocess.gnina_rescore import GninaRescorer

scorer = GninaRescorer(
    cpu=4,
    batch_size=256,  # Explicitly opt in; the existing default remains 1.
    execution_log_dir="scoring-logs",
)
ranked = scorer.rescore(poses, receptor_paths)
```

Use `gpu=True, gpu_device=0` only with a compatible GNINA executable and an allocated NVIDIA GPU. GNINA's GPU CNN evaluation is distinct from GPU docking search. Pin the executable, model and settings for reproducible comparisons. Pose ranking uses CNNscore; affinity prediction is a separate output.

## Inspect retained evidence

`PoseQuery` supports detailed events, summaries, fingerprints, contact investigation and evidence export. Missing contacts are called absent only when the corresponding analysis is complete; failed or skipped analysis remains unknown. See [the scoring examples](doc/guides/rescoring.md) and the API documentation for selection and export options.

No whole-pipeline 100× speedup or superiority over EasyDock/DockM8 is claimed by this release. Speed and pose quality must be compared with matched inputs, engines, settings and resources. Optional scientific methods are not silently promoted to defaults.

ProDock's own code is MIT-licensed. External engines and installed dependencies retain their own licenses. Historical binary notices are retained as audit evidence; those inherited executables are not shipping contents.
