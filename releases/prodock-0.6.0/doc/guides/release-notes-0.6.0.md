# ProDock 0.6.0 release notes

This release packages the qualified compatibility implementation as an external-engine core. It preserves existing calls, scientific defaults, schema version 2 and stored molecular encoding.

Interaction profiling includes the multiprocessing transport correction and explicit pose identifiers for interaction profiling.

## Included

- Bulk database pose, score and interaction writes with bounded batches, transaction semantics and retained event detail. The native compatibility helper preserves the Python fallback.
- Audited ligand preparation with explicit parent selection, deterministic recovery attempts, atom mapping and readiness reporting.
- Existing campaign checkpoints, run namespaces and checksum-verified reuse.
- Optional native SDF output for Smina/GNINA, preserving native properties and storing finite native score fields for queries.
- GNINA executable-identity reuse, bounded receptor-grouped scoring and owned-process cleanup with retained execution receipts.
- Existing opt-in CPU preparation/docking overlap and explicit Uni-Dock search policies. Neither becomes a default through this release.

## Packaging change

The wheel and source distribution no longer contain the inherited Smina, QuickVina and QuickVina-W executables. Install engines separately and provide their paths. Existing default engine names and resolution behavior are unchanged; a missing engine produces an actionable error. Historical provenance and license notices remain as evidence rather than being rewritten as resolved binary-build claims.

The Linux x86-64 `cp311-abi3` wheel still contains the compiled database helper. Building it no longer requires the inherited engine files. The original review package and historical binaries are retained separately for rollback.

## Status and limits

The automatic mixed GPU/CPU enhanced workflow, experimental preparation recipes, new technical GPU converter and isolated scheduler/runtime prototypes are not included. Optional adapters and search policies are not a claim of validated scientific superiority on arbitrary inputs. CPU streaming remains optional because a correct overlap scheduler does not guarantee faster complete sessions on every workload.

The retained 8,291-pose GNINA scoring comparison established identical scores, ranks and typed molecular payloads for the tested grouped calls. Its improvements describe that scoring stage and configuration; they do not establish a whole-pipeline or competitor speedup. No new benchmark is launched by this packaging release.
