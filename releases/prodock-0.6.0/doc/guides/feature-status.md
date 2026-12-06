# Feature status for ProDock 0.6.0

| Feature | Shipping status | Boundary |
| --- | --- | --- |
| Existing sequential public pipeline | Included; existing defaults retained | External engine installation is now explicit. |
| Bulk database import and native helper | Included | Same schema, molecular encoding, detailed events and transaction boundaries. |
| GNINA batched scoring and executable identity reuse | Included; batching is opt-in | Default `batch_size=1`; choose grouping explicitly and retain model/executable provenance. |
| GNINA subprocess cleanup and diagnostics | Included | Portable process-group cleanup; stronger Linux descendant cleanup requires a fresh matching qualification receipt. |
| Native SDF loading and finite score fields | Included; output format is opt-in | PDBQT remains the existing default; invalid or incomplete output is rejected. |
| Audited ligand preparation | Included | Inputs can remain unsupported; no silent element, charge or specified-stereo substitution. |
| Preserved receptor preparation and added-atom repair | Available explicitly | Repair is opt-in and does not guarantee every receptor can be prepared. Observed heavy atoms remain fixed. |
| CPU preparation/docking overlap | Optional, performance unpromoted | Same intended inputs/settings; a complete-workload speed improvement is not guaranteed. |
| Uni-Dock named GPU search policies | Experimental and opt-in | External executable, device and capability requirements apply; scientific budgets differ from ordinary CPU exhaustiveness. |
| Other optional scoring/engine adapters | Available according to their documented contracts | Source availability is not certification of every external binary, model or device. |
| Automatic mixed GPU/CPU enhanced pipeline | Excluded | Isolated public pilots and general converter work remain outside this compatibility distribution. |
| New beta embedding/recipe experiments | Excluded | Experimental results do not replace the supplied-state preparation default. |
| Isolated runtime and persistent-engine prototypes | Excluded | Unpromoted or negative performance experiments are not shipped as claimed optimizations. |

The final shipping artifacts must pass the release checks. This inventory describes composition, not a universal success rate or a prediction of docking accuracy.
