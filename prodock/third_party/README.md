ProDock's own code uses the root MIT license. Its required Python packages,
bundled docking executables and optional external tools retain their own
licenses. The existing required dependencies include `openbabel-wheel`;
the complete installed environment is not an all-MIT distribution.

[optional_tools.json](optional_tools.json) records twelve optional tool source
pins, license text hashes, environment boundaries and model/resource review
gaps. It is a scope inventory, not a complete dependency SBOM or a claim that
the tools have passed functional or scientific qualification.

Dimorphite-DL is an explicit optional extra used for requested state generation.
The MolScrub and Gypsum-DL challengers use separate environments. GNINA 1.3.3 is installed with ProDock. P2Rank and the other GPU
engines use explicitly supplied external executables. Learned docking and
rescoring adapters use explicit Python interpreters and frozen source/model
manifests. The learned docking and rescoring adapters use externally supplied model weights. Environment separation does not change their license terms.

Source code, checkpoints, auxiliary programs and training/evaluation datasets
must be distinguished. For example, the pinned DiffDock README explicitly
includes its model weights in its MIT grant. The inspected RTMScore, AEV-PLIG
and SurfDock root licenses identify their software terms, but this audit has
not established a separate asset-specific grant for every checkpoint or data
file. SurfDock's external MSMS/APBS/PDB2PQR tools and UniDock2's custom native
packages also need their own inventory. GNINA's upstream README explains the
GPL implications of its Open Babel dependency; its Apache text alone does not
describe the usual complete build. The manifest links each primary source.

The three inherited bundled executables are covered separately by
[their provenance manifest](../dock/binary/manifest.json), including the
unresolved Smina corresponding-source gap. No optional-tool source license
resolves that existing distribution gap.
