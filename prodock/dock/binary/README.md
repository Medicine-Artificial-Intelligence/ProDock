# External docking engines in ProDock 0.6.0

The wheel and source distribution contain **no Smina, QuickVina or QuickVina-W executables**. Install the engines you use separately and supply their paths through `engine_executables`, `set_executable()`, or `PATH`. The Linux wheel includes GNINA 1.3.3. Building the wheel from source fetches and verifies the upstream release. [GNINA provenance and notices](GNINA-NOTICE.md) The Vina Python backend is a separately installed package dependency.

[distribution.json](distribution.json) describes this packaging policy. Engine choices, seeds, search settings and the existing resolution order are unchanged. The default pipeline still selects Smina and QuickVina; those external programs must be installed before using that default.

[manifest.json](manifest.json), [NOTICE.txt](NOTICE.txt) and the files in [licenses](licenses/) preserve the November 2026 audit of three inherited development binaries. Those audit records remain historical evidence. Their unresolved source/build details have not been changed into positive claims, and their binary bytes are excluded from both shipping archives. Source-tree rollback copies, when present in a development checkout, are not distribution contents.

ProDock's MIT license covers its own code. Independently installed engines and their dependencies retain their respective licenses and installation requirements. See [the installation guide](../../../doc/guides/installation.md) for explicit configuration.
