# GNINA 1.3.3

The Linux wheel includes GNINA 1.3.3 and the models embedded in its upstream Linux executable. The build verifies the upstream SHA-256 and adjusts the ELF library search path for the installed NVIDIA libraries. The installed ELF therefore has its own checksum. ProDock records that checksum when scoring poses.

| Source | Value |
| --- | --- |
| Release asset | [gnina.cuda12.8.static](https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static) |
| Upstream SHA-256 | `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172` |
| Source and build instructions | [GNINA commit 6fe1ce2](https://github.com/gnina/gnina/tree/6fe1ce2bb9c35c8067de9f49bb9169857dfbad70) |

GNINA's authors distribute the source under GPL and Apache terms and specify that the build using Open Babel is covered by the GPL. The included license texts match those in the upstream source. ProDock's own code is licensed under MIT. NVIDIA runtime packages retain their respective licenses. [GNU license](licenses/LICENSE.GNU) · [Apache license](licenses/LICENSE.APACHE) · [Upstream licensing statement](https://github.com/gnina/gnina/blob/v1.3.3/README.md#license)
