# Install ProDock 0.6.0

The binary release targets Linux x86-64 and GIL-enabled CPython 3.11 or later. The qualified environment uses CPython 3.11. Do not install this Linux wheel as a native macOS or Windows package. Run the scientific workload on a compatible Linux host; the Mac can retain source, logs and reports.

## Install the release wheel

Download the wheel and its checksum manifest to the same directory.

```sh
sha256sum -c SHA256SUMS
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  ./prodock-0.6.0-cp311-abi3-linux_x86_64.whl
.venv/bin/python -m pip check
.venv/bin/python -c "import importlib.metadata as m; print(m.version('prodock'))"
.venv/bin/prodock --help
.venv/bin/prodock-rescore --help
.venv/bin/prodock-rescore-many --help
```

The reported package version must be `0.6.0`. Use a fresh environment to keep the previous installation available for rollback. The release dependency record identifies the actual versions used for qualification; minimum dependency versions in package metadata are not a claim that every allowed combination was tested.

The wheel contains `prodock.database._plain_native`, a compiled helper for database input compatibility checks. The scientific algorithms, molecular encoding and schema are unchanged. The tested Python fallback remains available when the helper cannot be imported; the normal Linux release must still pass its native-extension origin and equivalence checks.

## Configure docking engines explicitly

The `smina`, `qvina` and `qvina-w` programs are not in either shipping archive. Install any external engine from its own maintained distribution and follow its licensing and runtime requirements. GNINA, Uni-Dock and Vina-GPU are also external. ProDock does not automatically download or replace these programs.

The default pipeline engine list remains `['smina', 'qvina']`. Provide both paths when using that list:

```python
from prodock.core import ProDockPipeline

pipeline = ProDockPipeline(
    "campaign",
    engine_executables={
        "smina": "/absolute/path/to/smina",
        "qvina": "/absolute/path/to/qvina2.1",
    },
    cpu=4,
    seed=42,
)
```

An explicit path takes precedence. Otherwise the existing resolver searches `PATH` and then local engine directories; no engine is substituted when a requested program is missing. If a QuickVina installation names its executable `qvina2.1`, the explicit mapping above avoids renaming it to `qvina`.

To use the separately installed Vina Python backend, select `engines=['vina']`. To use GNINA, select `engines=['gnina']` and provide its executable through `engine_executables`. Record actual executable versions and hashes with the campaign.

## Optional GPU execution

Use the existing [GPU engine guide](../../prodock/dock/GPU_ENGINES.md) for executable, CUDA/OpenCL, device-allocation and capability-receipt requirements. A package installation or a visible GPU does not qualify an arbitrary engine/device combination. Keep CPU and GPU configurations explicit; GNINA scoring is CPU by default.

Uni-Dock search policies are experimental opt-in settings. Named policies require `exhaustiveness=None` or the exact matching chain count, plus the adapter's verified capability receipt. The pipeline's ordinary CPU value of 8 must not be mistaken for a matched GPU search budget.

## Build from source

Build the source distribution on Linux x86-64 with GIL-enabled CPython 3.11+, Python development headers and a C++ compiler supporting C++11. The build compiles the database helper; it does not require or compile a docking executable.

```sh
python3.11 -m venv build-env
build-env/bin/python -m pip install --upgrade pip build
build-env/bin/python -m build /path/to/extracted/prodock-0.6.0
```

The source archive excludes the three inherited engine binaries. A wheel rebuilt from that archive must pass the same archive, installation, native/fallback, database and execution controls as the supplied wheel.

## Existing projects

Schema-version-2 databases remain readable; this packaging release does not introduce a migration. Back up the database and keep the previous environment before adopting a new release. Continue using separate run namespaces for independent seeds, engines and models. Cache and checkpoint reuse still requires matching source, inputs, settings and intact outputs.
