# Install ProDock 0.6.0

ProDock runs on Linux x86-64 and on Intel and Apple Silicon Macs. The Linux build includes the compiled database helper and GNINA 1.3.3. The macOS build uses the Python database implementation. The commands below use Python 3.11.

## Install from a checkout on Linux

On Linux x86-64 with CPython 3.11, its development headers and a C++11 compiler, run these commands from the repository root.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
gnina --version
```

The source build downloads the 2.06 GB GNINA 1.3.3 upstream binary and verifies its SHA-256. Pip installs its NVIDIA runtime libraries in the same environment. Allow several GB for downloads and temporary build files. CPU scoring works without a GPU. For an offline wheel build, set `PRODOCK_GNINA_BINARY` to a local copy of the official release executable and supply the Python dependencies through a local package index or wheelhouse. [GNINA source and notices](../../prodock/dock/binary/GNINA-NOTICE.md)

## Install from a checkout on macOS

From the repository root, install the scientific dependencies from conda-forge, then install ProDock into that environment.

```sh
conda create -n prodock-060 -c conda-forge python=3.11 pip 'rdkit>=2025.3.5' 'prolif>=2.0.3' \
  openbabel 'meeko>=0.7.1' gemmi 'pdbfixer>=1.12' openmm=8.3.1 'py3dmol>=2.5.2' \
  pandas numpy scipy 'scikit-learn>=1.6' tqdm matplotlib pymol-open-source vina 'ipywidgets>=8.1.7'
conda activate prodock-060
python -m pip install --no-deps .
prodock --help
```

Select `engines=['vina']` to use the Vina backend installed above. To use GNINA on a Mac, supply a macOS-compatible executable through `PATH` or an explicit path. The bundled GNINA study executable and its CUDA libraries are for Linux x86-64.

## Install a prebuilt Linux release wheel

Download the wheel and its checksum manifest to the same directory.

```sh
sha256sum -c SHA256SUMS
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  ./prodock-0.6.0-cp311-abi3-linux_x86_64.whl
.venv/bin/python -m pip check
.venv/bin/python -c "import importlib.metadata as m; print(m.version('prodock'))"
.venv/bin/gnina --version
.venv/bin/prodock --help
.venv/bin/prodock-rescore --help
.venv/bin/prodock-rescore-many --help
```

The reported package version must be `0.6.0`. Use a fresh environment to keep the previous installation available for rollback. The release dependency record identifies the actual versions used for qualification; minimum dependency versions in package metadata are not a claim that every allowed combination was tested.

The wheel contains `prodock.database._plain_native`, a compiled helper for database input compatibility checks. The scientific algorithms, molecular encoding and schema are unchanged. The tested Python fallback remains available when the helper cannot be imported; the normal Linux release must still pass its native-extension origin and equivalence checks.

## Configure docking engines explicitly

The `smina`, `qvina` and `qvina-w` programs are not in either shipping archive. Install any external engine from its own maintained distribution and follow its licensing and runtime requirements. Uni-Dock and Vina-GPU also require separate installations.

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

An explicit path takes precedence. GNINA uses its installed binary by default. Other engine names are resolved from `PATH` and local engine directories. If a QuickVina installation names its executable `qvina2.1`, the explicit mapping above avoids renaming it to `qvina`.

To use the separately installed Vina Python backend, select `engines=['vina']`. For the installed GNINA, select `engines=['gnina']`. An explicit executable path can select another build. Record actual executable versions and hashes with the campaign.

## Optional GPU execution

Use the existing [GPU engine guide](../../prodock/dock/GPU_ENGINES.md) for executable, CUDA/OpenCL, device-allocation and capability-receipt requirements. A package installation or a visible GPU does not qualify an arbitrary engine/device combination. Keep CPU and GPU configurations explicit; GNINA scoring is CPU by default.

Uni-Dock search policies are experimental opt-in settings. Named policies require `exhaustiveness=None` or the exact matching chain count, plus the adapter's verified capability receipt. The pipeline's ordinary CPU value of 8 must not be mistaken for a matched GPU search budget.

## Build from source

Build the source distribution on Linux x86-64 with GIL-enabled CPython 3.11+, Python development headers and a C++ compiler supporting C++11. The build compiles the database helper and packages the verified GNINA release with an environment-relative library search path.

```sh
python3.11 -m venv build-env
build-env/bin/python -m pip install --upgrade pip build
build-env/bin/python -m build /path/to/extracted/prodock-0.6.0
```

The source archive excludes the three inherited engine binaries. A wheel rebuilt from that archive must pass the same archive, installation, native/fallback, database and execution controls as the supplied wheel.

## Existing projects

Schema-version-2 databases remain readable; this packaging release does not introduce a migration. Back up the database and keep the previous environment before adopting a new release. Continue using separate run namespaces for independent seeds, engines and models. Cache and checkpoint reuse still requires matching source, inputs, settings and intact outputs.
