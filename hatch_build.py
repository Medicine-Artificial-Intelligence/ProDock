"""Build the native database helper and install the pinned GNINA Linux release."""

import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sysconfig
import tempfile
from urllib.request import urlopen

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

GNINA_URL = "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"
GNINA_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
GNINA_PATH = "prodock/dock/binary/gnina"
NVIDIA_LIBS = ("cublas", "cuda_nvrtc", "cuda_runtime", "cudnn", "cufft", "curand", "cusolver", "cusparse", "nvjitlink")


def prepare_gnina(destination):
    # An offline build may use a local copy of the same upstream asset.
    local = os.environ.get("PRODOCK_GNINA_BINARY")
    with (open(local, "rb") if local else urlopen(GNINA_URL, timeout=120)) as src, destination.open("wb") as dst:
        digest = hashlib.sha256()
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
            dst.write(chunk)
    if digest.hexdigest() != GNINA_SHA256:
        raise ValueError("GNINA 1.3.3 SHA-256 mismatch; obtain the official Linux release asset")

    # Locate the environment's NVIDIA libraries from site-packages/prodock/dock/binary.
    # The final entries also support a Conda environment's lib and CUDA target directories.
    rpath = [f"$ORIGIN/../../../nvidia/{name}/lib" for name in NVIDIA_LIBS]
    rpath += ["$ORIGIN/../../../../..", "$ORIGIN/../../../../../../targets/x86_64-linux/lib"]
    subprocess.run(["patchelf", "--force-rpath", "--set-rpath", ":".join(rpath), str(destination)], check=True)
    destination.chmod(0o755)


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        system, machine = platform.system(), platform.machine()
        if system == "Darwin" and machine in {"arm64", "x86_64"}:
            # Both Macs use the Python database implementation and external engines.
            build_data["tag"] = "py3-none-macosx_11_0_universal2"
            return
        if (system, machine) != ("Linux", "x86_64"):
            raise RuntimeError("Supported build platforms are Linux x86-64 and macOS Intel or Apple Silicon")
        if platform.python_implementation() != "CPython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
            raise RuntimeError("The native wheel requires GIL-enabled CPython 3.11 or newer")
        source = Path(self.root) / "prodock/database/_plain_native.cpp"
        library = source.with_name("_plain_native.abi3.so")
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            compiler
            + [
                "-O3",
                "-std=c++11",
                "-shared",
                "-fPIC",
                "-fvisibility=hidden",
                "-Wl,--build-id=none",
                "-I" + sysconfig.get_path("include"),
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
        self._staging = tempfile.TemporaryDirectory(prefix="prodock-gnina-")
        binary = Path(self._staging.name) / "gnina"
        prepare_gnina(binary)
        build_data.setdefault("force_include", {})[str(binary)] = GNINA_PATH
        build_data.setdefault("shared_scripts", {})["prodock/dock/binary/gnina-cli"] = "gnina"
        build_data.setdefault("artifacts", []).append("prodock/database/_plain_native.abi3.so")
        build_data["tag"] = "cp311-abi3-linux_x86_64"
        build_data["pure_python"] = False

    def finalize(self, version, build_data, artifact_path):
        if hasattr(self, "_staging"):
            self._staging.cleanup()
