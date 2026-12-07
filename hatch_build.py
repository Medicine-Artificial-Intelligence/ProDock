"""Build the Linux native database helper without redistributing docking engines."""

from pathlib import Path
import platform
import os
import shlex
import subprocess
import sysconfig
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("The native extension wheel targets Linux x86-64; build on that platform only")
        if platform.python_implementation() != "CPython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
            raise RuntimeError("The native wheel requires GIL-enabled CPython 3.11 or newer")
        # Docking engines are external dependencies. The wheel and sdist
        # exclude inherited executables; source-tree copies remain rollback
        # evidence and are never required to build this distribution.
        # Only the compatibility tree scan is compiled. It uses CPython's
        # limited API; molecular serialization and the SQLite schema are unchanged.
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
        build_data.setdefault("artifacts", []).append("prodock/database/_plain_native.abi3.so")
        build_data["tag"] = "cp311-abi3-linux_x86_64"
        build_data["pure_python"] = False
