"""Pure packaging and existing resolver controls; never run a docking engine."""

import ast
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sysconfig
import tempfile
import tomllib
import types
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2]
ENGINES = {"smina", "qvina", "qvina-w"}


class ExternalEnginePackaging(unittest.TestCase):
    def test_both_archives_explicitly_exclude_inherited_engine_paths(self):
        project = tomllib.loads((SOURCE / "pyproject.toml").read_text())
        for target in ("wheel", "sdist"):
            excluded = set(project["tool"]["hatch"]["build"]["targets"][target]["exclude"])
            self.assertTrue({"prodock/dock/binary/" + n for n in ENGINES} <= excluded)
        self.assertEqual(project["project"]["version"], "0.6.0")
        self.assertIn("doc/guides", project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"])

    def hook(self, root):
        tree = ast.parse((SOURCE / "hatch_build.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CustomBuildHook")
        scope = {
            "BuildHookInterface": object,
            "Path": Path,
            "platform": platform,
            "os": os,
            "shlex": shlex,
            "subprocess": subprocess,
            "sysconfig": sysconfig,
        }
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "frozen-build-hook", "exec"), scope)
        hook = scope["CustomBuildHook"]()
        hook.root, hook.target_name = str(root), "wheel"
        return hook

    def test_native_helper_build_does_not_require_any_engine_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(platform, "system", return_value="Linux"),
                patch.object(platform, "machine", return_value="x86_64"),
                patch.object(platform, "python_implementation", return_value="CPython"),
                patch.object(sysconfig, "get_config_var", return_value=0),
                patch.object(subprocess, "run") as run,
            ):
                data = {}
                self.hook(root).initialize("standard", data)
            self.assertEqual(data["tag"], "cp311-abi3-linux_x86_64")
            self.assertIs(data["pure_python"], False)
            self.assertIn("prodock/database/_plain_native.abi3.so", data["artifacts"])
            command = run.call_args.args[0]
            self.assertIn(str(root / "prodock/database/_plain_native.cpp"), command)
            self.assertIn("-std=c++11", command)
            self.assertTrue(run.call_args.kwargs["check"])
            self.assertFalse((root / "prodock/dock/binary").exists())

    def test_native_wheel_keeps_its_actual_platform_restriction(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(platform, "system", return_value="Darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux x86-64"):
                self.hook(Path(temporary)).initialize("standard", {})

    def test_sdist_does_not_run_native_build(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(subprocess, "run") as run:
            hook = self.hook(Path(temporary))
            hook.target_name = "sdist"
            hook.initialize("standard", {})
            run.assert_not_called()

    def resolver(self, root):
        source = SOURCE / "prodock/dock/common_binary.py"
        tree = ast.parse(source.read_text())
        method = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_resolve_executable"
        )
        namespace = {
            "Path": Path,
            "os": os,
            "shutil": shutil,
            "__file__": str(root / "package/prodock/dock/common_binary.py"),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        return lambda name: namespace["_resolve_executable"](types.SimpleNamespace(exe_name=name))

    @staticmethod
    def executable(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("external tool placeholder; never executed\n")
        path.chmod(0o700)
        return path.resolve()

    def test_explicit_executable_overrides_path_without_running_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            explicit = self.executable(root / "explicit/qvina2.1")
            self.executable(root / "tools/qvina2.1")
            with patch.dict(os.environ, {"PATH": str(root / "tools")}):
                self.assertEqual(self.resolver(root)(str(explicit)), str(explicit))

    def test_external_path_resolution_without_bundled_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = self.executable(root / "tools/smina")
            with patch.dict(os.environ, {"PATH": str(root / "tools")}):
                self.assertEqual(Path(self.resolver(root)("smina")).resolve(), binary)
            self.assertFalse((root / "package/prodock/dock/binary").exists())

    def test_missing_external_engine_is_an_error_not_another_engine(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.executable(root / "tools/gnina")
            with patch.dict(os.environ, {"PATH": str(root / "tools")}):
                with self.assertRaisesRegex(FileNotFoundError, "Install it on PATH"):
                    self.resolver(root)("smina")


if __name__ == "__main__":
    unittest.main()
