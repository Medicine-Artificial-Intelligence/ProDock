"""Pure packaging and existing resolver controls; never run a docking engine."""

import ast
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sysconfig
import tempfile
import tomllib
import types
import unittest
from unittest.mock import Mock, patch

from packaging.requirements import Requirement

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
        # The build backend lives in pip's isolated build environment.
        source = SOURCE / "hatch_build.py"
        tree = ast.parse(source.read_text())
        tree.body = [
            node for node in tree.body
            if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("hatchling.")
        ]
        namespace = {"BuildHookInterface": object}
        exec(compile(tree, str(source), "exec"), namespace)
        hook = namespace["CustomBuildHook"]()
        hook.root, hook.target_name = str(root), "wheel"
        return hook

    def test_native_wheel_stages_gnina_and_database_helper(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hook = self.hook(root)
            prepare = Mock(side_effect=lambda dest: dest.write_bytes(b"fixture"))
            with (
                patch.object(platform, "system", return_value="Linux"),
                patch.object(platform, "machine", return_value="x86_64"),
                patch.object(platform, "python_implementation", return_value="CPython"),
                patch.object(sysconfig, "get_config_var", return_value=0),
                patch.dict(hook.initialize.__globals__, prepare_gnina=prepare),
                patch.object(subprocess, "run") as run,
            ):
                data = {}
                hook.initialize("standard", data)
            self.assertEqual(data["tag"], "cp311-abi3-linux_x86_64")
            self.assertIs(data["pure_python"], False)
            self.assertIn("prodock/database/_plain_native.abi3.so", data["artifacts"])
            self.assertEqual(data["shared_scripts"], {"prodock/dock/binary/gnina-cli": "gnina"})
            staged = prepare.call_args.args[0]
            self.assertEqual(data["force_include"][str(staged)], "prodock/dock/binary/gnina")
            self.assertEqual(staged.read_bytes(), b"fixture")
            self.assertIn(str(root / "prodock/database/_plain_native.cpp"), run.call_args.args[0])
            self.assertIn("-std=c++11", run.call_args.args[0])
            self.assertTrue(run.call_args.kwargs["check"])
            hook.finalize("standard", data, "fixture.whl")
            self.assertFalse(staged.exists())

    def test_offline_asset_checksum_precedes_elf_relocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            src, dest = root / "source", root / "staged"
            src.write_bytes(b"GNINA fixture")
            module = self.hook(root).initialize.__globals__
            with patch.dict(os.environ, PRODOCK_GNINA_BINARY=str(src)), patch.object(subprocess, "run") as relocate:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    module["prepare_gnina"](dest)
                relocate.assert_not_called()
                with patch.dict(module, GNINA_SHA256=hashlib.sha256(src.read_bytes()).hexdigest()):
                    module["prepare_gnina"](dest)
                self.assertEqual(src.read_bytes(), dest.read_bytes())
                self.assertTrue(os.access(dest, os.X_OK))
                self.assertIn("$ORIGIN/../../../nvidia/cudnn/lib", relocate.call_args.args[0][-2])
                self.assertEqual(str(dest), relocate.call_args.args[0][-1])

    def test_macos_wheel_uses_python_without_linux_assets_or_launcher(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(platform, "system", return_value="Darwin"):
            for machine in ("arm64", "x86_64"):
                with self.subTest(machine=machine), patch.object(platform, "machine", return_value=machine):
                    hook = self.hook(Path(temporary))
                    data = {}
                    with patch.dict(hook.initialize.__globals__, prepare_gnina=Mock()) as module, patch.object(
                        subprocess, "run"
                    ) as run:
                        hook.initialize("standard", data)
                        module["prepare_gnina"].assert_not_called()
                        run.assert_not_called()
                    self.assertEqual(data, {"tag": "py3-none-macosx_11_0_universal2"})
                    hook.finalize("standard", data, "fixture.whl")

    def test_nvidia_dependencies_apply_only_to_linux_x86_64(self):
        project = tomllib.loads((SOURCE / "pyproject.toml").read_text())
        runtimes = [Requirement(dep) for dep in project["project"]["dependencies"] if dep.startswith("nvidia-")]
        self.assertTrue(runtimes)
        for req in runtimes:
            for system, arch in (("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "arm64"), ("darwin", "x86_64")):
                with self.subTest(package=req.name, system=system, arch=arch):
                    self.assertIsNotNone(req.marker)
                    self.assertEqual(
                        req.marker.evaluate({"sys_platform": system, "platform_machine": arch}),
                        (system, arch) == ("linux", "x86_64"),
                    )

    def test_unsupported_platform_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(platform, "system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "Supported build platforms"):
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

    def test_gnina_default_is_installed_engine_and_absolute_override_is_preserved(self):
        from prodock.dock.gnina_executable import find_gnina

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packaged = self.executable(root / "site/prodock/dock/binary/gnina")
            external = self.executable(root / "tools/gnina")
            with (
                patch("prodock.dock.gnina_executable.distribution") as installed,
                patch.dict(os.environ, PATH=str(external.parent)),
            ):
                installed.return_value.locate_file.return_value = packaged
                self.assertEqual(Path(find_gnina()), packaged)
                self.assertEqual(Path(find_gnina(external)), external)
                packaged.unlink()
                self.assertEqual(Path(find_gnina()), external)

    def test_missing_external_engine_is_an_error_not_another_engine(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.executable(root / "tools/gnina")
            with patch.dict(os.environ, {"PATH": str(root / "tools")}):
                with self.assertRaisesRegex(FileNotFoundError, "Install it on PATH"):
                    self.resolver(root)("smina")


if __name__ == "__main__":
    unittest.main()
