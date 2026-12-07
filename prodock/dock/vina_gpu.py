"""Experimental external AutoDock-Vina-GPU 2.1 adapter (OpenCL, not CUDA)."""

from __future__ import annotations

from pathlib import Path
import math
import subprocess

from .common_binary import BaseBinaryEngine
from .gpu_common import (
    complete_pdbqt_output,
    require_version,
    validate_pdbqt,
    gpu_memory_budget,
    verify_capability_receipt,
)
from .runtime import file_digest, backend_gpu_owner


class VinaGPUEngine(BaseBinaryEngine):
    exe_name = "AutoDock-Vina-GPU-2-1"
    supports_autobox = False
    allowed_engine_options = {
        "thread",
        "search_depth",
        "opencl_binary_path",
        "rilc_bfgs",
        "capability_receipt",
        "experimental",
        "cpu",
        "seed",
        "device",
    }
    flag_map = {k: v for k, v in BaseBinaryEngine.flag_map.items() if k not in {"cpu", "exhaustiveness"}}

    def __init__(self):
        super().__init__()
        self.thread = 8000
        self.search_depth = None
        self.opencl_binary_path = None
        self.rilc_bfgs = 1
        self.capability_receipt = None
        self.experimental = False
        self._metadata = {}

    def set_exhaustiveness(self, value):
        if value is not None:
            raise ValueError("Vina-GPU 2.1 has no exhaustiveness option; choose thread/search_depth explicitly")
        return self

    def set_device(self, value):
        if int(value) != 0:
            raise ValueError("Vina-GPU 2.1 has no device selector; only an isolated single-GPU node is supported")
        return self

    def set_flex(self, value):
        raise ValueError("Flexible receptor docking is not qualified by the Vina-GPU adapter")

    def set_extra_args(self, *args):
        raise ValueError("Vina-GPU raw arguments are disabled; use explicit adapter options")

    def _build_cmd(self, override_exhaustiveness=None, override_nposes=None):
        self.set_exhaustiveness(override_exhaustiveness)
        if int(self.thread) < 1000:
            raise ValueError("Vina-GPU thread must be at least 1000")
        if self.search_depth is not None and int(self.search_depth) < 1:
            raise ValueError("Vina-GPU search_depth must be positive")
        if self.rilc_bfgs not in (0, 1):
            raise ValueError("rilc_bfgs must be 0 or 1")
        cmd = super()._build_cmd(None, override_nposes)
        cmd += ["--thread", str(self.thread), "--rilc_bfgs", str(self.rilc_bfgs)]
        for name in ("search_depth", "opencl_binary_path"):
            value = getattr(self, name)
            if value is not None:
                cmd += ["--" + name, str(value)]
        return cmd

    def run(self, *, exhaustiveness=None, n_poses=None):
        with backend_gpu_owner(self, "vina-gpu"):
            return self._run_owned(exhaustiveness=exhaustiveness, n_poses=n_poses)

    def _run_owned(self, *, exhaustiveness=None, n_poses=None):
        self._validate_ready()
        if not self.experimental:
            raise ValueError(
                "Vina-GPU is experimental; set experimental=True after reviewing its input/device contract"
            )
        if self._autobox_ref is not None:
            raise ValueError("Vina-GPU requires an explicit box")
        validate_pdbqt(self._receptor)
        validate_pdbqt(self._ligand)
        if self._out is None or self._out.suffix.lower() != ".pdbqt":
            raise ValueError("Vina-GPU requires PDBQT output")
        if self.opencl_binary_path is None:
            raise ValueError("Vina-GPU requires a precompiled OpenCL kernel directory")
        for name in ("Kernel1_Opt.bin", "Kernel2_Opt.bin"):
            if not (Path(self.opencl_binary_path) / name).is_file():
                raise FileNotFoundError(Path(self.opencl_binary_path) / name)
        version = require_version(self._resolve_executable(), "2.1")
        visible = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.splitlines()
        if len([line for line in visible if line.strip()]) != 1:
            raise ValueError(
                "Vina-GPU OpenCL isolation is unqualified on a node exposing multiple GPUs; CUDA_VISIBLE_DEVICES"
                " alone is insufficient"
            )
        memory = gpu_memory_budget(0)
        # This upstream engine has no memory cap. A benchmark receipt must
        # delimit the exact settings/input-size envelope before execution.
        receipt = verify_capability_receipt(
            self.capability_receipt, self._resolve_executable(), "vina_gpu_memory_envelope"
        )
        envelope = receipt.get("memory_envelope", {})
        expected_atoms = validate_pdbqt(self._ligand)
        atom_count = len(expected_atoms)
        torsions = sum(line.startswith("BRANCH") for line in self._ligand.read_text().splitlines())
        num_modes = n_poses if n_poses is not None else self._num_modes
        if num_modes is None:
            raise ValueError("Vina-GPU memory qualification requires an explicit n_poses")
        peak = envelope.get("peak_vram_mib")
        if (
            envelope.get("device_uuid") != memory["device_uuid"]
            or envelope.get("receptor_sha256") != file_digest(self._receptor)
            or envelope.get("thread") != int(self.thread)
            or envelope.get("search_depth") != self.search_depth
            or envelope.get("rilc_bfgs") != self.rilc_bfgs
            or any(float(a) > float(b) for a, b in zip(self._size, envelope.get("max_box", [0, 0, 0])))
            or len(envelope.get("max_box", [])) != 3
            or atom_count > envelope.get("max_ligand_atoms", 0)
            or torsions > envelope.get("max_ligand_torsions", -1)
            or num_modes > envelope.get("max_n_poses", 0)
            or not isinstance(peak, (int, float))
            or isinstance(peak, bool)
            or not math.isfinite(peak)
            or not 0 < peak <= memory["budget_mib"]
        ):
            raise ValueError("Vina-GPU run is outside the measured VRAM envelope with 20% headroom")
        self._metadata = {
            "experimental": True,
            "engine_version": version,
            "runtime": "OpenCL",
            "gpu_search": True,
            "device_isolation": "single physical GPU",
            "memory": memory,
            "memory_enforcement": "measured envelope, no native hard cap",
            "thread": self.thread,
            "search_depth": self.search_depth,
        }
        result = super().run(exhaustiveness=exhaustiveness, n_poses=n_poses)
        if not complete_pdbqt_output(self._out, expected_atoms):
            raise RuntimeError("Vina-GPU output is incomplete or does not preserve submitted atom identity")
        return result

    @property
    def metadata(self):
        return dict(self._metadata)
