from __future__ import annotations

from .common_binary import BaseBinaryEngine
from .gnina_executable import find_gnina
from .gpu_common import require_version
from .runtime import backend_gpu_owner


class GninaEngine(BaseBinaryEngine):
    """gnina command-line backend."""

    exe_name = "gnina"
    supports_autobox = True

    def __init__(self, preset="legacy"):
        super().__init__()
        if preset not in {"legacy", "default", "fast", "default1.0"}:
            raise ValueError("Unknown GNINA preset")
        self.preset = preset
        self.cnn = None if preset in {"legacy", "default"} else preset
        self.cnn_scoring = None if preset == "legacy" else "rescore"
        self.device = None
        self.no_gpu = False
        self._version_text = None
        self.sdf_resonance_normalization = False
        self._sdf_transport_metadata = None

    def _resolve_executable(self):
        if self.exe_name == "gnina":
            binary = find_gnina()
            if binary:
                return binary
        return super()._resolve_executable()

    def set_sdf_resonance_normalization(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("sdf_resonance_normalization must be a boolean")
        self.sdf_resonance_normalization = enabled
        return self

    def set_cnn(self, value):
        self.cnn = str(value)
        return self

    def set_cnn_scoring(self, value):
        if value not in {"none", "rescore", "refinement", "metrorescore", "metrorefine", "all"}:
            raise ValueError("Unsupported GNINA CNN scoring mode")
        self.cnn_scoring = value
        return self

    def set_device(self, value):
        if int(value) < 0:
            raise ValueError("GNINA device must be nonnegative")
        self.device = int(value)
        return self

    def set_no_gpu(self, value):
        self.no_gpu = bool(value)
        return self

    def _build_cmd(self, override_exhaustiveness=None, override_nposes=None):
        cmd = super()._build_cmd(override_exhaustiveness, override_nposes)
        for name in ("cnn", "cnn_scoring", "device"):
            value = getattr(self, name)
            if value is not None:
                cmd += ["--" + name, str(value)]
        if self.no_gpu:
            cmd.append("--no_gpu")
        return cmd

    def run(self, *, exhaustiveness=None, n_poses=None):
        with backend_gpu_owner(self, "gnina"):
            if self.preset != "legacy":
                self._version_text = require_version(self._resolve_executable(), "1.3.3")
            self._sdf_transport_metadata = None
            if not self.sdf_resonance_normalization:
                return super().run(exhaustiveness=exhaustiveness, n_poses=n_poses)
            from pathlib import Path
            import tempfile
            from .sdf_transport import prepare_sdf_transport

            original = self._ligand
            if original is None:
                raise ValueError("Ligand input is required")
            with tempfile.TemporaryDirectory(prefix="prodock-gnina-transport-") as work:
                transport = Path(work) / "ligand.sdf"
                report = prepare_sdf_transport(original, transport)
                self._sdf_transport_metadata = report
                try:
                    if report["changed"]:
                        self._ligand = transport
                    return super().run(exhaustiveness=exhaustiveness, n_poses=n_poses)
                finally:
                    self._ligand = original

    @property
    def metadata(self):
        return {
            "sdf_transport": self._sdf_transport_metadata,
            "preset": self.preset,
            "engine_version": self._version_text,
            "cnn": self.cnn or "binary_default",
            "cnn_scoring": self.cnn_scoring or "binary_default",
            "gpu_role": "disabled" if self.no_gpu or self.cnn_scoring == "none" else "CNN scoring/refinement",
            "gpu_search_qualified": False,
        }
