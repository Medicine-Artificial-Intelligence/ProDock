"""Locate the GNINA binary that supplies scores and executable provenance."""

from importlib.metadata import distribution, PackageNotFoundError
from pathlib import Path
import shutil


def find_gnina(executable="gnina"):
    """Prefer the installed engine by default; keep explicit executable overrides."""
    if str(executable) == "gnina":
        try:
            binary = distribution("prodock").locate_file("prodock/dock/binary/gnina")
        except PackageNotFoundError:
            binary = Path(__file__).with_name("binary") / "gnina"
        if binary.is_file():
            return str(binary.resolve())
    return shutil.which(str(executable))
