"""Environment for native programs that load their own Open Babel libraries."""

from importlib.util import find_spec
import os
from pathlib import Path


def native_engine_env(executable):
    """Omit Python-wheel plugin and data paths from an external engine's environment."""
    variables = (("BABEL_LIBDIR", "lib"), ("BABEL_DATADIR", "share"))
    if not any(os.environ.get(key) for key, _ in variables):
        return None  # Inherit the environment without copying it.

    spec = find_spec("openbabel")
    if spec is None or not spec.origin:
        return None
    package = Path(spec.origin).resolve().parent
    if Path(executable).resolve().is_relative_to(package):
        return None

    # openbabel-wheel sets these to <package>/{lib,share}/openbabel/<version>
    # on import. A separately built engine needs plugins with its own C++ ABI.
    env = os.environ.copy()
    for key, directory in variables:
        value = env.get(key)
        if value and os.pathsep not in value and Path(value).resolve().parent == package / directory / "openbabel":
            del env[key]
    return env
