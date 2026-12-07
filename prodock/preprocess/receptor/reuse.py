"""Verified reuse for the explicitly coordinate-preserving receptor route."""

from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from prodock import reuse
from prodock.reuse import (
    ArtifactCache,
    content_key,
    file_hash,
    source_identity,
    versions,
    publish_artifact_directory,
)

publish_directory = reuse.publish_directory


def _resources():
    """Include force-field resources, rather than trusting a version string alone."""
    spec = importlib.util.find_spec("openmm.app")
    if spec is None or spec.origin is None:
        raise ImportError("OpenMM is required")
    folder = Path(spec.origin).parent / "data"
    return {str(p.relative_to(folder)): file_hash(p) for p in sorted(folder.rglob("*.xml"))}


def prepare_preserved_cached(input_pdb, output_directory, *, cache_dir, publication_policy="auto", **options):
    from .preserved import prepare_preserved_receptor

    source, destination = Path(input_pdb).resolve(), Path(output_directory).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    recipe = {
        "stage": "preserved-receptor-v1",
        "input_sha256": file_hash(source),
        "options": options,
        "versions": versions("openmm", "pdbfixer", "numpy"),
        "source": source_identity(Path(__file__).parent),
        "forcefield_files": _resources(),
    }
    key = content_key(recipe)
    cache = ArtifactCache(Path(cache_dir) / "receptors")
    with cache.lock(key):
        entry = cache.get(key)
        hit = entry is not None
        if entry is None:
            with tempfile.TemporaryDirectory(prefix="prodock-receptor-") as tmp:
                folder = Path(tmp) / "prepared"
                result = prepare_preserved_receptor(source, folder, **options)
                if file_hash(source) != recipe["input_sha256"]:
                    raise ValueError("Receptor input changed during preparation")
                files = {p.name: p for p in folder.iterdir() if p.is_file() and p.name != "preparation.json"}
                cache.put(key, {"recipe": recipe, "result": result}, files)
            entry = cache.get(key)
        if entry is None:
            raise RuntimeError("Receptor cache verification failed")
        payload, files = entry
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".receptor-", dir=destination.parent) as tmp:
            staged = Path(tmp) / "complete"
            staged.mkdir()
            for name, path in files.items():
                shutil.copyfile(path, staged / name)
            result = dict(payload["result"])
            result.update(
                input_path=str(source),
                receptor_pdb=str(destination / "receptor.pdb"),
                topology_path=str(destination / "topology.json"),
                reuse={"hit": hit, "key": key, "recipe": recipe},
            )
            (staged / "preparation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            if file_hash(source) != recipe["input_sha256"]:
                raise ValueError("Receptor input changed during reuse")
            result["publication"] = publish_artifact_directory(staged, destination, policy=publication_policy)
    return result
