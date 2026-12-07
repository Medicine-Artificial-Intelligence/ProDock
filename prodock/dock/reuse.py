"""Safe task reuse around the normal BatchDock worker."""

from pathlib import Path
import os
import tempfile
import time

from prodock.reuse import ArtifactCache, atomic_copy, content_key, file_hash, source_identity, versions


def run_cached_task(task, runner):
    from .single import SingleDock

    started = time.monotonic()
    request = dict(task)
    cache_root = request.pop("reuse_cache_dir")

    def bypass(reason):
        result = runner(request)
        result.setdefault("metadata", {})["reuse"] = {"hit": False, "reason": reason}
        return result

    if not request.get("out_path"):
        return bypass("an explicit output artifact is required")
    sd = SingleDock(engine=request["engine_name"])
    backend = sd._backend
    from .vina import VinaEngine
    from .smina import SminaEngine
    from .qvina import QVinaEngine

    if type(backend) not in {VinaEngine, SminaEngine, QVinaEngine}:
        return bypass("backend does not have a verified reuse identity")
    options = request.get("engine_options") or {}
    # Options that redirect inputs/outputs bypass reuse rather than undermining
    # the captured task identity or writing outside the private staging directory.
    allowed = {
        "seed",
        "cpu",
        "sf_name",
        "verbosity",
        "no_refine",
        "reuse_maps",
        "energy_range",
        "min_rmsd",
        "exhaustiveness",
        "num_modes",
    }
    if set(options) - allowed:
        return bypass("engine options require the uncached compatibility path")
    if not options.get("seed", request.get("seed")):
        return bypass("explicit nonzero seed required")
    if request.get("executable"):
        sd.set_executable(request["executable"])
    sd.apply_engine_options(options)
    executable = None
    if hasattr(backend, "_resolve_executable"):
        executable = Path(backend._resolve_executable()).resolve()
    inputs = {
        name: Path(request[name]).resolve() for name in ("receptor", "ligand", "autobox_ref") if request.get(name)
    }
    # Additional engine option files (e.g. explicitly provided model weights) are
    # dependencies. Directories are unsupported rather than incompletely hashed.
    option_files = {}

    def dependencies(value, prefix=""):
        if isinstance(value, dict):
            for k, v in value.items():
                dependencies(v, prefix + "/" + str(k))
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                dependencies(v, prefix + "/" + str(i))
        elif isinstance(value, (str, Path)):
            try:
                p = Path(value)
                if p.is_dir():
                    raise ValueError("Directory-valued engine dependencies cannot be reused")
                if p.is_file():
                    option_files[prefix] = file_hash(p)
            except OSError:
                pass

    dependencies(request.get("engine_options", {}))
    hashes = {name: file_hash(path) for name, path in inputs.items()}
    config = {k: v for k, v in request.items() if k not in {"out_path", "log_path", "retries", "timeout", *inputs}}
    recipe = {
        "stage": "docking-v1",
        "settings": config,
        "inputs": hashes,
        "option_files": option_files,
        "versions": versions("vina"),
        "source": source_identity(Path(__file__).parent),
        "executable": file_hash(executable) if executable else None,
        "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    key = content_key(recipe)
    cache = ArtifactCache(Path(cache_root) / "docking")
    with cache.lock(key):
        cached = cache.get(key)
        hit = cached is not None
        if cached is None:
            with tempfile.TemporaryDirectory(prefix="prodock-dock-") as temporary:
                work = Path(temporary)
                execution = dict(request)
                for name, path in inputs.items():
                    snapshot = work / (name + path.suffix)
                    atomic_copy(path, snapshot)
                    if file_hash(snapshot) != hashes[name]:
                        raise RuntimeError("Docking input changed while snapshotting")
                    execution[name] = str(snapshot)
                # Do not collide with caller files during an interrupted attempt.
                execution["out_path"] = str(work / "poses.pdbqt")
                execution["log_path"] = str(work / "dock.log")
                result = runner(execution)
                if not result["success"]:
                    return {**result, "out_path": request.get("out_path"), "log_path": request.get("log_path")}
                output = Path(execution["out_path"])
                if not output.is_file() or not output.stat().st_size:
                    raise RuntimeError("Successful docking produced no pose artifact")
                if executable and file_hash(executable) != recipe["executable"]:
                    raise RuntimeError("Docking executable changed during calculation")
                current_options = dict(option_files)
                option_files.clear()
                dependencies(request.get("engine_options", {}))
                if option_files != current_options:
                    raise RuntimeError("Engine dependency changed during calculation")
                files = {"poses.pdbqt": output}
                if Path(execution["log_path"]).is_file():
                    files["dock.log"] = Path(execution["log_path"])
                cache.put(key, {"recipe": recipe, "result": result}, files)
            cached = cache.get(key)
        if cached is None:
            raise RuntimeError("Could not verify published docking cache entry")
        payload, files = cached
        for field, name in (("out_path", "poses.pdbqt"), ("log_path", "dock.log")):
            if request.get(field) and name in files:
                atomic_copy(files[name], request[field])
        result = dict(payload["result"])
        result.update(
            {
                k: request.get(k)
                for k in ("job_id", "receptor_id", "ligand_id", "engine_name", "out_path", "log_path")
            }
        )
        result["elapsed"] = time.monotonic() - started
        result["metadata"] = {**result.get("metadata", {}), "reuse": {"hit": hit, "key": key, "recipe": recipe}}
        return result
