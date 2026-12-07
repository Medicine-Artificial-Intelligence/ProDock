"""Opt-in Uni-Dock 1.2 CUDA search, using prepared PDBQT without conversion."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import tempfile
import time

from .common_binary import BaseBinaryEngine
from .gpu_common import (
    atomic_copy,
    complete_pdbqt_output,
    gpu_memory_budget,
    require_version,
    run_captured,
    validate_pdbqt,
    verify_capability_receipt,
)
from .runtime import compatibility_key, gpu_device, gpu_owner


_SEARCH_POLICIES = {"fast": (128, 20), "balanced": (384, 40), "detailed": (512, 40)}


def _search_integer(value, name, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Uni-Dock {name} must be an integer >= {minimum}")
    return value


def resolve_search_policy(task):
    """Resolve an explicit GPU search policy before grouping and checkpointing.

    ``legacy`` preserves the existing command, including omitted flags. Named
    policies are opt-in scientific settings, not equivalent-search speedups.
    A non-null contradictory value is rejected: callers whose common CPU
    configuration defaults to exhaustiveness 8 must explicitly pass None when
    selecting a named GPU policy. The returned payload is a copy and resolution
    is idempotent, including its provenance.
    """
    payload = {
        **task,
        "engine_options": dict(task.get("engine_options") or {}),
        "execution_context": dict(task.get("execution_context") or {}),
    }
    options = payload["engine_options"]
    policy = options.get("search_policy", "legacy")
    if not isinstance(policy, str) or policy not in {"legacy", "custom", *_SEARCH_POLICIES}:
        raise ValueError("Uni-Dock search_policy must be legacy, fast, balanced, detailed, or custom")
    chains, steps = payload.get("exhaustiveness"), options.get("max_step")
    if policy in _SEARCH_POLICIES:
        expected_chains, expected_steps = _SEARCH_POLICIES[policy]
        for value, expected, name in (
            (chains, expected_chains, "exhaustiveness"),
            (steps, expected_steps, "max_step"),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value != expected):
                raise ValueError(
                    f"Uni-Dock search_policy={policy!r} requires {name}=None or {expected}; "
                    f"received {value!r}. Clear inherited CPU search settings explicitly."
                )
        chains, steps = expected_chains, expected_steps
        payload["exhaustiveness"], options["max_step"] = chains, steps
    elif policy == "custom":
        chains = _search_integer(chains, "custom exhaustiveness")
        steps = _search_integer(steps, "custom max_step", minimum=0)

    # Uni-Dock 1.2's gpu_batch default branch overrides max_step too when the
    # exhaustiveness flag is absent. Preserve that behavior in legacy mode,
    # and report effective settings rather than misleading requested values.
    native_default = policy == "legacy" and chains is None
    effective_chains = 384 if native_default else chains
    effective_steps = 40 if native_default else steps
    payload["execution_context"]["unidock_search_policy"] = {
        "name": policy,
        "chain_count": effective_chains,
        "max_step": effective_steps,
        "step_rule": "capped_heuristic" if effective_steps is not None and effective_steps > 0 else "heuristic",
        "native_batch_default": native_default,
        "requested_pose_cap": payload.get("n_poses"),
        "candidate_cap_before_clustering": effective_chains,
        "scientific_qualification": "legacy" if policy == "legacy" else "experimental",
    }
    return payload


class UniDockEngine(BaseBinaryEngine):
    exe_name = "unidock"
    supports_autobox = False
    allowed_engine_options = {
        "device",
        "headroom",
        "capability_receipt",
        "search_policy",
        "max_step",
        "refine_step",
        "energy_range",
        "min_rmsd",
        "scoring",
        "cpu",
        "seed",
    }
    flag_map = {k: v for k, v in BaseBinaryEngine.flag_map.items() if k not in {"ligand", "out", "log"}}

    def __init__(self):
        super().__init__()
        self.device = 0
        self.headroom = 0.20
        self.capability_receipt = None
        self.search_policy = "legacy"
        self.max_step = None
        self.refine_step = None
        self.energy_range = None
        self.min_rmsd = None
        self.scoring = "vina"
        self._metadata = {}

    @property
    def metadata(self):
        return dict(self._metadata)

    def set_device(self, value):
        if int(value) < 0:
            raise ValueError("Uni-Dock device must be nonnegative")
        self.device = int(value)
        return self

    def set_flex(self, value):
        raise ValueError("Flexible receptor docking is not qualified by the Uni-Dock adapter")

    def set_extra_args(self, *args):
        raise ValueError("Uni-Dock raw arguments are disabled; use explicit adapter options")

    def _batch_command(self, inputs, directory, budget):
        resolved = resolve_search_policy(
            {
                "exhaustiveness": self._exhaustiveness,
                "engine_options": {"search_policy": self.search_policy, "max_step": self.max_step},
            }
        )
        cmd = super()._build_cmd(override_exhaustiveness=resolved.get("exhaustiveness"))
        cmd[0] = self._resolve_executable()
        cmd += [
            "--gpu_batch",
            *map(str, inputs),
            "--dir",
            str(directory),
            "--device_id",
            str(self.device),
            "--max_gpu_memory",
            str(budget),
            "--scoring",
            self.scoring,
        ]
        for name in ("max_step", "refine_step", "energy_range", "min_rmsd"):
            value = resolved["engine_options"].get("max_step") if name == "max_step" else getattr(self, name)
            if value is not None:
                cmd += ["--" + name, str(value)]
        return cmd

    def run(self, *, exhaustiveness=None, n_poses=None):
        self._validate_ready()
        from .batch import DockTask

        task = DockTask(
            job_id="single",
            receptor_id="single",
            ligand_id="single",
            engine_name="unidock",
            receptor=str(self._receptor),
            ligand=str(self._ligand),
            center=self._center,
            size=self._size,
            exhaustiveness=exhaustiveness if exhaustiveness is not None else self._exhaustiveness,
            n_poses=n_poses if n_poses is not None else self._num_modes,
            cpu=self._cpu,
            seed=self._seed,
            executable=self._resolve_executable(),
            out_path=str(self._out) if self._out else None,
            log_path=str(self._log) if self._log else None,
            timeout=self._timeout,
            engine_options={
                name: getattr(self, name)
                for name in (
                    "device",
                    "headroom",
                    "capability_receipt",
                    "search_policy",
                    "max_step",
                    "refine_step",
                    "energy_range",
                    "min_rmsd",
                    "scoring",
                )
            },
        )
        # Direct and SingleDock calls acquire ownership too. A verified outer
        # BatchDock lease is reused by the runtime without nested locking.
        result = run_task_batch([asdict(task)])[0]
        self._metadata, self._last_called = result["metadata"], result["called"]
        if not result["success"]:
            raise RuntimeError(result["error"])
        return self


def _configured(task):
    task = resolve_search_policy(task)
    engine = UniDockEngine()
    allowed = engine.allowed_engine_options
    options = task.get("engine_options") or {}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unsupported Uni-Dock options: {sorted(unknown)}")
    if task.get("autobox_ref") or task.get("center") is None or task.get("size") is None:
        raise ValueError("Uni-Dock requires an explicit box; autoboxing would change the input contract")
    if any(float(v) <= 0 or float(v) > 30 for v in task["size"]):
        raise ValueError("Uni-Dock 1.2 adapter requires box dimensions in (0, 30] Å")
    if task.get("out_path") is None or Path(task["out_path"]).suffix.lower() != ".pdbqt":
        raise ValueError("Uni-Dock requires an explicit PDBQT output path")
    engine.set_receptor(task["receptor"], validate=True)
    engine.set_ligand(task["ligand"])
    engine.set_box(task["center"], task["size"])
    engine.set_exhaustiveness(task.get("exhaustiveness"))
    engine.set_num_modes(task.get("n_poses"))
    engine.set_cpu(options.get("cpu", task.get("cpu")))
    engine.set_seed(options.get("seed", task.get("seed")))
    engine.set_timeout(task.get("timeout"))
    if task.get("executable"):
        engine.set_executable(task["executable"])
    for name, value in options.items():
        if name not in {"cpu", "seed"}:
            setattr(engine, name, value)
    engine.set_device(engine.device)
    if engine.scoring not in {"vina", "vinardo"}:
        raise ValueError("Uni-Dock adapter supports vina/vinardo; AD4 requires a separate map contract")
    validate_pdbqt(Path(task["receptor"]))
    return engine


def run_task_batch(tasks, *, own_gpu=True):
    """One receptor/settings group; split only unfinished tasks after a true OOM.

    No task is retried for parse errors, invalid outputs, or arbitrary nonzero
    exit codes. Successful identities are retained across an OOM split. The
    engine seed is forwarded unchanged; exact pose equality across batch sizes
    is an empirical qualification question, not an adapter guarantee.
    """
    from .batch import DockResult

    if not tasks:
        return []
    tasks = [resolve_search_policy(task) for task in tasks]
    if len({compatibility_key(task) for task in tasks}) != 1:
        raise ValueError("Uni-Dock batch mixes receptor, box, model, device or run settings")
    if len({task["job_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate Uni-Dock task identity")
    device = gpu_device(tasks[0])
    if own_gpu:
        with gpu_owner(device):
            return run_task_batch(tasks, own_gpu=False)
    started = time.monotonic()
    results = {}

    def result(task, success, error=None, metadata=None, called=None):
        return asdict(
            DockResult(
                **{
                    k: task.get(k)
                    for k in ("job_id", "receptor_id", "engine_name", "ligand_id", "out_path", "log_path")
                },
                success=success,
                error=error,
                called=called,
                elapsed=time.monotonic() - started,
                metadata=metadata or {},
            )
        )

    try:
        engine = _configured(tasks[0])
        executable = engine._resolve_executable()
        version = require_version(executable, "1.2.0")
        receipt = verify_capability_receipt(
            engine.capability_receipt, executable, "unidock_max_gpu_memory_respected"
        )
        memory = gpu_memory_budget(engine.device, engine.headroom)
        valid = []
        atoms = {}
        for task in tasks:
            try:
                atoms[task["job_id"]] = validate_pdbqt(Path(task["ligand"]))
                valid.append(task)
            except Exception as exc:
                results[task["job_id"]] = result(task, False, str(exc))
        with tempfile.TemporaryDirectory(prefix="prodock-unidock-") as temp:
            work = Path(temp)
            # Snapshot receptor too: later input edits cannot alter this batch.
            receptor = work / "receptor.pdbqt"
            shutil.copyfile(engine._receptor, receptor)
            engine.set_receptor(receptor)
            prepared = {}
            for task in valid:
                name = hashlib.sha256(task["job_id"].encode()).hexdigest()
                ligand = work / (name + ".pdbqt")
                shutil.copyfile(task["ligand"], ligand)
                prepared[task["job_id"]] = ligand
            attempt_count = 0

            def execute(remaining, depth=0):
                nonlocal attempt_count
                if not remaining:
                    return
                attempt_count += 1
                output = work / f"attempt-{attempt_count}"
                output.mkdir()
                log = output / "engine.log"
                command = engine._batch_command(
                    [prepared[t["job_id"]] for t in remaining], output, memory["budget_mib"]
                )
                called = shlex.join(command)
                metadata = {
                    "engine_version": version,
                    "gpu_search": True,
                    "runtime": "CUDA",
                    "search_policy": tasks[0]["execution_context"]["unidock_search_policy"],
                    "memory": memory,
                    "capability_receipt": receipt,
                    "batch_size": len(remaining),
                    "split_depth": depth,
                    "seed": engine._seed,
                    "batch_identity": hashlib.sha256(
                        json.dumps([t["job_id"] for t in remaining]).encode()
                    ).hexdigest(),
                    "batch_members": [t["job_id"] for t in remaining],
                    "requested_batch_size": tasks[0]
                    .get("execution_context", {})
                    .get("gpu_batch_size", len(tasks)),
                }
                try:
                    env = {**os.environ, "OMP_NUM_THREADS": str(engine._cpu or 1)}
                    returncode = run_captured(command, log=log, timeout=engine._timeout, env=env)
                    error = None if returncode == 0 else f"Uni-Dock exited with status {returncode}"
                except Exception as exc:
                    returncode, error = -1, str(exc)
                tail = log.read_text(errors="replace")[-16384:] if log.is_file() else ""
                unfinished = []
                for slot, task in enumerate(remaining):
                    pose = output / (prepared[task["job_id"]].stem + "_out.pdbqt")
                    if complete_pdbqt_output(pose, atoms[task["job_id"]]):
                        atomic_copy(pose, Path(task["out_path"]))
                        if task.get("log_path") and log.is_file():
                            atomic_copy(log, Path(task["log_path"]))
                        results[task["job_id"]] = result(
                            task, True, metadata={**metadata, "batch_slot": slot}, called=called
                        )
                    else:
                        unfinished.append(task)
                oom = returncode != 0 and any(
                    token in tail.lower()
                    for token in (
                        "out of memory",
                        "insufficient memory",
                        "cudaerrormemoryallocation",
                        "cuda error 2:",
                    )
                )
                if oom and len(unfinished) > 1:
                    middle = (len(unfinished) + 1) // 2
                    execute(unfinished[:middle], depth + 1)
                    execute(unfinished[middle:], depth + 1)
                elif oom and unfinished and len(remaining) > 1:
                    # A successful sibling may leave one unfinished request.
                    # Give it one fresh singleton attempt; len(remaining)==1
                    # on that attempt prevents an unbounded singleton retry.
                    execute(unfinished, depth + 1)
                else:
                    for task in unfinished:
                        results[task["job_id"]] = result(
                            task,
                            False,
                            error or "Uni-Dock produced no complete identity-matched output",
                            {**metadata, "diagnostic_tail": tail},
                            called,
                        )

            execute(valid)
    except Exception as exc:
        for task in tasks:
            results.setdefault(task["job_id"], result(task, False, str(exc)))
    return [results[task["job_id"]] for task in tasks]
