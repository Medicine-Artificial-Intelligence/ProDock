from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    tqdm = None  # type: ignore

from .config import BatchConfig, DockRow, ReceptorSpec
from .pool_control import cancelling_pool, worker_cancellation
from .runtime import (
    Checkpoint,
    IdentitySnapshot,
    atomic_json,
    compatibility_key,
    cpu_allocation,
    gpu_device,
    gpu_owner,
    prepare_payload,
    task_identity,
)

PathLike = Union[str, Path]
Vec3 = Tuple[float, float, float]
_USE_CONFIGURED_COSTS = object()


def prepare_execution_payload(payload, workers, allocation):
    """Resolve resource and backend settings before grouping or certification.

    The preparation/docking streaming coordinator shares this boundary with
    BatchDock. In particular, a named GPU search policy must not acquire an
    identity from unresolved CPU-oriented settings.
    """
    prepared = prepare_payload(payload, workers, allocation)
    if prepared["engine_name"].lower() == "unidock":
        from .unidock import resolve_search_policy

        prepared = resolve_search_policy(prepared)
    return prepared


def validate_worker_result(payload, raw):
    """Reject results that do not belong to the submitted immutable task."""
    for key in ("job_id", "ligand_id", "receptor_id", "engine_name", "out_path", "log_path"):
        if raw.get(key) != payload.get(key):
            raise RuntimeError(f"Worker returned mismatched {key} for {payload['job_id']!r}")


def _snapshot_estimated_costs(
    estimated_costs: Optional[Mapping[str, float]],
) -> Optional[Dict[str, float]]:
    if estimated_costs is None:
        return None
    if not isinstance(estimated_costs, Mapping):
        raise ValueError("estimated_costs must be a mapping keyed by job ID")
    costs = dict(estimated_costs)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value <= 0
        or (isinstance(value, float) and not math.isfinite(value))
        for value in costs.values()
    ):
        raise ValueError("Each estimated cost must be a positive finite number")
    return costs


def cancellable_worker_batch(payloads):
    with worker_cancellation():
        return worker_process_batch(payloads)


@dataclass
class DockTask:
    """
    Concrete docking task consumed by the batch worker.

    A :class:`DockTask` is the normalized unit of work produced by
    :class:`BatchDock`. It contains fully resolved receptor, ligand, engine,
    path, and runtime parameters ready to be executed by
    :func:`worker_process_job_using_singledock`.

    :param job_id:
        Unique job identifier, typically composed from receptor id, engine name,
        and ligand id.
    :type job_id: str

    :param receptor_id:
        Logical receptor identifier for grouping and reporting.
    :type receptor_id: str

    :param engine_name:
        Docking engine key, for example ``"vina"`` or ``"qvina"``.
    :type engine_name: str

    :param ligand_id:
        Logical ligand identifier for grouping and reporting.
    :type ligand_id: str

    :param receptor:
        Receptor input file path.
    :type receptor: str

    :param ligand:
        Ligand input file path.
    :type ligand: str

    :param center:
        Optional docking box center.
    :type center: Optional[Vec3]

    :param size:
        Optional docking box size.
    :type size: Optional[Vec3]

    :param autobox_ref:
        Optional reference structure used for autoboxing when an explicit box is
        not provided.
    :type autobox_ref: Optional[str]

    :param autobox_pad:
        Optional padding added around the autobox reference.
    :type autobox_pad: Optional[float]

    :param exhaustiveness:
        Optional docking exhaustiveness value.
    :type exhaustiveness: Optional[int]

    :param n_poses:
        Optional number of output poses to request.
    :type n_poses: Optional[int]

    :param cpu:
        Optional CPU count.
    :type cpu: Optional[int]

    :param seed:
        Optional random seed.
    :type seed: Optional[int]

    :param executable:
        Optional explicit backend executable path.
    :type executable: Optional[str]

    :param engine_options:
        Additional engine-specific options to apply before running.
    :type engine_options: Dict[str, Any]

    :param out_path:
        Output docking pose path.
    :type out_path: Optional[str]

    :param log_path:
        Log file path.
    :type log_path: Optional[str]

    :param retries:
        Number of times the task may be retried upon failure.
    :type retries: int

    :param timeout:
        Optional wall-clock timeout enforced by supported binary backends.
    :type timeout: Optional[float]
    """

    job_id: str
    receptor_id: str
    engine_name: str
    ligand_id: str
    receptor: str
    ligand: str
    center: Optional[Vec3] = None
    size: Optional[Vec3] = None
    autobox_ref: Optional[str] = None
    autobox_pad: Optional[float] = None
    exhaustiveness: Optional[int] = None
    n_poses: Optional[int] = None
    cpu: Optional[int] = None
    seed: Optional[int] = None
    executable: Optional[str] = None
    engine_options: Dict[str, Any] = field(default_factory=dict)
    out_path: Optional[str] = None
    log_path: Optional[str] = None
    retries: int = 1
    timeout: Optional[float] = None
    reuse_cache_dir: Optional[str] = None
    execution_context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DockResult:
    """
    Result record returned for each completed docking task.

    :param job_id:
        Unique job identifier of the executed task.
    :type job_id: str

    :param receptor_id:
        Receptor identifier associated with the task.
    :type receptor_id: str

    :param engine_name:
        Docking engine key used for the task.
    :type engine_name: str

    :param ligand_id:
        Ligand identifier associated with the task.
    :type ligand_id: str

    :param success:
        Whether the task completed successfully.
    :type success: bool

    :param out_path:
        Output docking pose path, if defined.
    :type out_path: Optional[str]

    :param log_path:
        Log file path, if defined.
    :type log_path: Optional[str]

    :param called:
        Backend-reported command line or invocation summary, if available.
    :type called: Optional[str]

    :param error:
        Human-readable error message on failure.
    :type error: Optional[str]

    :param traceback:
        Python traceback captured on failure.
    :type traceback: Optional[str]

    :param elapsed:
        Elapsed wall-clock time in seconds.
    :type elapsed: Optional[float]

    :param metadata:
        Additional backend metadata emitted during the run.
    :type metadata: Dict[str, Any]
    """

    job_id: str
    receptor_id: str
    engine_name: str
    ligand_id: str
    success: bool
    out_path: Optional[str]
    log_path: Optional[str]
    called: Optional[str] = None
    error: Optional[str] = None
    traceback: Optional[str] = None
    elapsed: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def worker_process_job_using_singledock(task_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one task while holding exclusive ownership of its GPU, if any."""
    with gpu_owner(gpu_device(task_dict)):
        return _run_task(task_dict)


def worker_process_batch(payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if payloads[0]["engine_name"].lower() == "unidock":
        from .unidock import run_task_batch

        return run_task_batch(payloads)
    return [worker_process_job_using_singledock(payload) for payload in payloads]


def _run_task(task_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute one serialized :class:`DockTask` using :class:`SingleDock`.

    This function is intentionally top-level so it can be pickled and used by
    :class:`concurrent.futures.ProcessPoolExecutor`.

    The input and output are plain dictionaries to simplify cross-process
    transport. Internally, the function reconstructs a :class:`DockTask`,
    performs the docking run, and returns a serialized :class:`DockResult`.

    :param task_dict:
        Serialized docking task dictionary, typically produced by
        :func:`dataclasses.asdict`.
    :type task_dict: Dict[str, Any]

    :returns:
        Serialized docking result dictionary.
    :rtype: Dict[str, Any]

    Example
    -------
    .. code-block:: python

        task = DockTask(
            job_id="4WKQ:qvina:erlotinib",
            receptor_id="4WKQ",
            engine_name="qvina",
            ligand_id="erlotinib",
            receptor="4WKQ.pdbqt",
            ligand="erlotinib.pdbqt",
        )
        result = worker_process_job_using_singledock(asdict(task))
    """
    if task_dict.get("reuse_cache_dir"):
        from .reuse import run_cached_task

        try:
            return run_cached_task(task_dict, _run_task)
        except Exception as exc:
            return asdict(
                DockResult(
                    job_id=task_dict["job_id"],
                    receptor_id=task_dict["receptor_id"],
                    engine_name=task_dict["engine_name"],
                    ligand_id=task_dict["ligand_id"],
                    success=False,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    out_path=task_dict.get("out_path"),
                    log_path=task_dict.get("log_path"),
                )
            )
    start = time.time()
    task = DockTask(**task_dict)

    try:
        from .single import SingleDock
    except Exception as exc:  # pragma: no cover - packaging failure path
        return asdict(
            DockResult(
                job_id=task.job_id,
                receptor_id=task.receptor_id,
                engine_name=task.engine_name,
                ligand_id=task.ligand_id,
                success=False,
                out_path=task.out_path,
                log_path=task.log_path,
                error=f"Failed to import SingleDock: {exc}",
                traceback=traceback.format_exc(),
                elapsed=time.time() - start,
            )
        )

    attempt = 0
    last_error: Optional[BaseException] = None
    last_trace: Optional[str] = None

    while attempt < max(1, task.retries):
        attempt += 1
        staged: Dict[str, str] = {}
        try:
            sd = SingleDock(engine=task.engine_name)
            sd.set_receptor(task.receptor, validate=False)
            sd.set_ligand(task.ligand)

            if task.center is not None and task.size is not None:
                sd.set_box(task.center, task.size)
            elif task.autobox_ref is not None:
                sd.enable_autobox(task.autobox_ref, padding=task.autobox_pad)

            if task.exhaustiveness is not None:
                sd.set_exhaustiveness(task.exhaustiveness)
            if task.n_poses is not None:
                sd.set_num_modes(task.n_poses)
            if task.cpu is not None:
                sd.set_cpu(task.cpu)
            if task.seed is not None:
                sd.set_seed(task.seed)
            if task.executable:
                sd.set_executable(task.executable)
            if task.engine_options:
                sd.apply_engine_options(task.engine_options)

            if task.timeout is not None:
                setter = getattr(sd._backend, "set_timeout", None)
                if not callable(setter):
                    raise ValueError(
                        f"{task.engine_name} does not support a hard timeout; use a supervised binary backend"
                    )
                setter(task.timeout)
            # Private siblings preserve the output extension expected by each
            # engine and keep a failed retry from replacing a valid artifact.
            for key, setter in (("out_path", sd.set_out), ("log_path", sd.set_log)):
                target = getattr(task, key)
                if target:
                    destination = Path(target)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    fd, temporary = tempfile.mkstemp(
                        prefix="." + destination.stem + "-", suffix=destination.suffix, dir=destination.parent
                    )
                    os.close(fd)
                    Path(temporary).unlink()
                    staged[key] = temporary
                    setter(temporary)

            res = sd.run(exhaustiveness=task.exhaustiveness, n_poses=task.n_poses)
            if task.out_path and (
                not Path(staged["out_path"]).is_file() or not Path(staged["out_path"]).stat().st_size
            ):
                raise RuntimeError("Successful docking produced no nonempty pose artifact")
            for key in ("log_path", "out_path"):
                if key in staged and Path(staged[key]).is_file():
                    os.replace(staged[key], getattr(task, key))
            return asdict(
                DockResult(
                    job_id=task.job_id,
                    receptor_id=task.receptor_id,
                    engine_name=task.engine_name,
                    ligand_id=task.ligand_id,
                    success=True,
                    out_path=task.out_path,
                    log_path=task.log_path,
                    called=res.artifacts.called,
                    elapsed=time.time() - start,
                    metadata={
                        **res.artifacts.metadata,
                        "attempts": attempt,
                        "seed": task.engine_options.get("seed", task.seed),
                        "cpu": task.cpu,
                    },
                )
            )
        except Exception as exc:  # pragma: no cover - runtime/backend dependent
            last_error = exc
            last_trace = traceback.format_exc()
            if attempt < max(1, task.retries):
                time.sleep(min(1.0, 0.15 * attempt))
        finally:
            for temporary in staged.values():
                Path(temporary).unlink(missing_ok=True)

    return asdict(
        DockResult(
            job_id=task.job_id,
            receptor_id=task.receptor_id,
            engine_name=task.engine_name,
            ligand_id=task.ligand_id,
            success=False,
            out_path=task.out_path,
            log_path=task.log_path,
            error=str(last_error) if last_error is not None else "Unknown error",
            traceback=last_trace,
            elapsed=time.time() - start,
        )
    )


def _register_task_outputs(task, payload, identities, destinations):
    if task.job_id in identities:
        raise ValueError(f"Duplicate docking job_id: {task.job_id!r}")
    identities.add(task.job_id)
    for key in ("out_path", "log_path"):
        if payload.get(key):
            destination = str(Path(payload[key]).resolve())
            if destination in destinations:
                raise ValueError(f"Docking tasks share an output path: {destination}")
            destinations.add(destination)


class BatchDock:
    """
    Parallel docking orchestrator for flat and receptor-centric batch layouts.

    The class supports two input styles:

    - flat row-based batches using :class:`DockRow`
    - hierarchical receptor-centric batches using :class:`ReceptorSpec`

    Tasks are normalized into :class:`DockTask` instances and then executed
    either serially or in parallel through a process pool.

    :param engine:
        Default engine name used when a flat row batch does not override it.
    :type engine: str

    :param n_jobs:
        Number of worker processes. Values below 1 are coerced to 1.
    :type n_jobs: int

    :param progress:
        Whether a progress bar should be shown when ``tqdm`` is available.
    :type progress: bool

    :param default_retries:
        Default retry count used for tasks without an explicit retry override.
    :type default_retries: int

    :param timeout:
        Optional timeout placeholder stored on generated tasks.
    :type timeout: Optional[float]

    :param tmp_root:
        Optional temporary root directory placeholder for future extensions.
    :type tmp_root: Optional[PathLike]

    Example
    -------
    .. code-block:: python

        batch = BatchDock(engine="qvina", n_jobs=4)

        results = batch.run(
            [
                {
                    "id": "erlotinib",
                    "receptor": "4WKQ.pdbqt",
                    "ligand": "erlotinib.pdbqt",
                    "center": [2.865, 193.257, 21.367],
                    "size": [27.091, 27.091, 27.091],
                }
            ],
            out_dir="docked",
            log_dir="logs",
            exhaustiveness=8,
            n_poses=10,
        )
    """

    def __init__(
        self,
        engine: str = "vina",
        *,
        n_jobs: int = 1,
        progress: bool = True,
        default_retries: int = 1,
        timeout: Optional[float] = None,
        tmp_root: Optional[PathLike] = None,
        reuse_cache_dir: Optional[PathLike] = None,
        vina_reuse_maps: bool = False,
        cpu_budget: Optional[int] = None,
        max_pending_per_worker: int = 2,
        checkpoint_path: Optional[PathLike] = None,
        resume: bool = True,
        manifest_path: Optional[PathLike] = None,
        ordered: bool = False,
        gpu_batch_size: int = 1,
        estimated_costs: Optional[Mapping[str, float]] = None,
    ) -> None:
        """
        Initialize a batch docking orchestrator.

        :param engine:
            Default engine name used for flat row batches.
        :type engine: str

        :param n_jobs:
            Number of worker processes. Values below 1 are coerced to 1.
        :type n_jobs: int

        :param progress:
            Whether progress reporting should be enabled when ``tqdm`` is
            installed.
        :type progress: bool

        :param default_retries:
            Default retry count for tasks lacking an explicit retry value.
        :type default_retries: int

        :param timeout:
            Optional timeout placeholder propagated to generated tasks.
        :type timeout: Optional[float]

        :param tmp_root:
            Optional temporary root directory placeholder.
        :type tmp_root: Optional[PathLike]

        :param estimated_costs:
            Default dispatch priorities for finite CPU batches, keyed by the
            exact declared ``DockTask.job_id`` values. Set ``ordered=True`` to
            use this option. The mapping is copied when the batch is built.
        """
        self.reuse_cache_dir = str(Path(reuse_cache_dir).resolve()) if reuse_cache_dir else None
        self.vina_reuse_maps = bool(vina_reuse_maps)
        self.default_engine = engine
        self.n_jobs = max(1, int(n_jobs or 1))
        self.progress = bool(progress and tqdm is not None)
        self.default_retries = max(1, int(default_retries or 1))
        self.timeout = timeout
        self.tmp_root = Path(tmp_root) if tmp_root else None
        self.cpu_budget = cpu_budget
        if max_pending_per_worker not in (1, 2):
            raise ValueError("max_pending_per_worker must be 1 or 2")
        self.max_pending_per_worker = max_pending_per_worker
        self.checkpoint_path = checkpoint_path
        self.resume = bool(resume)
        self.manifest_path = manifest_path
        self.ordered = bool(ordered)
        self._estimated_costs = _snapshot_estimated_costs(estimated_costs)
        if gpu_batch_size not in (1, 16, 64, 256):
            raise ValueError("gpu_batch_size must be 1, 16, 64 or 256")
        self.gpu_batch_size = gpu_batch_size

    def _default_out_for(self, receptor_id: str, engine_name: str, ligand_id: str) -> Path:
        """
        Build the default output pose path for a task.

        :param receptor_id:
            Receptor identifier.
        :type receptor_id: str

        :param engine_name:
            Engine name.
        :type engine_name: str

        :param ligand_id:
            Ligand identifier.
        :type ligand_id: str

        :returns:
            Default output pose path.
        :rtype: Path
        """
        return Path("docked") / receptor_id / engine_name / f"{ligand_id}_docked.pdbqt"

    def _default_log_for(self, receptor_id: str, engine_name: str, ligand_id: str) -> Path:
        """
        Build the default log path for a task.

        :param receptor_id:
            Receptor identifier.
        :type receptor_id: str

        :param engine_name:
            Engine name.
        :type engine_name: str

        :param ligand_id:
            Ligand identifier.
        :type ligand_id: str

        :returns:
            Default log path.
        :rtype: Path
        """
        return Path("logs") / receptor_id / engine_name / f"{ligand_id}.log"

    @staticmethod
    def _first_not_none(*values: Any) -> Any:
        """
        Return the first value that is not ``None``.

        :param values:
            Candidate values to inspect in order.
        :type values: Any

        :returns:
            The first non-``None`` value, or ``None`` if all inputs are
            ``None``.
        :rtype: Any
        """
        for value in values:
            if value is not None:
                return value
        return None

    def _resolve_output_path(
        self,
        *,
        base_dir: Optional[str],
        global_dir: Optional[Path],
        receptor_id: str,
        engine_name: str,
        ligand_id: str,
        suffix: str,
        append_engine_to_base: bool = False,
    ) -> str:
        """
        Resolve a task-specific output or log path.

        Resolution precedence is:

        1. receptor/software-local base directory,
        2. global directory passed into the batch run,
        3. built-in default ``docked/`` or ``logs/`` layout.

        :param base_dir:
            Receptor- or software-specific base directory override.
        :type base_dir: Optional[str]

        :param global_dir:
            Global batch-level root directory.
        :type global_dir: Optional[Path]

        :param receptor_id:
            Receptor identifier.
        :type receptor_id: str

        :param engine_name:
            Engine name.
        :type engine_name: str

        :param ligand_id:
            Ligand identifier.
        :type ligand_id: str

        :param suffix:
            Filename suffix such as ``".log"`` or ``"_docked.pdbqt"``.
        :type suffix: str

        :param append_engine_to_base:
            Whether the engine name should be appended under ``base_dir``.
        :type append_engine_to_base: bool

        :returns:
            Resolved file path as a string.
        :rtype: str
        """
        if base_dir:
            root = Path(base_dir)
            if append_engine_to_base:
                root = root / engine_name
        elif global_dir is not None:
            root = global_dir / receptor_id / engine_name
        else:
            root = (
                Path("logs") / receptor_id / engine_name
                if suffix == ".log"
                else Path("docked") / receptor_id / engine_name
            )

        filename = f"{ligand_id}{suffix}"
        return str(root / filename)

    def create_tasks(
        self,
        rows: Iterable[Union[DockRow, Dict[str, Any]]],
        *,
        engine: Optional[str] = None,
        out_dir: Optional[PathLike] = None,
        log_dir: Optional[PathLike] = None,
        exhaustiveness: Optional[int] = None,
        n_poses: Optional[int] = None,
        cpu: Optional[int] = None,
        seed: Optional[int] = None,
        retries: Optional[int] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        executable: Optional[str] = None,
    ) -> List[DockTask]:
        """
        Create normalized tasks from a flat row-based batch definition.

        Per-row values override method-level defaults when present.

        :param rows:
            Iterable of flat row definitions as :class:`DockRow` objects or raw
            dictionaries.
        :type rows: Iterable[Union[DockRow, Dict[str, Any]]]

        :param engine:
            Engine name override for the whole batch.
        :type engine: Optional[str]

        :param out_dir:
            Global output directory for generated pose files.
        :type out_dir: Optional[PathLike]

        :param log_dir:
            Global log directory.
        :type log_dir: Optional[PathLike]

        :param exhaustiveness:
            Default exhaustiveness value.
        :type exhaustiveness: Optional[int]

        :param n_poses:
            Default number of poses.
        :type n_poses: Optional[int]

        :param cpu:
            Default CPU count.
        :type cpu: Optional[int]

        :param seed:
            Default random seed.
        :type seed: Optional[int]

        :param retries:
            Default retry count.
        :type retries: Optional[int]

        :param engine_options:
            Default engine-specific options merged with per-row options.
        :type engine_options: Optional[Dict[str, Any]]

        :param executable:
            Optional executable override applied to every task.
        :type executable: Optional[str]

        :returns:
            List of normalized docking tasks.
        :rtype: List[DockTask]

        Example
        -------
        .. code-block:: python

            tasks = BatchDock(engine="qvina").create_tasks(
                [
                    {
                        "id": "erlotinib",
                        "receptor": "4WKQ.pdbqt",
                        "ligand": "erlotinib.pdbqt",
                        "center": [2.865, 193.257, 21.367],
                        "size": [27.091, 27.091, 27.091],
                    }
                ],
                out_dir="docked",
                log_dir="logs",
                exhaustiveness=8,
            )
        """
        resolved_engine = (engine or self.default_engine).lower()
        resolved_retries = int(retries or self.default_retries)
        out_root = Path(out_dir) if out_dir else None
        log_root = Path(log_dir) if log_dir else None

        tasks: List[DockTask] = []
        for item in rows:
            row = item if isinstance(item, DockRow) else DockRow.from_dict(item)
            box = row.resolved_box()
            receptor_id = Path(row.receptor).stem
            ligand_id = row.id

            out_path = row.out or str(
                (out_root / f"{ligand_id}_docked.pdbqt")
                if out_root
                else self._default_out_for(receptor_id, resolved_engine, ligand_id)
            )
            log_path = row.log or str(
                (log_root / f"{ligand_id}.log")
                if log_root
                else self._default_log_for(receptor_id, resolved_engine, ligand_id)
            )

            tasks.append(
                DockTask(
                    job_id=f"{receptor_id}:{resolved_engine}:{ligand_id}",
                    receptor_id=receptor_id,
                    engine_name=resolved_engine,
                    ligand_id=ligand_id,
                    receptor=row.receptor,
                    ligand=row.ligand,
                    center=box.center if box else row.center,
                    size=box.size if box else row.size,
                    autobox_ref=row.autobox_ref,
                    autobox_pad=row.autobox_pad,
                    exhaustiveness=(row.exhaustiveness if row.exhaustiveness is not None else exhaustiveness),
                    n_poses=row.n_poses if row.n_poses is not None else n_poses,
                    cpu=row.cpu if row.cpu is not None else cpu,
                    seed=row.seed if row.seed is not None else seed,
                    executable=executable,
                    engine_options={
                        **(engine_options or {}),
                        **(row.engine_options or {}),
                    },
                    out_path=out_path,
                    log_path=log_path,
                    retries=int(row.retries or resolved_retries),
                    timeout=self.timeout,
                )
            )
        return tasks

    def create_tasks_from_receptors(
        self,
        receptors: Iterable[Union[ReceptorSpec, Dict[str, Any]]],
        *,
        out_dir: Optional[PathLike] = None,
        log_dir: Optional[PathLike] = None,
    ) -> List[DockTask]:
        """
        Create normalized tasks from a receptor-centric batch definition.

        This method expands the hierarchy:

        ``receptor -> software -> ligand -> DockTask``

        :param receptors:
            Iterable of receptor-centric definitions as :class:`ReceptorSpec`
            objects or raw dictionaries.
        :type receptors: Iterable[Union[ReceptorSpec, Dict[str, Any]]]

        :param out_dir:
            Optional global output directory used when receptor/software-local
            output roots are not defined.
        :type out_dir: Optional[PathLike]

        :param log_dir:
            Optional global log directory used when receptor/software-local
            log roots are not defined.
        :type log_dir: Optional[PathLike]

        :returns:
            List of normalized docking tasks.
        :rtype: List[DockTask]

        Example
        -------
        .. code-block:: python

            tasks = BatchDock().create_tasks_from_receptors(
                receptors,
                out_dir="docked",
                log_dir="logs",
            )
        """
        out_root = Path(out_dir) if out_dir else None
        log_root = Path(log_dir) if log_dir else None
        tasks: List[DockTask] = []

        for item in receptors:
            receptor = item if isinstance(item, ReceptorSpec) else ReceptorSpec.from_dict(item)
            box = receptor.box

            for software in receptor.softwares:
                engine_name = software.name.lower()

                software_out_dir = getattr(software, "out_dir", None)
                software_log_dir = getattr(software, "log_dir", None)

                receptor_out_dir = getattr(receptor, "out_dir", None)
                receptor_log_dir = getattr(receptor, "log_dir", None)

                base_out_dir = software_out_dir or receptor_out_dir
                base_log_dir = software_log_dir or receptor_log_dir

                append_engine_to_out_base = bool(receptor_out_dir) and not bool(software_out_dir)
                append_engine_to_log_base = bool(receptor_log_dir) and not bool(software_log_dir)

                for ligand in software.ligands:
                    ligand_id = ligand.id

                    task_out = ligand.out or self._resolve_output_path(
                        base_dir=base_out_dir,
                        global_dir=out_root,
                        receptor_id=receptor.id,
                        engine_name=engine_name,
                        ligand_id=ligand_id,
                        suffix="_docked.pdbqt",
                        append_engine_to_base=append_engine_to_out_base,
                    )
                    task_log = ligand.log or self._resolve_output_path(
                        base_dir=base_log_dir,
                        global_dir=log_root,
                        receptor_id=receptor.id,
                        engine_name=engine_name,
                        ligand_id=ligand_id,
                        suffix=".log",
                        append_engine_to_base=append_engine_to_log_base,
                    )

                    tasks.append(
                        DockTask(
                            job_id=f"{receptor.id}:{engine_name}:{ligand_id}",
                            receptor_id=receptor.id,
                            engine_name=engine_name,
                            ligand_id=ligand_id,
                            receptor=receptor.receptor,
                            ligand=ligand.ligand,
                            center=box.center if box else None,
                            size=box.size if box else None,
                            autobox_ref=receptor.autobox_ref,
                            autobox_pad=receptor.autobox_pad,
                            exhaustiveness=self._first_not_none(ligand.exhaustiveness, software.exhaustiveness),
                            n_poses=self._first_not_none(ligand.n_poses, software.n_poses),
                            cpu=self._first_not_none(ligand.cpu, software.cpu),
                            seed=self._first_not_none(ligand.seed, software.seed),
                            executable=software.executable,
                            engine_options={
                                **software.engine_options,
                                **ligand.engine_options,
                            },
                            out_path=task_out,
                            log_path=task_log,
                            retries=int(ligand.retries or self.default_retries),
                            timeout=self.timeout,
                        )
                    )
        return tasks

    def _declare_tasks(self, tasks, allocation, costs):
        declared_manifest = []
        prioritize = costs is not None
        declared_ids, declared_paths = set(), set()
        for index, task in enumerate(tasks):
            payload = prepare_execution_payload(asdict(task), self.n_jobs, allocation)
            if prioritize:
                engine = payload["engine_name"].lower()
                if (
                    engine
                    not in {
                        "vina",
                        "smina",
                        "qvina",
                        "qvina-w",
                        "gnina",
                        "gnina-1.3.3",
                        "gnina-1.3.3-fast",
                        "gnina-1.3.3-default1.0",
                    }
                    or gpu_device(payload) is not None
                ):
                    raise ValueError("estimated_costs supports only independent CPU tasks")
            _register_task_outputs(task, payload, declared_ids, declared_paths)
            declared_manifest.append(
                {
                    "index": index,
                    "job_id": task.job_id,
                    "ligand_id": task.ligand_id,
                    "receptor_id": task.receptor_id,
                    "engine_name": task.engine_name,
                    "out_path": task.out_path,
                    "seed": payload["engine_options"].get("seed", task.seed),
                    "cpu": payload["cpu"],
                    "status": "pending",
                }
            )
        if prioritize and costs.keys() != declared_ids:
            raise ValueError("estimated_costs must match the declared task IDs exactly")
        if self.manifest_path:
            atomic_json(
                self.manifest_path,
                {
                    "schema": 1,
                    "declaration_complete": True,
                    "execution_finalized": False,
                    "tasks": declared_manifest,
                },
            )
        return declared_manifest

    def _run_parallel_units(self, next_unit, record_unit):
        limit = self.n_jobs * self.max_pending_per_worker
        pending: Dict[Any, Any] = {}
        waiting: List[Any] = []
        active_devices: set[str] = set()
        exhausted = False
        with cancelling_pool(concurrent.futures.ProcessPoolExecutor(max_workers=self.n_jobs)) as pool:
            while pending or waiting or not exhausted:
                while not exhausted and len(pending) + len(waiting) < limit:
                    try:
                        unit = next_unit()
                    except StopIteration:
                        exhausted = True
                        break
                    waiting.append(unit)
                for unit in list(waiting):
                    device = unit[0][3]
                    if device is not None and device in active_devices:
                        continue
                    future = pool.submit(cancellable_worker_batch, [item[1] for item in unit])
                    pending[future] = unit
                    waiting.remove(unit)
                    if device is not None:
                        active_devices.add(device)
                if not pending:
                    continue
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    unit = pending.pop(future)
                    device = unit[0][3]
                    if device is not None:
                        active_devices.remove(device)
                    try:
                        raw_results = future.result()
                    except Exception as exc:
                        raw_results = [
                            asdict(
                                DockResult(
                                    **{
                                        k: item[1][k]
                                        for k in (
                                            "job_id",
                                            "receptor_id",
                                            "engine_name",
                                            "ligand_id",
                                            "out_path",
                                            "log_path",
                                        )
                                    },
                                    success=False,
                                    error=str(exc),
                                    traceback=traceback.format_exc(),
                                )
                            )
                            for item in unit
                        ]
                    record_unit(unit, raw_results)

    def run_tasks(
        self,
        tasks: Iterable[DockTask],
        *,
        estimated_costs=_USE_CONFIGURED_COSTS,
    ) -> List[DockResult]:
        """
        Execute a collection of normalized docking tasks.

        When ``n_jobs == 1``, tasks are executed serially in the current process.
        Otherwise they are distributed through a
        :class:`concurrent.futures.ProcessPoolExecutor`.

        Results retain historical completion order; ``ordered=True`` provides
        caller order. At most two pending tasks per worker are
        retained. ``cpu_budget`` is further bounded by Slurm/CPU affinity.
        ``checkpoint_path`` enables transactional restart verification;
        ``manifest_path`` records task IDs in caller order, including failures.
        Timing a call externally includes checkpoint and manifest I/O.

        :param tasks:
            Iterable of normalized docking tasks.
        :type tasks: Iterable[DockTask]
        :param estimated_costs:
            Optional override of the configured priority estimates. Pass
            ``None`` to use caller-order dispatch for this invocation. A mapping
            must contain a positive finite estimate for every declared task's
            ``DockTask.job_id``. Higher estimates dispatch first. This requires
            a list or tuple of supported CPU tasks and ``ordered=True``. Ties,
            results and manifest indices retain caller order.
        :type estimated_costs: Optional[Mapping[str, float]]

        :returns:
            List of docking results.
        :rtype: List[DockResult]

        Example
        -------
        .. code-block:: python

            tasks = batch.create_tasks(rows)
            results = batch.run_tasks(tasks)
        """
        # Only the result list and lightweight identity indexes grow with input
        # size. Tasks, payloads and submitted futures remain bounded.
        started = time.monotonic()
        allocation = cpu_allocation(self.cpu_budget)
        if self.n_jobs > allocation:
            raise ValueError(f"workers ({self.n_jobs}) exceeds CPU allocation ({allocation})")
        # Finite built-in sequences can be checked before any expensive work.
        # Do not consume arbitrary iterators here: their yields may observe
        # completed writes and deliberately interleave with execution.
        declared_manifest = []
        finite_input = type(tasks) in (list, tuple)
        costs = (
            self._estimated_costs
            if estimated_costs is _USE_CONFIGURED_COSTS
            else _snapshot_estimated_costs(estimated_costs)
        )
        prioritize = costs is not None
        if prioritize and (not finite_input or not self.ordered):
            raise ValueError("estimated_costs requires a list or tuple and ordered=True")
        if finite_input:
            declared_manifest = self._declare_tasks(tasks, allocation, costs)
        journal = Checkpoint(self.checkpoint_path) if self.checkpoint_path else None
        snapshot = IdentitySnapshot() if journal else None
        results: List[Optional[DockResult]] = [None] * len(declared_manifest) if prioritize else []
        completed: List[DockResult] = []
        identities: set[str] = set()
        destinations: set[str] = set()
        manifest: List[Dict[str, Any]] = declared_manifest.copy() if prioritize else []
        if prioritize:
            source = iter(sorted(enumerate(tasks), key=lambda item: -costs[item[1].job_id]))
        else:
            source = enumerate(tasks)
        bar = tqdm(desc="BatchDock", unit="task") if self.progress and tqdm is not None else None

        def next_payload():
            index, task = next(source)
            payload = prepare_execution_payload(asdict(task), self.n_jobs, allocation)
            if payload["engine_name"].lower() == "unidock":
                payload["execution_context"] = {
                    **payload.get("execution_context", {}),
                    "gpu_batch_size": self.gpu_batch_size,
                }
            _register_task_outputs(task, payload, identities, destinations)
            payload["reuse_cache_dir"] = payload.get("reuse_cache_dir") or self.reuse_cache_dir
            if self.vina_reuse_maps and payload["engine_name"].lower() == "vina":
                payload["engine_options"] = {**payload["engine_options"], "reuse_maps": True}
            # Validate visibility before launching any GPU process.
            device = gpu_device(payload)
            identity = task_identity(payload, snapshot) if journal else None
            entry = {
                "index": index,
                "job_id": task.job_id,
                "ligand_id": task.ligand_id,
                "receptor_id": task.receptor_id,
                "engine_name": task.engine_name,
                "seed": payload["engine_options"].get("seed", task.seed),
                "cpu": payload["cpu"],
                "device": device,
                "identity": identity,
                "out_path": task.out_path,
                "status": "pending",
            }
            if prioritize:
                manifest[index] = entry
            else:
                results.append(None)
                manifest.append(entry)
            return index, payload, identity, device

        def record(index, payload, identity, raw, resumed=False):
            validate_worker_result(payload, raw)
            if journal and not resumed:
                # Inputs must still describe the executed calculation when the
                # transaction is committed; never certify a moving input.
                try:
                    for member_input in payload.get("execution_context", {}).get("declared_batch_inputs", []):
                        snapshot.digest(member_input)
                    unchanged = task_identity(payload, snapshot) == identity
                except (RuntimeError, OSError):
                    unchanged = False
                if not unchanged:
                    raw = {
                        **raw,
                        "success": False,
                        "error": "Docking inputs or executable changed during execution",
                    }
                journal.put(payload["job_id"], identity, raw)
            result = DockResult(**raw)
            results[index] = result
            completed.append(result)
            manifest[index].update(
                status="complete" if result.success else "failed",
                resumed=resumed,
                error=result.error,
                elapsed=result.elapsed,
            )
            if bar is not None:
                bar.update(1)

        lookahead = None

        def next_unit():
            nonlocal lookahead
            while True:
                unit = []
                while True:
                    if lookahead is not None:
                        item, lookahead = lookahead, None
                    else:
                        try:
                            item = next_payload()
                        except StopIteration:
                            if unit:
                                break
                            raise
                    index, payload, identity, device = item
                    if unit and compatibility_key(payload) != compatibility_key(unit[0][1]):
                        lookahead = item
                        break
                    unit.append(item)
                    batch_limit = self.gpu_batch_size if payload["engine_name"].lower() == "unidock" else 1
                    if len(unit) == batch_limit:
                        break
                # Uni-Dock sampling depends on ordered group composition. Bind
                # that original group BEFORE filtering checkpoint hits; otherwise
                # a partial resume also silently merges unrelated pending groups.
                if journal and unit[0][1]["engine_name"].lower() == "unidock":
                    members = [item[1]["job_id"] for item in unit]
                    member_inputs = [str(Path(item[1]["ligand"]).resolve()) for item in unit]
                    group_identity = hashlib.sha256(
                        json.dumps([item[2] for item in unit], separators=(",", ":")).encode()
                    ).hexdigest()
                    bound = []
                    for index, payload, _, device in unit:
                        payload["execution_context"] = {
                            **payload["execution_context"],
                            "declared_batch_identity": group_identity,
                            "declared_batch_members": members,
                            "declared_batch_inputs": member_inputs,
                        }
                        identity = task_identity(payload, snapshot)
                        manifest[index].update(
                            identity=identity,
                            declared_batch_identity=group_identity,
                            declared_batch_members=members,
                        )
                        bound.append((index, payload, identity, device))
                    unit = bound
                pending_unit = []
                for index, payload, identity, device in unit:
                    cached = journal.get(payload["job_id"], identity) if journal and self.resume else None
                    if cached is not None:
                        record(index, payload, identity, cached, True)
                    else:
                        pending_unit.append((index, payload, identity, device))
                if pending_unit:
                    return pending_unit

        def record_unit(unit, raw_results):
            by_id = {raw["job_id"]: raw for raw in raw_results}
            if len(by_id) != len(unit) or set(by_id) != {item[1]["job_id"] for item in unit}:
                raise RuntimeError("Batch worker returned mismatched or duplicate task identities")
            for index, payload, identity, _ in unit:
                record(index, payload, identity, by_id[payload["job_id"]])

        try:
            if self.n_jobs == 1:
                while True:
                    try:
                        unit = next_unit()
                    except StopIteration:
                        break
                    record_unit(unit, worker_process_batch([item[1] for item in unit]))
            else:
                self._run_parallel_units(next_unit, record_unit)
            return [result for result in results if result is not None] if self.ordered else completed
        finally:
            if journal is not None:
                journal.close()
            if bar is not None:
                bar.close()
            if self.manifest_path:
                atomic_json(
                    self.manifest_path,
                    {
                        "schema": 1,
                        "cpu_allocation": allocation,
                        "declaration_complete": finite_input,
                        "execution_finalized": True,
                        "workers": self.n_jobs,
                        "max_pending": self.n_jobs * self.max_pending_per_worker,
                        "gpu_batch_size": self.gpu_batch_size,
                        "elapsed_before_manifest_write": time.monotonic() - started,
                        "tasks": manifest + declared_manifest[len(manifest) :],
                    },
                )

    def run(
        self,
        rows: Iterable[Union[DockRow, Dict[str, Any]]],
        **kwargs: Any,
    ) -> List[DockResult]:
        """
        Create and run tasks from a flat row-based batch definition.

        This is a convenience wrapper around :meth:`create_tasks` followed by
        :meth:`run_tasks`.

        :param rows:
            Iterable of flat row definitions.
        :type rows: Iterable[Union[DockRow, Dict[str, Any]]]

        :param kwargs:
            Additional keyword arguments forwarded to :meth:`create_tasks`.
        :type kwargs: Any

        :returns:
            List of docking results.
        :rtype: List[DockResult]
        """
        return self.run_tasks(self.create_tasks(rows, **kwargs))

    def run_receptors(
        self,
        receptors: Iterable[Union[ReceptorSpec, Dict[str, Any]]],
        *,
        out_dir: Optional[PathLike] = None,
        log_dir: Optional[PathLike] = None,
    ) -> List[DockResult]:
        """
        Create and run tasks from a receptor-centric batch definition.

        This is a convenience wrapper around :meth:`create_tasks_from_receptors`
        followed by :meth:`run_tasks`.

        :param receptors:
            Iterable of receptor-centric definitions.
        :type receptors: Iterable[Union[ReceptorSpec, Dict[str, Any]]]

        :param out_dir:
            Optional global output directory.
        :type out_dir: Optional[PathLike]

        :param log_dir:
            Optional global log directory.
        :type log_dir: Optional[PathLike]

        :returns:
            List of docking results.
        :rtype: List[DockResult]
        """
        tasks = self.create_tasks_from_receptors(
            receptors,
            out_dir=out_dir,
            log_dir=log_dir,
        )
        return self.run_tasks(tasks)

    @classmethod
    def from_config(
        cls,
        config: Union[str, Dict[str, Any], BatchConfig],
        *,
        execution_options: Optional[Dict[str, Any]] = None,
    ) -> "BatchDock":
        """
        Build a :class:`BatchDock` instance from a batch configuration.

        :param config:
            Batch configuration represented as a :class:`BatchConfig`, mapping,
            or configuration file path.
        :type config: Union[str, Dict[str, Any], BatchConfig]

        :param execution_options:
            Optional scheduler settings. To prioritize CPU tasks, set
            ``ordered=True`` and give ``estimated_costs`` keyed by the job IDs
            that task creation declares.

        :returns:
            Configured batch orchestrator.
        :rtype: BatchDock

        Example
        -------
        .. code-block:: python

            batch = BatchDock.from_config("batch.json")
        """
        cfg = (
            config
            if isinstance(config, BatchConfig)
            else (BatchConfig.from_dict(config) if isinstance(config, dict) else BatchConfig.from_file(config))
        )
        options = dict(execution_options or {})
        allowed = {
            "cpu_budget",
            "max_pending_per_worker",
            "checkpoint_path",
            "resume",
            "manifest_path",
            "ordered",
            "gpu_batch_size",
            "timeout",
            "estimated_costs",
        }
        if set(options) - allowed:
            raise ValueError(f"Unsupported docking execution options: {sorted(set(options) - allowed)}")
        for key in ("resume", "ordered"):
            if key in options and not isinstance(options[key], bool):
                raise TypeError(f"{key} must be a boolean")
        timeout = options.pop("timeout", cfg.timeout)
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be finite and positive, or None")
        inst = cls(
            engine=cfg.engine or "vina",
            n_jobs=cfg.n_jobs,
            progress=cfg.progress,
            default_retries=cfg.default_retries,
            timeout=timeout,
            tmp_root=cfg.tmp_root,
            **options,
        )
        inst._config = cfg
        return inst

    @classmethod
    def run_from_config(
        cls,
        config: Union[str, Dict[str, Any], BatchConfig],
        *,
        reuse_cache_dir: Optional[PathLike] = None,
        vina_reuse_maps: bool = False,
        execution_options: Optional[Dict[str, Any]] = None,
    ) -> List[DockResult]:
        """
        Execute a full batch directly from configuration.

        The method automatically dispatches to either flat row execution or
        receptor-centric execution depending on whether ``cfg.receptors`` is
        populated.

        :param config:
            Batch configuration represented as a :class:`BatchConfig`, mapping,
            or configuration file path.
        :type config: Union[str, Dict[str, Any], BatchConfig]

        :param execution_options:
            Scheduler settings passed to :meth:`from_config`.

        :returns:
            List of docking results.
        :rtype: List[DockResult]

        Example
        -------
        .. code-block:: python

            results = BatchDock.run_from_config("batch.json")
        """
        cfg = (
            config
            if isinstance(config, BatchConfig)
            else (BatchConfig.from_dict(config) if isinstance(config, dict) else BatchConfig.from_file(config))
        )
        inst = cls.from_config(cfg, execution_options=execution_options)
        inst.reuse_cache_dir = str(Path(reuse_cache_dir).resolve()) if reuse_cache_dir else None
        inst.vina_reuse_maps = bool(vina_reuse_maps)

        if cfg.receptors:
            return inst.run_receptors(
                cfg.receptors,
                out_dir=cfg.out_dir,
                log_dir=cfg.log_dir,
            )

        return inst.run(
            cfg.rows,
            engine=cfg.engine or inst.default_engine,
            out_dir=cfg.out_dir,
            log_dir=cfg.log_dir,
            exhaustiveness=cfg.exhaustiveness,
            n_poses=cfg.n_poses,
            cpu=cfg.cpu,
            seed=cfg.seed,
            retries=cfg.retries,
            engine_options=cfg.engine_options,
        )


MatrixDock = BatchDock
