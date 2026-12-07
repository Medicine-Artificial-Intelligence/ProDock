from __future__ import annotations

"""
High-level end-to-end automation pipeline for ProDock.

This module provides a single orchestration layer that can:

1. prepare receptors from raw PDB specifications or validate prebuilt receptors
2. prepare ligands from SMILES or reuse an existing ligand directory
3. build and save a docking campaign JSON file
4. run batch docking
5. crawl generated poses from the project directory
6. optionally extract protein-ligand interactions
7. optionally create and populate a project-local SQLite database

The default database location is::

    <project_dir>/prodock.db

The default workflow is therefore fully project-local and reproducible.

Example
-------
.. code-block:: python

    from prodock import prodock

    PROJECT = "Data/testcase/Multi"

    RECEPTORS = [
        {
            "pdb_id": "4WKQ",
            "receptor_name": "EGFR_4WKQ",
            "ligand_code": "IRE",
            "chains": ["A"],
            "cofactors": [],
        },
    ]

    LIGANDS = [
        {
            "id": "erlotinib",
            "smiles": "COCCOc1cc2c(ncnc2cc1OCCOC)Nc1cccc(c1)C#C",
        },
        {
            "id": "gefitinib",
            "smiles": "COc1cc2ncnc(c2cc1OCCCN1CCOCC1)Nc1ccc(c(c1)Cl)F",
        },
    ]

    result = prodock(
        PROJECT,
        receptors=RECEPTORS,
        ligands=LIGANDS,
        engines=["smina"],
        extract_interaction=True,
        db_name="prodock.db",
    )

    print(result.campaign_json)
    print(result.db_path)
    print(result.pose_df.head())
    print(result.merged_df.head())
"""

import importlib.metadata
import hashlib
import json
import os
import platform
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from prodock.timing import timed_stage, timed_docking
from prodock.database import PoseDatabase
from prodock.dock import BatchConfig, BatchDock
from prodock.dock.campaign import Campaign
from prodock.io.logging import get_logger, setup_logging
from prodock.postprocess.interaction.core import (
    InteractionProfiler,
    extract_pose_table_interactions,
)
from prodock.postprocess.interaction.persistence import prepare_interaction_storage
from prodock.postprocess.pose import PoseCrawler
from prodock.preprocess import LigandPrep, ReceptorPrep
from prodock.preprocess.gridbox import GridBox
from prodock.structure import PDBQuery

from prodock.execution_mode import UNSET, requested_mode, resolve as resolve_execution_mode

PathLike = Union[str, Path]
Vec3 = Tuple[float, float, float]

logger = get_logger(__name__)


@dataclass(frozen=True)
class PreparedReceptorSpec:
    """
    Fully prepared receptor definition ready for campaign construction.

    :param receptor_id:
        Unique receptor identifier used inside the docking campaign.
    :type receptor_id: str
    :param receptor_pdbqt:
        Path to the final receptor ``.pdbqt`` file.
    :type receptor_pdbqt: Path
    :param center:
        Docking box center as ``(x, y, z)``.
    :type center: Vec3
    :param size:
        Docking box size as ``(sx, sy, sz)``.
    :type size: Vec3
    """

    receptor_id: str
    receptor_pdbqt: Path
    center: Vec3
    size: Vec3


@dataclass
class ProDockResult:
    """
    Structured result bundle returned by :class:`ProDockPipeline`.

    :param project_dir:
        Root working directory of the project.
    :type project_dir: Path
    :param ligand_dir:
        Directory containing final ligand files used by the campaign.
    :type ligand_dir: Path
    :param campaign_json:
        Path to the generated campaign JSON file.
    :type campaign_json: Path
    :param receptors:
        Prepared receptor specifications included in the campaign.
    :type receptors: List[PreparedReceptorSpec]
    :param receptor_pdb_by_id:
        Mapping from receptor identifier to receptor ``.pdb`` file used for
        interaction analysis.
    :type receptor_pdb_by_id: Dict[str, Path]
    :param campaign:
        In-memory campaign object.
    :type campaign: Campaign
    :param docking_results:
        Raw docking results returned by :class:`prodock.dock.BatchDock`.
    :type docking_results: Any
    :param pose_df:
        Pose table collected by :class:`prodock.postprocess.pose.PoseCrawler`.
    :type pose_df: pandas.DataFrame
    :param interaction_result:
        Raw interaction extraction result object, or ``None`` if interaction
        extraction was skipped.
    :type interaction_result: Any
    :param merged_df:
        Final dataframe chosen for downstream insertion into the database. This
        is the interaction-merged dataframe if interaction extraction is
        enabled; otherwise it is the crawled pose dataframe.
    :type merged_df: pandas.DataFrame
    :param interaction_df:
        Long-form interaction-event dataframe, or ``None``.
    :type interaction_df: Optional[pandas.DataFrame]
    :param summary_df:
        Pose-level interaction summary dataframe, or ``None``.
    :type summary_df: Optional[pandas.DataFrame]
    :param compact_interactions:
        Compact per-pose interaction dictionary, or ``None``.
    :type compact_interactions: Optional[Dict[str, Any]]
    :param db_path:
        SQLite database path if database writing was enabled.
    :type db_path: Optional[Path]
    """

    project_dir: Path
    ligand_dir: Path
    campaign_json: Path
    receptors: List[PreparedReceptorSpec]
    receptor_pdb_by_id: Dict[str, Path]
    campaign: Campaign
    docking_results: Any
    pose_df: pd.DataFrame
    interaction_result: Any
    merged_df: pd.DataFrame
    interaction_df: Optional[pd.DataFrame]
    summary_df: Optional[pd.DataFrame]
    compact_interactions: Optional[Dict[str, Any]]
    db_path: Optional[Path]


class ProDockPipeline:
    """
    High-level orchestration helper for ProDock projects.

    This class provides a single automation entry point for common workflows:

    1. raw receptor records + ligand SMILES records
    2. prebuilt receptor ``.pdbqt`` files + explicit docking box coordinates
    3. optional pose crawling after docking
    4. optional interaction extraction
    5. optional database creation and insertion

    All generated data are organized under ``project_dir``.

    :param project_dir:
        Root directory used for all generated project files.
    :type project_dir: PathLike
    :param engines:
        Docking engines to include in the campaign. Default is
        ``["smina", "qvina"]``.
    :type engines: Optional[Sequence[str]]
    :param cpu:
        Per-engine CPU setting stored in the campaign.
    :type cpu: int
    :param seed:
        Random seed stored in the campaign.
    :type seed: int
    :param exhaustiveness:
        Exhaustiveness stored in the campaign.
    :type exhaustiveness: int
    :param n_poses:
        Number of poses stored in the campaign.
    :type n_poses: int
    :param n_jobs:
        Number of parallel jobs used by :class:`BatchDock`. If ``None``, this
        defaults to ``cpu``.
    :type n_jobs: Optional[int]
    :param progress:
        Whether to enable progress reporting in :class:`BatchDock`.
    :type progress: bool
    :param receptor_use_meeko:
        Whether receptor preparation should use Meeko.
    :type receptor_use_meeko: bool
    :param ligand_output_format:
        Final ligand output format.
    :type ligand_output_format: str
    :param ligand_backend:
        Ligand conversion backend used by :class:`LigandPrep`.
    :type ligand_backend: str
    :param box_algorithm:
        Ligand-derived box algorithm. ``None`` selects the new default
        ``"pad"`` unless ``box_scale`` is supplied explicitly, in which case
        legacy ``"scale"`` behavior is preserved.
    :type box_algorithm: Optional[str]
    :param box_pad:
        Symmetric padding in Angstrom used by the ``"pad"`` algorithm.
    :type box_pad: float
    :param box_scale:
        Scale factor used by the ``"scale"`` algorithm. Supplying this without
        ``box_algorithm`` selects legacy scale behavior.
    :type box_scale: Optional[float]
    :param box_isotropic:
        Whether ligand-derived boxes should be isotropic.
    :type box_isotropic: bool
    :param campaign_name:
        Default campaign JSON file name.
    :type campaign_name: str

    Example
    -------
    .. code-block:: python

        pipeline = ProDockPipeline("Data/testcase/Multi")
        result = pipeline.run(
            receptors=RECEPTORS,
            ligands=LIGANDS,
            extract_interaction=True,
        )
        print(result.campaign_json)
        print(result.db_path)

    Example
    -------
    .. code-block:: python

        pipeline = ProDockPipeline("Data/testcase/Multi")
        result = pipeline.run(
            prepared_receptors=[
                {
                    "receptor_id": "4WKQ",
                    "receptor_pdbqt": "Data/testcase/Multi/4WKQ/filtered_protein/4WKQ.pdbqt",
                    "center": (2.865, 193.257, 21.367),
                    "size": (27.091, 27.091, 27.091),
                }
            ],
            ligand_dir="Data/testcase/Multi/ligands",
            extract_interaction=True,
        )
        print(result.receptor_pdb_by_id)
    """

    def __init__(
        self,
        project_dir: PathLike,
        *,
        engines: Optional[Sequence[str]] = None,
        cpu: int = 4,
        seed: int = 42,
        exhaustiveness: int = 8,
        n_poses: int = 10,
        n_jobs: Optional[int] = None,
        progress: bool = True,
        receptor_use_meeko: bool = False,
        ligand_output_format: str = "pdbqt",
        ligand_backend: str = "meeko",
        box_algorithm: Optional[str] = None,
        box_pad: float = 4.0,
        box_scale: Optional[float] = None,
        box_isotropic: bool = True,
        campaign_name: str = "campaign.json",
        log_file: str = "prodock.log",
        log_level: Union[str, int] = "INFO",
        log_colored: bool = True,
        log_json: bool = False,
        run_namespace: Optional[str] = None,
        reuse_cache_dir: Optional[PathLike] = None,
        vina_reuse_maps: bool = False,
        ligand_workers: int = 1,
        ligand_states: Optional[Dict[str, Any]] = None,
        docking_execution: Optional[Dict[str, Any]] = None,
        ligand_publication_policy: str = "auto",
        ligand_embedding_workers: int = 1,
        pipeline_streaming: bool = UNSET,
        execution_mode: str = UNSET,
        docking_output_format: str = "pdbqt",
        engine_options: Optional[Dict[str, Dict[str, Any]]] = None,
        engine_executables: Optional[Dict[str, PathLike]] = None,
    ) -> None:
        """
        Initialize a ProDock pipeline.

        :param project_dir:
            Root directory used for all generated files.
        :type project_dir: PathLike
        :param engines:
            Docking engines to include in the campaign. Default is
            ``["smina", "qvina"]``.
        :type engines: Optional[Sequence[str]]
        :param cpu:
            Per-engine CPU setting stored in the campaign.
        :type cpu: int
        :param seed:
            Random seed stored in the campaign.
        :type seed: int
        :param exhaustiveness:
            Exhaustiveness stored in the campaign.
        :type exhaustiveness: int
        :param n_poses:
            Number of poses stored in the campaign.
        :type n_poses: int
        :param n_jobs:
            Number of parallel jobs used by :class:`BatchDock`. If ``None``,
            this defaults to ``cpu``.
        :type n_jobs: Optional[int]
        :param progress:
            Whether to enable progress reporting in :class:`BatchDock`.
        :type progress: bool
        :param receptor_use_meeko:
            Whether receptor preparation should use Meeko.
        :type receptor_use_meeko: bool
        :param ligand_output_format:
            Final ligand output format.
        :type ligand_output_format: str
        :param ligand_backend:
            Ligand conversion backend used by :class:`LigandPrep`.
        :type ligand_backend: str
        :param execution_mode:
            Candidate scheduling policy: auto, sequential or streaming. Omission
            remains sequential. Auto uses only qualified overlap configurations.
        :param pipeline_streaming:
            Opt in to overlapping audited raw-ligand preparation and independent
            CPU docking under a shared CPU budget. Defaults to False. State
            enumeration and GPU backends require the ordinary execution path.
        :param docking_output_format:
            Native docking artifact format: pdbqt (legacy default), or sdf for
            supported Smina/GNINA engines. SDF preserves native molecular fields.
        :param ligand_embedding_workers:
            Set to two to overlap deterministic fallback embeddings. Preparation
            workers times embedding workers must fit the CPU allocation.
        :type ligand_embedding_workers: int
        :param engine_options:
            Explicit options keyed by configured engine name, recorded in the
            campaign. For example, a Uni-Dock capability receipt or GNINA's
            opt-in SDF transport policy. Backend validation remains enforced.
        :param engine_executables:
            Executable paths or command names keyed by configured engine name.
        :param ligand_publication_policy:
            ``auto`` uses verified completion records on filesystems without
            exclusive directory rename; ``strict`` requires atomic visibility
            of the complete directory. Existing paths are never replaced.
        :type ligand_publication_policy: str
        :param box_algorithm:
            Ligand-derived box algorithm. ``None`` selects ``"pad"`` unless
            ``box_scale`` is supplied explicitly.
        :type box_algorithm: Optional[str]
        :param box_pad:
            Symmetric padding in Angstrom used by the ``"pad"`` algorithm.
        :type box_pad: float
        :param box_scale:
            Scale factor used by the ``"scale"`` algorithm. Supplying this
            without ``box_algorithm`` preserves the legacy scale behavior.
        :type box_scale: Optional[float]
        :param box_isotropic:
            Whether ligand-derived boxes should be isotropic.
        :type box_isotropic: bool
        :param campaign_name:
            Default campaign JSON file name.
        :type campaign_name: str
        """
        self.project_dir = Path(project_dir).resolve()
        if run_namespace is not None:
            import re

            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_namespace):
                raise ValueError("run_namespace must be a simple nonempty identifier")
            self.project_dir = self.project_dir / "runs" / run_namespace
        self.run_namespace = run_namespace
        self.reuse_cache_dir = Path(reuse_cache_dir).resolve() if reuse_cache_dir else None
        self.vina_reuse_maps = bool(vina_reuse_maps)
        if type(ligand_workers) is not int or ligand_workers < 1:
            raise ValueError("ligand_workers must be a positive integer")
        self.ligand_workers = ligand_workers
        if type(ligand_embedding_workers) is not int or ligand_embedding_workers not in (1, 2):
            raise ValueError("ligand_embedding_workers must be 1 or 2")
        self.ligand_embedding_workers = ligand_embedding_workers
        self.execution_mode = requested_mode(execution_mode, pipeline_streaming)
        self.pipeline_streaming = self.execution_mode == "streaming"
        self._execution_route = None
        if docking_output_format not in {"pdbqt", "sdf"}:
            raise ValueError("docking_output_format must be pdbqt or sdf")
        if docking_output_format == "sdf":
            supported = {"smina", "gnina", "gnina-1.3.3", "gnina-1.3.3-fast", "gnina-1.3.3-default1.0"}
            if set(engines or ["smina", "qvina"]) - supported:
                raise ValueError("SDF docking output requires a supported Smina/GNINA engine")
        self.docking_output_format = docking_output_format
        self._ligand_stream_dispatch = None
        self._streaming_execution_provenance = None
        self.ligand_states = dict(ligand_states) if ligand_states is not None else None
        if ligand_publication_policy not in {"auto", "strict"}:
            raise ValueError("ligand_publication_policy must be auto or strict")
        self.ligand_publication_policy = ligand_publication_policy
        self.docking_execution = dict(docking_execution or {})
        self._implicit_n_jobs = n_jobs is None
        self._ligand_preparation_records = []
        self._preparation_context_bytes = None
        self._ligand_lineage_by_file = {}
        self._ligand_preparation_selection = {}
        self.project_dir.mkdir(parents=True, exist_ok=True)

        setup_logging(
            log_dir=self.project_dir,
            log_file=log_file,
            level=log_level,
            colored=log_colored,
            json=log_json,
        )
        self.logger = get_logger(__name__)

        self.engines = list(engines or ["smina", "qvina"])
        for name, value in (("engine_options", engine_options), ("engine_executables", engine_executables)):
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"{name} must map configured engine names to settings")
            unknown = set(value or {}) - set(self.engines)
            if unknown:
                raise ValueError(f"{name} contains unconfigured engines: {sorted(unknown, key=str)}")
        self.engine_options = {}
        for engine, options in (engine_options or {}).items():
            if not isinstance(options, Mapping) or not all(isinstance(k, str) for k in options):
                raise ValueError(f"engine_options[{engine!r}] must be a mapping with string keys")
            try:
                self.engine_options[engine] = json.loads(
                    json.dumps(dict(options), allow_nan=False, default=os.fspath)
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"engine_options[{engine!r}] must contain finite JSON settings or paths"
                ) from error
        self.engine_executables = {}
        for engine, executable in (engine_executables or {}).items():
            if not isinstance(executable, (str, os.PathLike)):
                raise ValueError(f"engine_executables[{engine!r}] must be a path or command name")
            executable = os.fspath(executable)
            if not isinstance(executable, str) or not executable.strip():
                raise ValueError(f"engine_executables[{engine!r}] must be nonempty")
            self.engine_executables[engine] = executable
        self.cpu = cpu
        self.seed = seed
        self.exhaustiveness = exhaustiveness
        self.n_poses = n_poses
        self.n_jobs = cpu if n_jobs is None else n_jobs
        self.progress = progress

        self.receptor_use_meeko = receptor_use_meeko
        self.ligand_output_format = ligand_output_format
        self.ligand_backend = ligand_backend

        if box_algorithm is None:
            resolved_box_algorithm = "scale" if box_scale is not None else "pad"
        else:
            resolved_box_algorithm = str(box_algorithm).strip().lower()
        if resolved_box_algorithm not in {"pad", "scale"}:
            raise ValueError(f"box_algorithm must be one of {{'pad', 'scale'}}, got {box_algorithm!r}.")
        if float(box_pad) < 0.0:
            raise ValueError("box_pad must be non-negative.")
        resolved_box_scale = 2.0 if box_scale is None else float(box_scale)
        if resolved_box_scale <= 0.0:
            raise ValueError("box_scale must be positive.")

        self.box_algorithm = resolved_box_algorithm
        self.box_pad = float(box_pad)
        self.box_scale = resolved_box_scale
        self.box_isotropic = box_isotropic
        self.campaign_name = campaign_name

        self.logger.info(
            "Initialized ProDockPipeline | project_dir=%s | engines=%s | cpu=%s | "
            "n_jobs=%s | seed=%s | exhaustiveness=%s | n_poses=%s | "
            "receptor_use_meeko=%s | ligand_output_format=%s | ligand_backend=%s | "
            "box_algorithm=%s | box_pad=%s | box_scale=%s | "
            "box_isotropic=%s | campaign_name=%s",
            self.project_dir,
            self.engines,
            self.cpu,
            self.n_jobs,
            self.seed,
            self.exhaustiveness,
            self.n_poses,
            self.receptor_use_meeko,
            self.ligand_output_format,
            self.ligand_backend,
            self.box_algorithm,
            self.box_pad,
            self.box_scale,
            self.box_isotropic,
            self.campaign_name,
        )

    @staticmethod
    def _as_vec3(value: Sequence[float], *, field_name: str) -> Vec3:
        """
        Normalize a 3D vector-like sequence to a fixed tuple.

        :param value:
            Sequence containing exactly three numeric values.
        :type value: Sequence[float]
        :param field_name:
            Field name used in error messages.
        :type field_name: str

        :returns:
            Normalized 3-tuple.
        :rtype: Vec3
        """
        if len(value) != 3:
            raise ValueError(f"{field_name!r} must contain exactly 3 values.")
        return (float(value[0]), float(value[1]), float(value[2]))

    def _resolve_path(self, path: PathLike) -> Path:
        """
        Resolve a possibly relative path.

        Resolution strategy:

        1. absolute path stays absolute
        2. existing relative path is resolved from the current working directory
        3. otherwise resolve relative to ``project_dir``

        :param path:
            Input path to normalize.
        :type path: PathLike

        :returns:
            Resolved absolute path.
        :rtype: Path
        """
        p = Path(path)
        if p.is_absolute():
            resolved = p.resolve()
            self.logger.debug("Resolved absolute path: %s -> %s", path, resolved)
            return resolved
        if p.exists():
            resolved = p.resolve()
            self.logger.debug("Resolved existing relative path from cwd: %s -> %s", path, resolved)
            return resolved
        resolved = (self.project_dir / p).resolve()
        self.logger.debug("Resolved project-relative path: %s -> %s", path, resolved)
        return resolved

    def _resolve_db_path(self, db_name: PathLike) -> Path:
        """
        Resolve the SQLite database path.

        Relative database paths are interpreted relative to ``project_dir``.

        :param db_name:
            Database filename or path.
        :type db_name: PathLike

        :returns:
            Absolute database path.
        :rtype: Path
        """
        p = Path(db_name)
        if p.is_absolute():
            resolved = p.resolve()
            self.logger.debug("Resolved absolute db path: %s -> %s", db_name, resolved)
            return resolved
        resolved = (self.project_dir / p).resolve()
        self.logger.debug("Resolved project-relative db path: %s -> %s", db_name, resolved)
        return resolved

    @staticmethod
    def _infer_receptor_id_from_path(path: Path) -> str:
        """
        Infer a receptor ID from a receptor file path.

        :param path:
            Receptor file path.
        :type path: Path

        :returns:
            Inferred receptor identifier.
        :rtype: str
        """
        return path.stem

    def _default_reference_ligand_path(self, record: Dict[str, Any]) -> Path:
        """
        Build the default co-crystal ligand path for a raw receptor record.

        The expected location is::

            <project_dir>/<pdb_id>/reference_ligand/<ligand_code>.sdf

        :param record:
            Raw receptor input record.
        :type record: Dict[str, Any]

        :returns:
            Expected reference ligand path.
        :rtype: Path
        """
        pdb_id = str(record["pdb_id"])
        ligand_code = str(record["ligand_code"])
        ref_path = self.project_dir / pdb_id / "reference_ligand" / f"{ligand_code}.sdf"
        self.logger.debug(
            "Default reference ligand path for receptor %s: %s",
            pdb_id,
            ref_path,
        )
        return ref_path

    def _box_from_record(self, record: Dict[str, Any]) -> Tuple[Vec3, Vec3]:
        """
        Derive docking box information from a receptor record.

        Supported modes are:

        - explicit ``center`` and ``size``
        - automatic box generation from a reference ligand file

        For automatic mode, the method first checks ``reference_ligand`` in the
        input record. If absent, it falls back to the default co-crystal ligand
        location inferred from ``pdb_id`` and ``ligand_code``.

        :param record:
            Raw receptor input record.
        :type record: Dict[str, Any]

        :returns:
            Pair ``(center, size)``.
        :rtype: Tuple[Vec3, Vec3]

        :raises ValueError:
            Raised if neither explicit box coordinates nor a usable reference
            ligand is available.
        :raises FileNotFoundError:
            Raised if the reference ligand path does not exist.

        Example
        -------
        .. code-block:: python

            center, size = pipeline._box_from_record(
                {
                    "pdb_id": "4WKQ",
                    "ligand_code": "IRE",
                }
            )
        """
        pdb_id = str(record.get("pdb_id", "<unknown>"))

        if record.get("center") is not None and record.get("size") is not None:
            center = self._as_vec3(record["center"], field_name="center")
            size = self._as_vec3(record["size"], field_name="size")
            self.logger.info(
                "Using explicit box for receptor %s | center=%s | size=%s",
                pdb_id,
                center,
                size,
            )
            return center, size

        ref_path = record.get("reference_ligand")
        if ref_path is None:
            if "ligand_code" not in record:
                raise ValueError(
                    "Raw receptor record must provide either "
                    "('center' and 'size') or a co-crystal reference ligand "
                    "via 'ligand_code' or 'reference_ligand'."
                )
            ref_path = self._default_reference_ligand_path(record)

        ref_path = self._resolve_path(ref_path)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference ligand file not found: {ref_path}")

        fmt = str(record.get("reference_ligand_format", ref_path.suffix.lstrip(".")))
        if not fmt:
            fmt = "sdf"

        algorithm = str(record.get("box_algorithm", self.box_algorithm)).lower()
        isotropic = bool(record.get("box_isotropic", self.box_isotropic))
        gb = GridBox().load_ligand(str(ref_path), fmt=fmt)

        if algorithm == "pad":
            pad = float(record.get("box_pad", self.box_pad))
            if pad < 0.0:
                raise ValueError("box_pad must be non-negative.")
            self.logger.info(
                "Deriving docking box from reference ligand for receptor %s | "
                "path=%s | fmt=%s | algorithm=pad | pad=%s | isotropic=%s",
                pdb_id,
                ref_path,
                fmt,
                pad,
                isotropic,
            )
            gb.from_ligand_pad(pad=pad, isotropic=isotropic)
        elif algorithm == "scale":
            scale = float(record.get("box_scale", self.box_scale))
            if scale <= 0.0:
                raise ValueError("box_scale must be positive.")
            self.logger.info(
                "Deriving docking box from reference ligand for receptor %s | "
                "path=%s | fmt=%s | algorithm=scale | scale=%s | isotropic=%s",
                pdb_id,
                ref_path,
                fmt,
                scale,
                isotropic,
            )
            gb.from_ligand_scale(scale=scale, isotropic=isotropic)
        else:
            raise ValueError(
                f"box_algorithm must be one of {{'pad', 'scale'}}, got {algorithm!r} for receptor {pdb_id!r}."
            )
        center = self._as_vec3(gb.center, field_name="center")
        size = self._as_vec3(gb.size, field_name="size")

        self.logger.info(
            "Computed box for receptor %s | center=%s | size=%s",
            pdb_id,
            center,
            size,
        )
        return center, size

    def _build_receptor_pdb_map(
        self,
        receptor_specs: Sequence[PreparedReceptorSpec],
        *,
        required: bool = True,
    ) -> Dict[str, Path]:
        """
        Build the receptor ``.pdb`` mapping needed for interaction extraction.

        The mapping is derived directly from the prepared receptor path by
        replacing the suffix with ``.pdb``.

        :param receptor_specs:
            Prepared receptor specifications.
        :type receptor_specs: Sequence[PreparedReceptorSpec]

        :param required:
            Require every companion PDB for interaction analysis. Docking-only
            runs retain available companions without requiring unused files.

        :returns:
            Mapping from receptor ID to receptor ``.pdb`` path.
        :rtype: Dict[str, Path]

        :raises FileNotFoundError:
            Raised if the inferred receptor ``.pdb`` file does not exist.

        Example
        -------
        .. code-block:: python

            receptor_pdb_by_id = pipeline._build_receptor_pdb_map(receptor_specs)
            print(receptor_pdb_by_id["4WKQ"])
        """
        receptor_pdb_by_id: Dict[str, Path] = {}

        self.logger.info(
            "Building receptor PDB map for %d prepared receptors",
            len(receptor_specs),
        )

        for spec in receptor_specs:
            pdb_path = spec.receptor_pdbqt.with_suffix(".pdb")
            self.logger.debug(
                "Inferring receptor PDB path | receptor_id=%s | pdbqt=%s | pdb=%s",
                spec.receptor_id,
                spec.receptor_pdbqt,
                pdb_path,
            )
            if not pdb_path.exists():
                if not required:
                    continue
                raise FileNotFoundError(
                    f"Could not infer receptor PDB file from prepared receptor path: {pdb_path}"
                )
            receptor_pdb_by_id[spec.receptor_id] = pdb_path.resolve()

        self.logger.info("Built receptor PDB map with %d entries", len(receptor_pdb_by_id))
        return receptor_pdb_by_id

    @timed_stage("receptor_preparation")
    def prepare_receptors(
        self,
        *,
        receptors: Optional[List[Dict[str, Any]]] = None,
        prepared_receptors: Optional[List[Dict[str, Any]]] = None,
    ) -> List[PreparedReceptorSpec]:
        """
        Prepare receptor inputs for campaign construction.

        Exactly one receptor input mode must be supplied:

        - ``receptors`` for raw PDB-queryable receptors
        - ``prepared_receptors`` for already prepared receptor ``.pdbqt`` files

        Raw mode will:

        1. call :meth:`PDBQuery.process_batch`
        2. prepare receptor ``.pdb`` to ``.pdbqt``
        3. derive box coordinates from explicit box values or a reference ligand

        Prepared mode will only validate and normalize the provided paths and
        box definitions.

        :param receptors:
            Raw receptor records, typically compatible with
            :meth:`PDBQuery.process_batch`.
        :type receptors: Optional[List[Dict[str, Any]]]
        :param prepared_receptors:
            List of prebuilt receptor records. Each record must contain at least
            ``receptor_pdbqt`` (or ``receptor``), ``center``, and ``size``.
        :type prepared_receptors: Optional[List[Dict[str, Any]]]

        :returns:
            Normalized prepared receptor specifications.
        :rtype: List[PreparedReceptorSpec]

        :raises ValueError:
            Raised if both receptor modes are provided or if neither is
            provided.
        :raises FileNotFoundError:
            Raised if an expected receptor or reference-ligand file is missing.

        Example
        -------
        .. code-block:: python

            receptor_specs = pipeline.prepare_receptors(
                receptors=RECEPTORS
            )

        Example
        -------
        .. code-block:: python

            receptor_specs = pipeline.prepare_receptors(
                prepared_receptors=[
                    {
                        "receptor_id": "4WKQ",
                        "receptor_pdbqt": "Data/testcase/Multi/4WKQ/filtered_protein/4WKQ.pdbqt",
                        "center": (2.865, 193.257, 21.367),
                        "size": (27.091, 27.091, 27.091),
                    }
                ]
            )
        """
        has_raw = receptors is not None
        has_prepared = prepared_receptors is not None

        self.logger.info(
            "Preparing receptors | raw_mode=%s | prepared_mode=%s",
            has_raw,
            has_prepared,
        )

        if has_raw == has_prepared:
            raise ValueError("Provide exactly one of 'receptors' or 'prepared_receptors'.")

        if prepared_receptors is not None:
            self.logger.info(
                "Using prepared receptor mode with %d receptor records",
                len(prepared_receptors),
            )
            specs: List[PreparedReceptorSpec] = []
            for idx, item in enumerate(prepared_receptors, start=1):
                receptor_path = item.get("receptor_pdbqt", item.get("receptor"))
                if receptor_path is None:
                    raise ValueError("Each prepared receptor record must contain 'receptor_pdbqt' or 'receptor'.")

                receptor_path = self._resolve_path(receptor_path)
                receptor_id = str(
                    item.get("receptor_id") or item.get("id") or self._infer_receptor_id_from_path(receptor_path)
                )
                center = self._as_vec3(item["center"], field_name="center")
                size = self._as_vec3(item["size"], field_name="size")

                self.logger.debug(
                    "Prepared receptor record %d | receptor_id=%s | path=%s | center=%s | size=%s",
                    idx,
                    receptor_id,
                    receptor_path,
                    center,
                    size,
                )

                if not receptor_path.exists():
                    raise FileNotFoundError(f"Prepared receptor file not found: {receptor_path}")

                specs.append(
                    PreparedReceptorSpec(
                        receptor_id=receptor_id,
                        receptor_pdbqt=receptor_path,
                        center=center,
                        size=size,
                    )
                )

            self.logger.info("Prepared receptor mode complete | receptors=%d", len(specs))
            return specs

        assert receptors is not None

        self.logger.info("Using raw receptor mode with %d receptor records", len(receptors))
        PDBQuery.process_batch(receptors, output_dir=str(self.project_dir))
        self.logger.info("PDBQuery.process_batch completed | output_dir=%s", self.project_dir)

        specs: List[PreparedReceptorSpec] = []
        for idx, record in enumerate(receptors, start=1):
            pdb_id = str(record["pdb_id"])
            filtered_dir = self.project_dir / pdb_id / "filtered_protein"
            input_pdb = filtered_dir / f"{pdb_id}.pdb"
            output_pdbqt = filtered_dir / f"{pdb_id}.pdbqt"

            self.logger.info(
                "Preparing receptor %d/%d | pdb_id=%s | input_pdb=%s | output_pdbqt=%s",
                idx,
                len(receptors),
                pdb_id,
                input_pdb,
                output_pdbqt,
            )

            if not input_pdb.exists():
                raise FileNotFoundError(f"Expected filtered receptor PDB not found: {input_pdb}")

            rep = ReceptorPrep(use_meeko=self.receptor_use_meeko)
            rep.prep(
                input_pdb=str(input_pdb),
                output_dir=str(filtered_dir),
                out_fmt="pdbqt",
                add_prep_suffix=False,
            )

            self.logger.debug(
                "Receptor preparation finished | pdb_id=%s | output_dir=%s",
                pdb_id,
                filtered_dir,
            )

            center, size = self._box_from_record(record)

            specs.append(
                PreparedReceptorSpec(
                    receptor_id=pdb_id,
                    receptor_pdbqt=output_pdbqt.resolve(),
                    center=center,
                    size=size,
                )
            )

        self.logger.info("Raw receptor preparation complete | receptors=%d", len(specs))
        return specs

    @timed_stage("ligand_preparation")
    def prepare_ligands(
        self,
        *,
        ligands: Optional[List[Dict[str, str]]] = None,
        ligand_dir: Optional[PathLike] = None,
    ) -> Path:
        """
        Prepare or resolve ligand inputs.

        Exactly one ligand input mode must be supplied:

        - ``ligands`` as a list of SMILES records
        - ``ligand_dir`` as an existing directory of prepared ligands

        When ``ligands`` is used, the output directory defaults to
        ``<project_dir>/ligands``.

        :param ligands:
            Ligand records, typically containing ``id`` and ``smiles``.
        :type ligands: Optional[List[Dict[str, str]]]
        :param ligand_dir:
            Existing directory containing prepared ligand files.
        :type ligand_dir: Optional[PathLike]

        :returns:
            Absolute path to the ligand directory used by the campaign.
        :rtype: Path

        :raises ValueError:
            Raised if both ligand modes are provided or if neither is provided.
        :raises FileNotFoundError:
            Raised if the provided ligand directory does not exist.
        :raises NotADirectoryError:
            Raised if the provided ligand path is not a directory.

        Example
        -------
        .. code-block:: python

            ligand_dir = pipeline.prepare_ligands(
                ligands=LIGANDS
            )

        Example
        -------
        .. code-block:: python

            ligand_dir = pipeline.prepare_ligands(
                ligand_dir="Data/testcase/Multi/ligands"
            )
        """
        has_ligands = ligands is not None
        has_ligand_dir = ligand_dir is not None
        self._streaming_execution_provenance = None

        self.logger.info(
            "Preparing ligands | smiles_mode=%s | directory_mode=%s",
            has_ligands,
            has_ligand_dir,
        )

        if has_ligands == has_ligand_dir:
            raise ValueError("Provide exactly one of 'ligands' or 'ligand_dir'.")

        if ligand_dir is not None:
            resolved = self._resolve_path(ligand_dir)
            self.logger.info("Using existing ligand directory: %s", resolved)
            if not resolved.exists():
                raise FileNotFoundError(f"Ligand directory not found: {resolved}")
            if not resolved.is_dir():
                raise NotADirectoryError(f"Not a directory: {resolved}")
            from prodock.reuse import verify_managed_publication

            verify_managed_publication(resolved)
            # A pipeline object may be reused for an unrelated prepared library.
            # Prior readiness decisions and lineage must not filter or label it.
            self._ligand_preparation_records = []
            self._ligand_preparation_selection = {}
            self._ligand_lineage_by_file = {}
            self._preparation_manifest = None
            self._preparation_manifest_bytes = None
            self._preparation_context_bytes = None
            return resolved

        assert ligands is not None

        preparation_settings = json.loads(
            json.dumps(
                {
                    "workers": self.ligand_workers,
                    "states": self.ligand_states or {"policy": "input"},
                    "seed": self.seed,
                    "converter_backend": self.ligand_backend,
                    "output_format": self.ligand_output_format,
                    "publication_policy": self.ligand_publication_policy,
                }
            )
        )

        if self.ligand_embedding_workers != 1:
            preparation_settings["embedding_workers"] = self.ligand_embedding_workers

        out_dir = self.project_dir / "ligands"
        if self.reuse_cache_dir and not self.pipeline_streaming:
            import uuid

            out_dir = out_dir / ("prepared-" + uuid.uuid4().hex)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(
            "Preparing %d ligands from SMILES into %s | output_format=%s | backend=%s | seed=%s",
            len(ligands),
            out_dir,
            self.ligand_output_format,
            self.ligand_backend,
            self.seed,
        )

        with LigandPrep(
            output_dir=str(out_dir),
            smiles_key="smiles",
            name_key="id",
            **({"reuse_cache_dir": self.reuse_cache_dir} if self.reuse_cache_dir else {}),
        ) as preparer:
            preparer.set_conformer_seed(self.seed).set_output_format(self.ligand_output_format)
            if str(self.ligand_output_format).lower() == "sdf":
                preparer.set_engine(self.engines[0] if len(self.engines) == 1 else None)
            preparer.set_converter_backend(self.ligand_backend)
            preparer.set_preparation_workers(self.ligand_workers)
            if self.ligand_embedding_workers != 1:
                preparer.set_embedding_workers(self.ligand_embedding_workers)
            preparer.set_publication_policy(self.ligand_publication_policy)
            if self.ligand_states is not None:
                preparer.set_state_policy(**self.ligand_states)
            if self._ligand_stream_dispatch is not None:
                preparer._processing_dispatch = self._ligand_stream_dispatch
            preparer.from_list_of_dicts(ligands).process_all()
            preparer.save_manifest(out_dir / "preparation_manifest.csv")
            self._ligand_preparation_selection = {}
            for engine in self.engines:
                selected = preparer.select_engine_inputs(engine)
                selected["paths"] = [str(p) for p in selected["paths"]]
                selected["execution_policy"] = "skip_explicit_unsupported; unassessed_require_engine_validation"
                self._ligand_preparation_selection[engine] = selected
            fields = (
                "index",
                "smiles",
                "name",
                "status",
                "error",
                "lineage",
                "fragment_selection",
                "state_generation",
                "engine_readiness",
                "diagnostics",
                "execution",
                "preparation",
                "failure_class",
                "failure_diagnosis",
                "output_publication",
            )
            self._ligand_preparation_records = [
                {**{k: r.get(k) for k in fields}, "out_path": str(r["out_path"]) if r.get("out_path") else None}
                for r in preparer.records
            ]
        from prodock.dock.runtime import atomic_json

        self._preparation_manifest = out_dir / "preparation_manifest.json"
        atomic_json(self._preparation_manifest, self._ligand_preparation_records)
        self._preparation_manifest_bytes = self._preparation_manifest.read_bytes()
        manifest_sha256 = hashlib.sha256(self._preparation_manifest_bytes).hexdigest()
        self._ligand_lineage_by_file = {}
        for record_number, record in enumerate(self._ligand_preparation_records):
            if record["out_path"]:
                lineage = record.get("lineage") or {}
                self._ligand_lineage_by_file[Path(record["out_path"]).stem] = {
                    "manifest_sha256": manifest_sha256,
                    "record_number": record_number,
                    "lineage": {
                        key: lineage.get(key) for key in ("source_id", "parent_id", "state_id", "conformer_id")
                    },
                }
        atomic_json(out_dir / "engine_readiness.json", self._ligand_preparation_selection)
        # Retain the executed recipe, independent of settings changed before
        # database publication or another campaign on this pipeline object.
        self._preparation_context_bytes = json.dumps(
            {
                **preparation_settings,
                "engine_selection": self._ligand_preparation_selection,
            }
        ).encode("utf-8")

        resolved = out_dir.resolve()
        self.logger.info("Ligand preparation complete | ligand_dir=%s", resolved)
        return resolved

    @timed_stage("preparation_docking_overlapped")
    def _prepare_streaming_ligands(self, ligands):
        # The overlap is one wall-time stage; summing separate preparation and
        # docking wall intervals here would double-count the same work.
        return ProDockPipeline.prepare_ligands.__wrapped__(self, ligands=ligands)

    @timed_stage("campaign_assembly")
    def build_campaign(
        self,
        *,
        receptor_specs: Sequence[PreparedReceptorSpec],
        ligand_dir: PathLike,
    ) -> Campaign:
        """
        Build a :class:`Campaign` from prepared receptors and ligands.

        :param receptor_specs:
            Prepared receptor specifications.
        :type receptor_specs: Sequence[PreparedReceptorSpec]
        :param ligand_dir:
            Directory containing final ligand files.
        :type ligand_dir: PathLike

        :returns:
            Campaign object ready to be serialized or executed.
        :rtype: Campaign

        Example
        -------
        .. code-block:: python

            campaign = pipeline.build_campaign(
                receptor_specs=receptor_specs,
                ligand_dir=ligand_dir,
            )
            print(campaign)
        """
        ligand_dir = self._resolve_path(ligand_dir)
        from prodock.reuse import verify_managed_publication

        verify_managed_publication(ligand_dir)

        pdb_ids = [spec.receptor_id for spec in receptor_specs]
        receptors = [str(spec.receptor_pdbqt) for spec in receptor_specs]
        boxes = [(spec.center, spec.size) for spec in receptor_specs]

        self.logger.info(
            "Building campaign | project_dir=%s | receptors=%d | ligand_dir=%s | engines=%s",
            self.project_dir,
            len(receptor_specs),
            ligand_dir,
            self.engines,
        )
        self.logger.debug("Campaign receptor_ids=%s", pdb_ids)

        campaign = Campaign.from_shared_ligand_dir(
            working_dir=str(self.project_dir),
            pdb_ids=pdb_ids,
            receptors=receptors,
            boxes=boxes,
            engines=self.engines,
            ligand_dir=str(ligand_dir),
            cpu=self.cpu,
            seed=self.seed,
            exhaustiveness=self.exhaustiveness,
            n_poses=self.n_poses,
            **({"ligand_pattern": "*.sdf"} if str(self.ligand_output_format).lower() == "sdf" else {}),
        )

        if self._ligand_preparation_selection:
            for receptor in campaign.receptors:
                retained = []
                for software in receptor.softwares:
                    selection = self._ligand_preparation_selection[software.name]
                    allowed = {
                        str(Path(r["out_path"]).resolve())
                        for r in selection["records"]
                        if r["out_path"] and r["status"] in {"ready", "unassessed"}
                    }
                    software.ligands = [
                        lig for lig in software.ligands if str(Path(lig.ligand).resolve()) in allowed
                    ]
                    if software.ligands:
                        retained.append(software)
                receptor.softwares = retained
            if not any(r.softwares for r in campaign.receptors):
                raise ValueError(
                    "No eligible engine inputs; see preparation_manifest.json and engine_readiness.json"
                )
        for receptor in campaign.receptors:
            for software in receptor.softwares:
                if software.name in self.engine_options:
                    software.extra["engine_options"] = deepcopy(self.engine_options[software.name])
                if software.name in self.engine_executables:
                    software.extra["executable"] = self.engine_executables[software.name]
                if self.docking_output_format != "pdbqt":
                    # Campaign shares its scanned ligand objects across engines;
                    # each explicit output path belongs to one engine only.
                    software.ligands = deepcopy(software.ligands)
                    for ligand in software.ligands:
                        ligand.out = str(
                            Path(receptor.out_dir)
                            / software.name
                            / (ligand.id + "_docked." + self.docking_output_format)
                        )
        self.logger.info("Campaign construction complete")
        return campaign

    @timed_stage("campaign_persistence")
    def save_campaign(
        self,
        campaign: Campaign,
        *,
        campaign_name: Optional[str] = None,
    ) -> Path:
        """
        Save a campaign JSON file under the project directory.

        :param campaign:
            Campaign instance to serialize.
        :type campaign: Campaign
        :param campaign_name:
            Output JSON file name. If ``None``, the pipeline default is used.
        :type campaign_name: Optional[str]

        :returns:
            Path to the written JSON file.
        :rtype: Path

        Example
        -------
        .. code-block:: python

            campaign_json = pipeline.save_campaign(campaign)
            print(campaign_json)
        """
        name = campaign_name or self.campaign_name
        out_path = self.project_dir / name
        self.logger.info("Saving campaign JSON to %s", out_path)
        campaign.save_json(str(out_path))
        resolved = out_path.resolve()
        self._saved_campaign_path = resolved
        # Freeze the serialized execution plan before another process or later
        # user edit can change the file used for provenance.
        self._saved_campaign_bytes = resolved.read_bytes()
        self.logger.info("Campaign JSON written: %s", resolved)
        return resolved

    @timed_stage("pose_loading")
    def crawl_poses(self, *, backend: str = "auto") -> pd.DataFrame:
        """
        Crawl docked poses from the project directory.

        This wraps :class:`prodock.postprocess.pose.PoseCrawler` using the
        pipeline project directory as the crawl root.

        :param backend:
            Molecule loading backend passed to :meth:`PoseCrawler.crawl_mols`.
        :type backend: str

        :returns:
            Crawled pose dataframe.
        :rtype: pandas.DataFrame

        Example
        -------
        .. code-block:: python

            pose_df = pipeline.crawl_poses(backend="obabel")
            print(pose_df.head())
        """
        self.logger.info(
            "Crawling poses from project directory | root=%s | backend=%s",
            self.project_dir,
            backend,
        )
        current = getattr(self, "_current_pose_results", None)
        if current is None:
            pose_df = PoseCrawler([str(self.project_dir)]).crawl_mols(backend=backend)
        else:
            frames = []
            for result in current:
                if not result.success or not result.out_path:
                    continue
                if Path(result.out_path).suffix.lower() == ".sdf":
                    from prodock.postprocess.pose.native_sdf import native_sdf_rows

                    chunk = pd.DataFrame(native_sdf_rows(result))
                else:
                    chunk = PoseCrawler([str(result.out_path)], engine=result.engine_name).crawl_mols(
                        backend=backend
                    )
                chunk["receptor_id"] = result.receptor_id
                chunk["ligand_id"] = result.ligand_id
                frames.append(chunk)
            pose_df = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=["receptor_id", "ligand_id", "engine", "pose_rank", "affinity", "mol"])
            )

        if self._ligand_lineage_by_file and "ligand_id" in pose_df.columns:

            def add_preparation(row):
                existing = row.get("pose_metadata")
                metadata = dict(existing) if isinstance(existing, dict) else {}
                record = self._ligand_lineage_by_file.get(str(row["ligand_id"]))
                if record is not None:
                    metadata["ligand_preparation"] = record
                return metadata

            pose_df["pose_metadata"] = (
                pose_df.apply(add_preparation, axis=1) if len(pose_df) else pd.Series(dtype=object)
            )

        self.logger.info(
            "Pose crawling complete | rows=%d | columns=%d",
            len(pose_df),
            len(pose_df.columns),
        )
        self.logger.debug("Pose dataframe columns=%s", list(pose_df.columns))
        return pose_df

    def check_pose_quality(self, poses, receptors, *, config="dock", on_error="raise"):
        """Retain full quality diagnostics in this run's quality_report.json."""
        from .postprocess.quality import check_pose_quality

        report = check_pose_quality(
            poses, receptors, config=config, reuse_cache_dir=self.reuse_cache_dir, on_error=on_error
        )
        report.export(self.project_dir / "quality_report.json")
        return report

    @timed_stage("interaction_analysis")
    def extract_interactions(
        self,
        *,
        poses: pd.DataFrame,
        receptor_specs: Sequence[PreparedReceptorSpec],
        batch_size: int = 1,
        progress: bool = False,
        n_jobs: int = 1,
        include_fingerprint_columns: bool = True,
        include_interaction_events: bool = True,
        include_bitvectors: bool = False,
        include_countvectors: bool = False,
        fail_fast: bool = True,
        use_profiler: bool = False,
        receptor_guess_bonds: bool = False,
        interaction_receptor_pdb_by_id: Optional[Dict[str, PathLike]] = None,
        interaction_ultra_safe: bool = True,
        interaction_reference_poses: Optional[pd.DataFrame] = None,
        pose_id_col: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Path]]:
        """
        Extract protein-ligand interactions from a crawled pose dataframe.

        ``interaction_reference_poses`` optionally supplies one explicit pose per
        receptor, in the receptor coordinate frame. It is profiled with the same
        settings as candidates. The result adds ``contact_comparison_df`` and
        persisted ``pose_metadata.contact_comparison`` with shared, absent, and
        additional residue/type pairs. Full events remain available; no ranking
        or pose selection is performed. A reference is never a receptor crop.

        ``pose_id_col`` explicitly preserves caller-supplied pose identities,
        including distinct prepared states of the same parent. The column must
        exist and contain unique, non-null identifiers in candidates and any
        reference table. Omission retains the existing generated-ID behavior.

        The receptor ``.pdb`` mapping is automatically derived from the prepared
        receptor ``.pdbqt`` files by replacing ``.pdbqt`` with ``.pdb``.

        By default this method uses
        :func:`extract_pose_table_interactions`. Optionally, it can use
        :class:`InteractionProfiler`.

        :param poses:
            Pose dataframe returned by :meth:`crawl_poses`.
        :type poses: pandas.DataFrame
        :param receptor_specs:
            Prepared receptor specifications.
        :type receptor_specs: Sequence[PreparedReceptorSpec]
        :param batch_size:
            Batch size for interaction extraction.
        :type batch_size: int
        :param progress:
            Whether to show progress.
        :type progress: bool
        :param n_jobs:
            Number of parallel jobs.
        :type n_jobs: int
        :param include_fingerprint_columns:
            Whether to include fingerprint columns.
        :type include_fingerprint_columns: bool
        :param include_interaction_events:
            Whether to include the long-form interaction-event dataframe.
        :type include_interaction_events: bool
        :param include_bitvectors:
            Whether to include bitvectors.
        :type include_bitvectors: bool
        :param include_countvectors:
            Whether to include countvectors.
        :type include_countvectors: bool
        :param fail_fast:
            Whether to fail on the first extraction error.
        :type fail_fast: bool
        :param use_profiler:
            Whether to use :class:`InteractionProfiler` instead of the
            functional wrapper.
        :type use_profiler: bool

        :returns:
            Tuple ``(interaction_result, receptor_pdb_by_id)``.
        :rtype: Tuple[Any, Dict[str, Path]]

        Example
        -------
        .. code-block:: python

            interaction_result, receptor_pdb_by_id = pipeline.extract_interactions(
                poses=pose_df,
                receptor_specs=receptor_specs,
                batch_size=1,
                progress=False,
                n_jobs=1,
            )

            merged_df = interaction_result.merged_df
            interaction_df = interaction_result.interaction_df
            summary_df = interaction_result.summary_df
            compact = interaction_result.summary_dict(kind="compact")
        """
        self.logger.info(
            "Starting interaction extraction | poses=%d | receptors=%d | batch_size=%d | "
            "progress=%s | n_jobs=%d | use_profiler=%s | include_fingerprint_columns=%s | "
            "include_interaction_events=%s | include_bitvectors=%s | include_countvectors=%s | fail_fast=%s",
            len(poses),
            len(receptor_specs),
            batch_size,
            progress,
            n_jobs,
            use_profiler,
            include_fingerprint_columns,
            include_interaction_events,
            include_bitvectors,
            include_countvectors,
            fail_fast,
        )

        if interaction_receptor_pdb_by_id is None:
            receptor_pdb_by_id = self._build_receptor_pdb_map(receptor_specs)
        else:
            expected = {spec.receptor_id for spec in receptor_specs}
            if set(interaction_receptor_pdb_by_id) != expected:
                raise ValueError("interaction_receptor_pdb_by_id must match all receptor IDs exactly")
            receptor_pdb_by_id = {
                key: Path(value).resolve() for key, value in interaction_receptor_pdb_by_id.items()
            }
            for path in receptor_pdb_by_id.values():
                if not path.is_file():
                    raise FileNotFoundError(path)
        profile_inputs = {
            key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for key, path in receptor_pdb_by_id.items()
        }
        for key, path in receptor_pdb_by_id.items():
            receipt_path = path.parent / "profiling-receptor.json"
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt.get("status") != "validated"
                    or receipt.get("receptor_sha256") != profile_inputs[key]["sha256"]
                ):
                    raise ValueError("Profiling receptor does not match its preparation receipt")
                profile_inputs[key]["preparation"] = {
                    "receipt_path": str(receipt_path),
                    "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                    "policy": receipt["policy"],
                    "hydrogen_policy": receipt["hydrogen_policy"],
                    "input_sha256": receipt["input_sha256"],
                    "settings": receipt["preparation"]["settings"],
                }
        receptor_pdb_by_id_str = {k: str(v) for k, v in receptor_pdb_by_id.items()}
        self.logger.debug(
            "Interaction receptor_pdb_by_id keys=%s",
            list(receptor_pdb_by_id_str.keys()),
        )

        if interaction_reference_poses is not None:
            from prodock.postprocess.interaction.contact_comparison import validate_reference_poses

            validate_reference_poses(interaction_reference_poses, receptor_pdb_by_id)
            if not include_interaction_events:
                raise ValueError("Reference comparison requires interaction events")

        if type(interaction_ultra_safe) is not bool:
            raise ValueError("interaction_ultra_safe must be a boolean")
        options = dict(
            batch_size=batch_size,
            ultra_safe=interaction_ultra_safe,
            include_fingerprint_columns=include_fingerprint_columns,
            include_interaction_events=include_interaction_events,
            include_bitvectors=include_bitvectors,
            include_countvectors=include_countvectors,
            fail_fast=fail_fast,
        )
        if pose_id_col is not None:
            if not isinstance(pose_id_col, str) or not pose_id_col:
                raise ValueError("pose_id_col must be a nonempty column name")
            for label, frame in (("candidate", poses), ("reference", interaction_reference_poses)):
                if frame is None:
                    continue
                if pose_id_col not in frame:
                    raise ValueError(f"Missing {label} pose identity column: {pose_id_col}")
                identities = frame[pose_id_col]
                if identities.isna().any() or identities.astype(str).duplicated().any():
                    raise ValueError(f"{label} pose IDs must be unique and non-null")
            options["pose_id_col"] = pose_id_col
        if use_profiler:
            profiler = InteractionProfiler(
                receptor_guess_bonds=receptor_guess_bonds, progress=progress, n_jobs=n_jobs
            )
            runner = profiler.run_pose_table
        else:
            runner = extract_pose_table_interactions
            options.update(progress=progress, n_jobs=n_jobs, receptor_guess_bonds=receptor_guess_bonds)
        if self.reuse_cache_dir and not use_profiler:
            from prodock.postprocess.interaction.reuse import cached_interactions

            result = cached_interactions(
                runner,
                poses=poses,
                receptor_pdb_by_id=receptor_pdb_by_id_str,
                cache_dir=self.reuse_cache_dir,
                **options,
            )
        else:
            result = runner(poses=poses, receptor_pdb_by_id=receptor_pdb_by_id_str, **options)

        if interaction_reference_poses is not None:
            from prodock.postprocess.interaction.contact_comparison import attach_reference_comparison

            # The same runner, receptor, and options profile both inputs. Reference
            # poses never restrict extraction or enter the candidate docking table.
            reference_result = runner(
                poses=interaction_reference_poses, receptor_pdb_by_id=receptor_pdb_by_id_str, **options
            )
            attach_reference_comparison(result, reference_result)

        for key, record in profile_inputs.items():
            if hashlib.sha256(receptor_pdb_by_id[key].read_bytes()).hexdigest() != record["sha256"]:
                raise RuntimeError("Profiling receptor changed during interaction extraction")
            preparation = record.get("preparation")
            if (
                preparation
                and hashlib.sha256(Path(preparation["receipt_path"]).read_bytes()).hexdigest()
                != preparation["receipt_sha256"]
            ):
                raise RuntimeError("Profiling preparation receipt changed during extraction")
        result.settings = {
            **result.settings,
            "profiling_receptors": profile_inputs,
            "profiling_receptor_source": "explicit"
            if interaction_receptor_pdb_by_id is not None
            else "companion_pdb",
        }

        merged_rows = len(result.merged_df) if getattr(result, "merged_df", None) is not None else 0
        interaction_rows = len(result.interaction_df) if getattr(result, "interaction_df", None) is not None else 0
        summary_rows = len(result.summary_df) if getattr(result, "summary_df", None) is not None else 0

        self.logger.info(
            "Interaction extraction complete | merged_rows=%d | interaction_rows=%d | summary_rows=%d",
            merged_rows,
            interaction_rows,
            summary_rows,
        )
        return result, receptor_pdb_by_id

    @timed_stage("database_persistence")
    def save_database(
        self,
        *,
        df: pd.DataFrame,
        interactions_by_pose: Optional[Dict[str, Any]] = None,
        db_name: PathLike = "prodock.db",
        replace: bool = True,
        replace_interactions: bool = True,
        analysis_settings: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Create or update a project-local SQLite database and insert results.

        Relative database names are created inside ``project_dir``. With the
        default configuration, the database path is::

            <project_dir>/prodock.db

        :param df:
            Dataframe to insert.
        :type df: pandas.DataFrame
        :param interactions_by_pose:
            Optional compact or detailed interaction dictionary keyed by pose identifier.
        :type interactions_by_pose: Optional[Dict[str, Any]]
        :param db_name:
            Database filename or relative path under ``project_dir``.
        :type db_name: PathLike
        :param replace:
            Whether to replace existing pose rows.
        :type replace: bool
        :param replace_interactions:
            Whether to replace existing interaction rows.
        :type replace_interactions: bool

        :returns:
            Absolute path to the SQLite database.
        :rtype: Path

        Example
        -------
        .. code-block:: python

            db_path = pipeline.save_database(
                df=merged_df,
                interactions_by_pose=compact,
                db_name="prodock.db",
            )
            print(db_path)
        """
        db_path = self._resolve_db_path(db_name)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info(
            "Saving results to database | db_path=%s | rows=%d | columns=%d | "
            "with_interactions=%s | replace=%s | replace_interactions=%s",
            db_path,
            len(df),
            len(df.columns),
            interactions_by_pose is not None,
            replace,
            replace_interactions,
        )
        self.logger.debug("Database dataframe columns=%s", list(df.columns))

        # Scratch construction is opt-in and applies only to a new destination.
        # Existing databases keep normal SQLite append/update transactions.
        scratch_dir = os.environ.get("PRODOCK_IMPORT_SCRATCH")
        database_scope = (
            PoseDatabase.build_fresh(db_path, scratch_dir=scratch_dir)
            if scratch_dir and not db_path.exists() and not db_path.is_symlink()
            else PoseDatabase(str(db_path), create=True)
        )
        with database_scope as db:
            # Record run/campaign provenance and stamp inserted poses with its run_id.
            try:
                _prodock_version = importlib.metadata.version("prodock")
            except Exception:
                _prodock_version = None
            campaign_path = getattr(self, "_saved_campaign_path", self.project_dir / self.campaign_name)
            provenance = {"python_version": platform.python_version()}
            if self._execution_route is not None:
                provenance["execution_route"] = self._execution_route
            manifest = getattr(self, "_preparation_manifest", None)
            manifest_bytes = getattr(self, "_preparation_manifest_bytes", None)
            if manifest_bytes is not None:
                context_bytes = getattr(self, "_preparation_context_bytes", None)
                preparation_context = (
                    json.loads(context_bytes)
                    if context_bytes is not None
                    else {
                        "engine_selection": self._ligand_preparation_selection,
                        "workers": self.ligand_workers,
                        "states": self.ligand_states or {"policy": "input"},
                        "publication_policy": self.ligand_publication_policy,
                    }
                )
                provenance["ligand_preparation"] = {
                    **preparation_context,
                    "manifest_path": str(manifest),
                    "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "records": json.loads(manifest_bytes),
                }
            if self.docking_execution:
                provenance["docking_execution"] = self.docking_execution
            if self._streaming_execution_provenance is not None:
                provenance["pipeline_streaming"] = self._streaming_execution_provenance
            if self.docking_output_format != "pdbqt":
                provenance["docking_output_format"] = self.docking_output_format
            campaign_bytes = getattr(self, "_saved_campaign_bytes", None)
            if campaign_bytes is None and campaign_path.is_file():
                campaign_bytes = campaign_path.read_bytes()
            if campaign_bytes is not None:
                provenance["campaign"] = json.loads(campaign_bytes)
                provenance["campaign_sha256"] = hashlib.sha256(campaign_bytes).hexdigest()
            else:
                provenance["campaign"] = None
            db.create_run(
                name=getattr(self, "campaign_name", None),
                config={
                    **provenance,
                    "run_namespace": self.run_namespace,
                    **({"interaction_analysis": analysis_settings} if analysis_settings is not None else {}),
                    "engines": list(self.engines),
                    "cpu": self.cpu,
                    "seed": self.seed,
                    "exhaustiveness": self.exhaustiveness,
                    "n_poses": self.n_poses,
                    "n_jobs": self.n_jobs,
                    "box_algorithm": self.box_algorithm,
                    "box_pad": self.box_pad,
                    "box_scale": self.box_scale,
                    "box_isotropic": self.box_isotropic,
                    "ligand_backend": self.ligand_backend,
                    "ligand_output_format": self.ligand_output_format,
                },
                prodock_version=_prodock_version,
            )

            if interactions_by_pose is None:
                db.insert_dataframe(
                    df,
                    replace=replace,
                )
            else:
                db.insert_dataframe(
                    df,
                    interactions_by_pose=interactions_by_pose,
                    replace=replace,
                    replace_interactions=replace_interactions,
                )

        resolved = db_path.resolve()
        self.logger.info("Database write complete | db_path=%s", resolved)
        return resolved

    @timed_stage("public_pipeline")
    def run(
        self,
        *,
        receptors: Optional[List[Dict[str, Any]]] = None,
        prepared_receptors: Optional[List[Dict[str, Any]]] = None,
        ligands: Optional[List[Dict[str, str]]] = None,
        ligand_dir: Optional[PathLike] = None,
        campaign_name: Optional[str] = None,
        crawl_backend: str = "auto",
        extract_interaction: bool = False,
        interaction_batch_size: int = 1,
        interaction_progress: bool = False,
        interaction_n_jobs: int = 1,
        include_fingerprint_columns: bool = True,
        include_interaction_events: bool = True,
        include_bitvectors: bool = False,
        include_countvectors: bool = False,
        fail_fast: bool = True,
        use_interaction_profiler: bool = False,
        receptor_guess_bonds: bool = False,
        interaction_receptor_pdb_by_id: Optional[Dict[str, PathLike]] = None,
        interaction_ultra_safe: bool = True,
        interaction_reference_poses: Optional[pd.DataFrame] = None,
        save_to_database: bool = True,
        db_name: PathLike = "prodock.db",
        replace: bool = True,
        replace_interactions: bool = True,
    ) -> ProDockResult:
        """
        Execute the full ProDock pipeline.

        This method performs the full end-to-end automation:

        1. prepare or validate receptors
        2. prepare or resolve ligands
        3. build and save the campaign JSON
        4. run batch docking
        5. run pose crawling on the project directory
        6. optionally extract interactions
        7. optionally create ``<project_dir>/prodock.db`` and insert results

        :param receptors:
            Raw receptor records for full receptor acquisition and preparation
            mode.
        :type receptors: Optional[List[Dict[str, Any]]]
        :param prepared_receptors:
            Already prepared receptor records for direct docking mode.
        :type prepared_receptors: Optional[List[Dict[str, Any]]]
        :param ligands:
            Ligand SMILES records for ligand preparation mode.
        :type ligands: Optional[List[Dict[str, str]]]
        :param ligand_dir:
            Existing prepared ligand directory for direct docking mode.
        :type ligand_dir: Optional[PathLike]
        :param campaign_name:
            Output campaign JSON file name.
        :type campaign_name: Optional[str]
        :param crawl_backend:
            Backend passed to :meth:`crawl_poses`.
        :type crawl_backend: str
        :param extract_interaction:
            Whether to run interaction extraction after pose crawling.
        :type extract_interaction: bool
        :param interaction_batch_size:
            Interaction extraction batch size.
        :type interaction_batch_size: int
        :param interaction_progress:
            Whether to show progress during interaction extraction.
        :type interaction_progress: bool
        :param interaction_n_jobs:
            Parallel jobs for interaction extraction.
        :type interaction_n_jobs: int
        :param include_fingerprint_columns:
            Whether to include fingerprint columns in interaction output.
        :type include_fingerprint_columns: bool
        :param include_interaction_events:
            Whether to include long-form interaction events.
        :type include_interaction_events: bool
        :param include_bitvectors:
            Whether to include bitvectors.
        :type include_bitvectors: bool
        :param include_countvectors:
            Whether to include countvectors.
        :type include_countvectors: bool
        :param fail_fast:
            Whether interaction extraction should fail immediately on errors.
        :type fail_fast: bool
        :param use_interaction_profiler:
            Whether to use :class:`InteractionProfiler` for interaction
            extraction.
        :type use_interaction_profiler: bool
        :param receptor_guess_bonds:
            Whether ProLIF should guess receptor bonds during interaction
            extraction. Disabled by default because enabling it can segfault
            on some receptor topologies; when disabled, MDAnalysis still infers
            bonds through its RDKit converter.
        :type receptor_guess_bonds: bool
        :param save_to_database:
            Whether to create or update the SQLite database and insert results.
        :type save_to_database: bool
        :param db_name:
            Database filename or relative path under ``project_dir``.
        :type db_name: PathLike
        :param replace:
            Whether database insertion should replace existing pose rows.
        :type replace: bool
        :param replace_interactions:
            Whether database insertion should replace existing interaction rows.
        :type replace_interactions: bool

        :returns:
            Structured pipeline result.
        :rtype: ProDockResult

        Example
        -------
        .. code-block:: python

            result = pipeline.run(
                receptors=RECEPTORS,
                ligands=LIGANDS,
                extract_interaction=True,
                db_name="prodock.db",
            )

            print(result.campaign_json)
            print(result.db_path)
            print(result.pose_df.head())
            print(result.merged_df.head())

        Example
        -------
        .. code-block:: python

            result = pipeline.run(
                prepared_receptors=[
                    {
                        "receptor_id": "4WKQ",
                        "receptor_pdbqt": "Data/testcase/Multi/4WKQ/filtered_protein/4WKQ.pdbqt",
                        "center": (2.865, 193.257, 21.367),
                        "size": (27.091, 27.091, 27.091),
                    }
                ],
                ligand_dir="Data/testcase/Multi/ligands",
                extract_interaction=True,
                interaction_batch_size=1,
                interaction_n_jobs=1,
            )
        """
        self.logger.info(
            "Starting ProDock pipeline run | project_dir=%s | extract_interaction=%s | "
            "save_to_database=%s | crawl_backend=%s | db_name=%s",
            self.project_dir,
            extract_interaction,
            save_to_database,
            crawl_backend,
            db_name,
        )

        route = resolve_execution_mode(self, ligands=ligands, ligand_dir=ligand_dir)
        from prodock.dock.runtime import atomic_json

        route_path = self.project_dir / "execution-route.json"
        if route_path.exists():
            recorded = json.loads(route_path.read_text())
            for key in ("resolved_route", "scheduler_version", "input_kind"):
                if recorded.get(key) != route[key]:
                    raise ValueError("Recorded execution route changed; use a new run_namespace")
        self._execution_route = route
        self.pipeline_streaming = route["resolved_route"] == "streaming"
        atomic_json(route_path, route)

        receptor_specs = self.prepare_receptors(
            receptors=receptors,
            prepared_receptors=prepared_receptors,
        )
        self.logger.info("Receptor stage complete | receptors=%d", len(receptor_specs))

        if self.pipeline_streaming:
            if ligands is None or ligand_dir is not None:
                raise ValueError("pipeline_streaming requires raw ligand records")
            from prodock.pipeline_stream import StreamingExecution

            with StreamingExecution(self, receptor_specs) as execution:
                self._ligand_stream_dispatch = execution
                try:
                    final_ligand_dir = self._prepare_streaming_ligands(ligands)
                finally:
                    self._ligand_stream_dispatch = None
                docking_results = execution.results
                execution_bytes = execution.manifest_path.read_bytes()
                self._streaming_execution_provenance = {
                    "manifest_path": str(execution.manifest_path),
                    "manifest_sha256": hashlib.sha256(execution_bytes).hexdigest(),
                    "execution": json.loads(execution_bytes),
                }
            campaign = self.build_campaign(receptor_specs=receptor_specs, ligand_dir=final_ligand_dir)
            campaign_json = self.save_campaign(campaign, campaign_name=campaign_name)
            self._current_pose_results = docking_results
        else:
            final_ligand_dir = self.prepare_ligands(
                ligands=ligands,
                ligand_dir=ligand_dir,
            )
            self.logger.info("Ligand stage complete | ligand_dir=%s", final_ligand_dir)

            campaign = self.build_campaign(
                receptor_specs=receptor_specs,
                ligand_dir=final_ligand_dir,
            )

            campaign_json = self.save_campaign(
                campaign,
                campaign_name=campaign_name,
            )

            self.logger.info(
                "Launching batch docking | campaign_json=%s | n_jobs=%s | progress=%s",
                campaign_json,
                self.n_jobs,
                self.progress,
            )
            # ``BatchDock.run_from_config`` is a classmethod: calling it on an
            # instance does not use that instance's settings, it builds a fresh
            # BatchDock from whatever ``n_jobs``/``progress`` are recorded in the
            # campaign file itself (defaulting to n_jobs=1 when absent). Override
            # those fields on the loaded config so this pipeline's n_jobs/progress
            # actually take effect instead of silently falling back to serial
            # execution.
            batch_cfg = BatchConfig.from_file(str(campaign_json))
            if self._implicit_n_jobs:
                from prodock.dock.runtime import cpu_allocation

                allocation = cpu_allocation(self.docking_execution.get("cpu_budget"))
                self.n_jobs = max(1, min(self.n_jobs, allocation // max(1, self.cpu)))
            batch_cfg.n_jobs = self.n_jobs
            batch_cfg.progress = self.progress
            if self.reuse_cache_dir or self.vina_reuse_maps or self.docking_execution:
                docking_results = timed_docking(
                    BatchDock.run_from_config,
                    batch_cfg,
                    reuse_cache_dir=self.reuse_cache_dir,
                    vina_reuse_maps=self.vina_reuse_maps,
                    **({"execution_options": self.docking_execution} if self.docking_execution else {}),
                )
            else:
                docking_results = timed_docking(BatchDock.run_from_config, batch_cfg)
            self.logger.info("Batch docking complete")
            if (
                self.reuse_cache_dir
                or self.run_namespace
                or self.docking_execution
                or self.ligand_states
                or self.docking_output_format != "pdbqt"
            ):
                self._current_pose_results = docking_results

        pose_df = self.crawl_poses(backend=crawl_backend)

        receptor_pdb_by_id: Dict[str, Path] = {}
        interaction_result: Any = None
        merged_df = pose_df
        interaction_df: Optional[pd.DataFrame] = None
        summary_df: Optional[pd.DataFrame] = None
        compact_interactions: Optional[Dict[str, Any]] = None

        if extract_interaction:
            self.logger.info("Interaction extraction enabled")
            try:
                interaction_result, receptor_pdb_by_id = self.extract_interactions(
                    poses=pose_df,
                    receptor_specs=receptor_specs,
                    batch_size=interaction_batch_size,
                    progress=interaction_progress,
                    n_jobs=interaction_n_jobs,
                    include_fingerprint_columns=include_fingerprint_columns,
                    include_interaction_events=include_interaction_events,
                    include_bitvectors=include_bitvectors,
                    include_countvectors=include_countvectors,
                    fail_fast=fail_fast,
                    use_profiler=use_interaction_profiler,
                    receptor_guess_bonds=receptor_guess_bonds,
                    interaction_receptor_pdb_by_id=interaction_receptor_pdb_by_id,
                    interaction_ultra_safe=interaction_ultra_safe,
                    interaction_reference_poses=interaction_reference_poses,
                )
            except Exception as error:
                from types import SimpleNamespace
                from prodock.database.serialization import make_pose_key
                from prodock.dock.runtime import atomic_json
                import traceback

                failed_ids = [
                    make_pose_key(str(row.receptor_id), str(row.ligand_id), str(row.engine), int(row.pose_rank))
                    for row in pose_df.itertuples(index=False)
                ]
                failure = {
                    "stage": "interaction_analysis",
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "batch_pose_ids": failed_ids,
                    "traceback": traceback.format_exc(),
                }
                atomic_json(self.project_dir / "profiling-failure.json", failure)
                if save_to_database:
                    failed_result = SimpleNamespace(
                        settings={"profiling_failure": failure}, errors=[failure], summary_dict=lambda **kwargs: {}
                    )
                    failed_frame, failed_events, failed_settings = prepare_interaction_storage(
                        pose_df, failed_result, enabled=True, replace_interactions=replace_interactions
                    )
                    try:
                        self.save_database(
                            df=failed_frame,
                            interactions_by_pose=failed_events,
                            analysis_settings=failed_settings,
                            db_name=db_name,
                            replace=replace,
                            replace_interactions=replace_interactions,
                        )
                    except Exception as storage_error:
                        error.add_note(f"Could not persist docked poses after profiling failure: {storage_error}")
                raise

            merged_df = interaction_result.merged_df
            interaction_df = interaction_result.interaction_df
            summary_df = interaction_result.summary_df
            compact_interactions = interaction_result.summary_dict(kind="compact")

            self.logger.info(
                "Interaction stage complete | merged_rows=%d | interaction_rows=%s | summary_rows=%s",
                len(merged_df),
                None if interaction_df is None else len(interaction_df),
                None if summary_df is None else len(summary_df),
            )
        else:
            self.logger.info("Interaction extraction skipped")
            receptor_pdb_by_id = self._build_receptor_pdb_map(receptor_specs, required=False)

        merged_df, database_interactions, analysis_settings = prepare_interaction_storage(
            merged_df,
            interaction_result,
            enabled=extract_interaction and include_interaction_events,
            replace_interactions=replace_interactions,
        )
        db_path: Optional[Path] = None
        if save_to_database:
            db_path = self.save_database(
                df=merged_df,
                interactions_by_pose=database_interactions,
                analysis_settings=analysis_settings,
                db_name=db_name,
                replace=replace,
                replace_interactions=replace_interactions,
            )
        else:
            self.logger.info("Database writing skipped")

        result = ProDockResult(
            project_dir=self.project_dir,
            ligand_dir=final_ligand_dir,
            campaign_json=campaign_json,
            receptors=list(receptor_specs),
            receptor_pdb_by_id=receptor_pdb_by_id,
            campaign=campaign,
            docking_results=docking_results,
            pose_df=pose_df,
            interaction_result=interaction_result,
            merged_df=merged_df,
            interaction_df=interaction_df,
            summary_df=summary_df,
            compact_interactions=compact_interactions,
            db_path=db_path,
        )

        self.logger.info(
            "ProDock pipeline run complete | project_dir=%s | campaign_json=%s | "
            "pose_rows=%d | merged_rows=%d | db_path=%s",
            result.project_dir,
            result.campaign_json,
            len(result.pose_df),
            len(result.merged_df),
            result.db_path,
        )
        return result


def prodock(
    project_dir: PathLike,
    *,
    receptors: Optional[List[Dict[str, Any]]] = None,
    prepared_receptors: Optional[List[Dict[str, Any]]] = None,
    ligands: Optional[List[Dict[str, str]]] = None,
    ligand_dir: Optional[PathLike] = None,
    engines: Optional[Sequence[str]] = None,
    run_namespace: Optional[str] = None,
    reuse_cache_dir: Optional[PathLike] = None,
    vina_reuse_maps: bool = False,
    ligand_workers: int = 1,
    ligand_states: Optional[Dict[str, Any]] = None,
    docking_execution: Optional[Dict[str, Any]] = None,
    ligand_publication_policy: str = "auto",
    ligand_embedding_workers: int = 1,
    pipeline_streaming: bool = UNSET,
    execution_mode: str = UNSET,
    docking_output_format: str = "pdbqt",
    engine_options: Optional[Dict[str, Dict[str, Any]]] = None,
    engine_executables: Optional[Dict[str, PathLike]] = None,
    cpu: int = 4,
    seed: int = 42,
    exhaustiveness: int = 8,
    n_poses: int = 10,
    n_jobs: Optional[int] = None,
    progress: bool = True,
    receptor_use_meeko: bool = False,
    ligand_output_format: str = "pdbqt",
    ligand_backend: str = "meeko",
    box_algorithm: Optional[str] = None,
    box_pad: float = 4.0,
    box_scale: Optional[float] = None,
    box_isotropic: bool = True,
    campaign_name: str = "campaign.json",
    crawl_backend: str = "auto",
    extract_interaction: bool = False,
    interaction_batch_size: int = 1,
    interaction_progress: bool = False,
    interaction_n_jobs: int = 1,
    include_fingerprint_columns: bool = True,
    include_interaction_events: bool = True,
    include_bitvectors: bool = False,
    include_countvectors: bool = False,
    fail_fast: bool = True,
    use_interaction_profiler: bool = False,
    receptor_guess_bonds: bool = False,
    interaction_receptor_pdb_by_id: Optional[Dict[str, PathLike]] = None,
    interaction_ultra_safe: bool = True,
    interaction_reference_poses: Optional[pd.DataFrame] = None,
    save_to_database: bool = True,
    db_name: PathLike = "prodock.db",
    replace: bool = True,
    replace_interactions: bool = True,
    log_file: str = "prodock.log",
    log_level: Union[str, int] = "INFO",
    log_colored: bool = True,
    log_json: bool = False,
) -> ProDockResult:
    """
    Functional wrapper around :class:`ProDockPipeline`.

    This is the main convenience entry point for running a complete ProDock
    workflow in one call.

    :param project_dir:
        Root project directory.
    :type project_dir: PathLike
    :param receptors:
        Raw receptor records.
    :type receptors: Optional[List[Dict[str, Any]]]
    :param prepared_receptors:
        Already prepared receptor records.
    :type prepared_receptors: Optional[List[Dict[str, Any]]]
    :param ligands:
        Ligand SMILES records.
    :type ligands: Optional[List[Dict[str, str]]]
    :param ligand_dir:
        Existing ligand directory.
    :type ligand_dir: Optional[PathLike]
    :param engines:
        Docking engines to include. Default is ``["smina", "qvina"]``.
    :type engines: Optional[Sequence[str]]
    :param cpu:
        CPU value stored in the campaign.
    :type cpu: int
    :param seed:
        Random seed stored in the campaign.
    :type seed: int
    :param exhaustiveness:
        Exhaustiveness stored in the campaign.
    :type exhaustiveness: int
    :param n_poses:
        Number of poses stored in the campaign.
    :type n_poses: int
    :param n_jobs:
        Parallel jobs used by :class:`BatchDock`.
    :type n_jobs: Optional[int]
    :param progress:
        Whether to enable docking progress reporting.
    :type progress: bool
    :param receptor_use_meeko:
        Whether receptor preparation uses Meeko.
    :type receptor_use_meeko: bool
    :param ligand_output_format:
        Final ligand output format.
    :type ligand_output_format: str
    :param ligand_backend:
        Ligand conversion backend.
    :type ligand_backend: str
    :param box_algorithm:
        Ligand-derived box algorithm. ``None`` selects ``"pad"`` unless
        ``box_scale`` is supplied explicitly.
    :type box_algorithm: Optional[str]
    :param box_pad:
        Symmetric padding in Angstrom used by the ``"pad"`` algorithm.
    :type box_pad: float
    :param box_scale:
        Scale factor used by the ``"scale"`` algorithm. Supplying this without
        ``box_algorithm`` preserves legacy scale behavior.
    :type box_scale: Optional[float]
    :param box_isotropic:
        Whether ligand-derived boxes are isotropic.
    :type box_isotropic: bool
    :param campaign_name:
        Output campaign JSON file name.
    :type campaign_name: str
    :param crawl_backend:
        Pose crawler backend.
    :type crawl_backend: str
    :param extract_interaction:
        Whether to run interaction extraction.
    :type extract_interaction: bool
    :param interaction_batch_size:
        Interaction extraction batch size.
    :type interaction_batch_size: int
    :param interaction_progress:
        Whether to show interaction extraction progress.
    :type interaction_progress: bool
    :param interaction_n_jobs:
        Parallel jobs for interaction extraction.
    :type interaction_n_jobs: int
    :param include_fingerprint_columns:
        Whether to include fingerprint columns.
    :type include_fingerprint_columns: bool
    :param include_interaction_events:
        Whether to include long-form interaction events.
    :type include_interaction_events: bool
    :param include_bitvectors:
        Whether to include bitvectors.
    :type include_bitvectors: bool
    :param include_countvectors:
        Whether to include countvectors.
    :type include_countvectors: bool
    :param fail_fast:
        Whether interaction extraction fails immediately on errors.
    :type fail_fast: bool
    :param use_interaction_profiler:
        Whether to use :class:`InteractionProfiler`.
    :type use_interaction_profiler: bool
    :param receptor_guess_bonds:
        Whether ProLIF should guess receptor bonds during interaction
        extraction. Disabled by default because enabling it can segfault on
        some receptor topologies; when disabled, MDAnalysis still infers bonds
        through its RDKit converter.
    :type receptor_guess_bonds: bool
    :param save_to_database:
        Whether to write results into the SQLite database.
    :type save_to_database: bool
    :param db_name:
        Database filename or relative path under ``project_dir``.
    :type db_name: PathLike
    :param replace:
        Whether to replace existing pose rows in the database.
    :type replace: bool
    :param replace_interactions:
        Whether to replace existing interaction rows in the database.
    :type replace_interactions: bool

    :returns:
        Structured pipeline result.
    :rtype: ProDockResult

    Example
    -------
    .. code-block:: python

        from prodock import prodock

        PROJECT = "Data/testcase/Multi"

        RECEPTORS = [
            {
                "pdb_id": "4WKQ",
                "receptor_name": "EGFR_4WKQ",
                "ligand_code": "IRE",
                "chains": ["A"],
                "cofactors": [],
            },
        ]

        LIGANDS = [
            {
                "id": "erlotinib",
                "smiles": "COCCOc1cc2c(ncnc2cc1OCCOC)Nc1cccc(c1)C#C",
            },
            {
                "id": "gefitinib",
                "smiles": "COc1cc2ncnc(c2cc1OCCCN1CCOCC1)Nc1ccc(c(c1)Cl)F",
            },
        ]

        result = prodock(
            PROJECT,
            receptors=RECEPTORS,
            ligands=LIGANDS,
            engines=["smina"],
            extract_interaction=True,
            db_name="prodock.db",
        )

        print(result.campaign_json)
        print(result.db_path)
        print(result.receptor_pdb_by_id)

    Example
    -------
    .. code-block:: python

        from prodock import prodock

        PROJECT = "Data/testcase/Multi"

        result = prodock(
            PROJECT,
            prepared_receptors=[
                {
                    "receptor_id": "4WKQ",
                    "receptor_pdbqt": "Data/testcase/Multi/4WKQ/filtered_protein/4WKQ.pdbqt",
                    "center": (2.865, 193.257, 21.367),
                    "size": (27.091, 27.091, 27.091),
                }
            ],
            ligand_dir="Data/testcase/Multi/ligands",
            extract_interaction=True,
            db_name="prodock.db",
        )

        print(result.summary_df.head())
    """
    logger.info(
        "prodock() called | project_dir=%s | extract_interaction=%s | save_to_database=%s | engines=%s",
        project_dir,
        extract_interaction,
        save_to_database,
        engines,
    )

    pipeline = ProDockPipeline(
        project_dir=project_dir,
        run_namespace=run_namespace,
        reuse_cache_dir=reuse_cache_dir,
        vina_reuse_maps=vina_reuse_maps,
        ligand_workers=ligand_workers,
        ligand_states=ligand_states,
        docking_execution=docking_execution,
        ligand_publication_policy=ligand_publication_policy,
        ligand_embedding_workers=ligand_embedding_workers,
        pipeline_streaming=pipeline_streaming,
        execution_mode=execution_mode,
        docking_output_format=docking_output_format,
        engine_options=engine_options,
        engine_executables=engine_executables,
        engines=engines,
        cpu=cpu,
        seed=seed,
        exhaustiveness=exhaustiveness,
        n_poses=n_poses,
        n_jobs=n_jobs,
        progress=progress,
        receptor_use_meeko=receptor_use_meeko,
        ligand_output_format=ligand_output_format,
        ligand_backend=ligand_backend,
        box_algorithm=box_algorithm,
        box_pad=box_pad,
        box_scale=box_scale,
        box_isotropic=box_isotropic,
        campaign_name=campaign_name,
        log_file=log_file,
        log_level=log_level,
        log_colored=log_colored,
        log_json=log_json,
    )

    result = pipeline.run(
        receptors=receptors,
        prepared_receptors=prepared_receptors,
        ligands=ligands,
        ligand_dir=ligand_dir,
        campaign_name=campaign_name,
        crawl_backend=crawl_backend,
        extract_interaction=extract_interaction,
        interaction_batch_size=interaction_batch_size,
        interaction_progress=interaction_progress,
        interaction_n_jobs=interaction_n_jobs,
        include_fingerprint_columns=include_fingerprint_columns,
        include_interaction_events=include_interaction_events,
        include_bitvectors=include_bitvectors,
        include_countvectors=include_countvectors,
        fail_fast=fail_fast,
        use_interaction_profiler=use_interaction_profiler,
        receptor_guess_bonds=receptor_guess_bonds,
        interaction_receptor_pdb_by_id=interaction_receptor_pdb_by_id,
        interaction_ultra_safe=interaction_ultra_safe,
        interaction_reference_poses=interaction_reference_poses,
        save_to_database=save_to_database,
        db_name=db_name,
        replace=replace,
        replace_interactions=replace_interactions,
    )

    logger.info(
        "prodock() complete | campaign_json=%s | db_path=%s | pose_rows=%d",
        result.campaign_json,
        result.db_path,
        len(result.pose_df),
    )
    return result


run_prodock = prodock
