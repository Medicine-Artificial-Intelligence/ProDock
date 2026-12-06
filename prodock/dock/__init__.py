from .registry import available, factory, register, register_many
from .single import SingleDock, SingleResult
from .batch import BatchDock, DockResult, DockTask, MatrixDock
from .config import (
    BatchConfig,
    Box,
    CampaignConfig,
    DockRow,
    LigandSpec,
    LigandTask,
    ReceptorSpec,
    SingleConfig,
    SoftwareSpec,
)
from .vina import VinaEngine
from .smina import SminaEngine
from .gnina import GninaEngine
from .qvina import QVinaEngine
from .qvina_w import QVinaWEngine
from .unidock import UniDockEngine
from .vina_gpu import VinaGPUEngine

register_many(
    [
        ("vina", lambda: VinaEngine()),
        ("smina", lambda: SminaEngine()),
        ("gnina", lambda: GninaEngine()),
        ("gnina-1.3.3", lambda: GninaEngine(preset="default")),
        ("gnina-1.3.3-fast", lambda: GninaEngine(preset="fast")),
        ("gnina-1.3.3-default1.0", lambda: GninaEngine(preset="default1.0")),
        ("unidock", lambda: UniDockEngine()),
        ("vina-gpu", lambda: VinaGPUEngine()),
        ("qvina", lambda: QVinaEngine()),
        ("qvina-w", lambda: QVinaWEngine()),
    ]
)

__all__ = [
    "available",
    "register",
    "register_many",
    "factory",
    "SingleDock",
    "SingleResult",
    "BatchDock",
    "MatrixDock",
    "DockTask",
    "DockResult",
    "VinaEngine",
    "SminaEngine",
    "GninaEngine",
    "UniDockEngine",
    "VinaGPUEngine",
    "QVinaEngine",
    "QVinaWEngine",
    "Box",
    "SingleConfig",
    "BatchConfig",
    "CampaignConfig",
    "DockRow",
    "LigandSpec",
    "LigandTask",
    "SoftwareSpec",
    "ReceptorSpec",
]
