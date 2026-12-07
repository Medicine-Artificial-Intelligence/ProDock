"""Text-only Vina stand-in for process cancellation and resume tests."""

import json
import os
from pathlib import Path
import time

from prodock.dock.vina import VinaEngine


def stamp(pid):
    """Read identity only; never signal a potentially reused numeric PID."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


class TextVina:
    def __init__(self, **settings):
        self.settings = settings
        self.maps = 0

    def set_receptor(self, path):
        self.receptor = Path(path).read_text()

    def compute_vina_maps(self, **settings):
        self.maps += 1
        self.box = settings

    def set_ligand_from_file(self, path):
        self.ligand = json.loads(Path(path).read_text())

    def dock(self, **settings):
        if self.maps != 1:
            raise AssertionError("Fake engine maps must be constructed exactly once per cached context")
        self.search = settings
        record = {
            "token": self.ligand["token"],
            "pid": os.getpid(),
            "starttime": stamp(os.getpid()),
            "seed": self.settings["seed"],
            "cpu": self.settings["cpu"],
            "search": settings,
            "maps": self.maps,
        }
        # Exclusive per-input receipt detects any duplicate engine invocation.
        target = Path(self.ligand["invocation"])
        with target.open("x") as stream:
            stream.write(json.dumps(record) + "\n")
        if self.ligand.get("barrier"):
            barrier = Path(self.ligand["barrier"])
            (barrier / str(os.getpid())).touch(exist_ok=False)
            deadline = time.monotonic() + 12
            while len(list(barrier.iterdir())) < self.ligand["participants"]:
                if time.monotonic() > deadline:
                    raise TimeoutError("Synthetic pool did not start every declared worker")
                time.sleep(0.01)
        time.sleep(self.ligand["delay"])

    def write_poses(self, path, **settings):
        value = {
            "receptor": self.receptor,
            "token": self.ligand["token"],
            "seed": self.settings["seed"],
            "cpu": self.settings["cpu"],
            "search": self.search,
            "n_poses": settings["n_poses"],
        }
        Path(path).write_text("REMARK VINA RESULT: -7.0 0 0\n" + json.dumps(value, sort_keys=True) + "\n")


class TextVinaEngine(VinaEngine):
    def _import_vina(self):
        return TextVina
