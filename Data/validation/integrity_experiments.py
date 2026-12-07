"""Run the chemical round-trip and failure-injection fixtures from the source checkout."""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / "Test/database/integrity_cases.py"), run_name="__main__")
