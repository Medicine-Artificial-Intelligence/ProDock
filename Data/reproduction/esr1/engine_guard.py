#!/usr/bin/env python3
"""Common CPU GNINA boundary: validate argv, retain payloads, enforce timeout.

This executable is supplied through each platform's supported executable option.
It does not prepare molecules or modify their contents. Added explicit flags
make the common CPU-only empirical scoring policy independent of defaults.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    spec = json.loads(Path(os.environ["ESR_ENGINE_CONFIG"]).read_text())
    binary = spec["binary"]
    # Binary hashing belongs in the frozen-run preflight, not thousands of calls.
    args = sys.argv[1:]
    if args in (["--version"], ["--help"]):
        return subprocess.call([binary] + args)

    def value(flag):
        assert args.count(flag) == 1, f"Expected exactly one {flag}"
        return args[args.index(flag) + 1]

    for flag, expected in {
        "--seed": "1",
        "--cpu": "1",
        "--exhaustiveness": "16",
        "--num_modes": "20",
        "--cnn_scoring": "none",
    }.items():
        assert value(flag) == expected, (flag, value(flag), expected)
    assert Path(value("--receptor")).resolve() == Path(spec["receptor"]).resolve()
    assert not set(args) & {"--gpu_docking", "--minimize", "--score_only", "--local_only", "--autobox_ligand"}
    if "--config" in args:
        grid = {
            k.strip(): float(v)
            for line in Path(value("--config")).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
            for k, v in [line.split("=")]
        }
    else:
        grid = {
            f"{kind}_{axis}": float(value(f"--{kind}_{axis}"))
            for kind in ("center", "size")
            for axis in "xyz"
        }
    for kind in ("center", "size"):
        for axis, expected in zip("xyz", spec["box"][kind]):
            assert abs(grid[f"{kind}_{axis}"] - expected) < 1e-8
    explicit = []
    if "--scoring" in args:
        assert value("--scoring") == "vina"
    else:
        explicit += ["--scoring", "vina"]
    if "--addH" in args:
        assert value("--addH").lower() == "true"
    else:
        explicit += ["--addH", "true"]
    if "--no_gpu" not in args:
        explicit += ["--no_gpu"]
    folder = Path(os.environ["ESR_ENGINE_EVENTS"]) / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    source, target = Path(value("--ligand")), Path(value("--out"))
    preserved_input = folder / ("input" + source.suffix)
    shutil.copy2(source, preserved_input)
    receipt = {
        "incoming_argv": args,
        "explicit_common_flags": explicit,
        "effective_argv": [binary] + args + explicit,
        "input": str(source),
        "input_sha256": sha(preserved_input),
        "preserved_input": str(preserved_input),
        "output": str(target),
        "start_ns": time.time_ns(),
        "status": "running",
        "timeout_seconds": spec["timeout_seconds"],
    }

    def save():
        temporary = folder / "receipt.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(folder / "receipt.json")

    save()
    proc = None
    interrupted = False

    def cancelled(signum, frame):
        nonlocal interrupted
        interrupted = True
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)

    signal.signal(signal.SIGTERM, cancelled)
    signal.signal(signal.SIGINT, cancelled)
    with (folder / "stdout.log").open("wb") as out, (folder / "stderr.log").open("wb") as err:
        proc = subprocess.Popen(receipt["effective_argv"], stdout=out, stderr=err, start_new_session=True)
        try:
            code = proc.wait(timeout=spec["timeout_seconds"])
            receipt["status"] = "cancelled" if interrupted else "completed" if code == 0 else "engine_failed"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = 124
            receipt["status"] = "timeout"
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    if target.is_file():
        preserved_output = folder / ("output" + target.suffix)
        shutil.copy2(target, preserved_output)
        receipt.update(preserved_output=str(preserved_output), output_sha256=sha(preserved_output))
    receipt.update(exit_code=code, end_ns=time.time_ns(), leader_reaped=True)
    save()
    # Preserve native logging behavior after keeping the authoritative streams.
    sys.stdout.write((folder / "stdout.log").read_text(errors="replace"))
    sys.stderr.write((folder / "stderr.log").read_text(errors="replace"))
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
