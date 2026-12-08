"""Run one independent measurement with the study's raw data or summarize the archived timings."""

import argparse
from collections import defaultdict
import csv
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def summarize():
    tables = [
        ("S15/all-postdocking.csv", ["Compounds", "Workers"], ["Wall (s)", "CPU (s)", "RSS (GiB)"]),
        (
            "S16/all-inspection-application1000.csv",
            ["Implementation"],
            ["1 seq.", "5 seq.", "20 seq.", "Total"],
        ),
        ("S16/all-inspection-assay48.csv", ["Implementation"], ["1 seq.", "5 seq.", "20 seq.", "Total"]),
    ]
    with ZipFile(HERE / "data/si_tables.zip") as z:
        for name, group, columns in tables:
            groups = defaultdict(list)
            for r in csv.DictReader(io.StringIO(z.read(name).decode())):
                groups[tuple(r[k] for k in group)].append(r)
            for keys, rows in groups.items():
                print(
                    name,
                    *keys,
                    "replicates",
                    len(rows),
                    {k: statistics.median(float(r[k].replace(",", "")) for r in rows) for k in columns},
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["summary", "profile", "load", "inspect", "compare"])
    p.add_argument(
        "--archives", type=Path, help="Root containing extracted egfr, egfr48 and inspection folders"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--compounds", type=int, default=50)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dataset", choices=["application1000", "assay48"], default="assay48")
    p.add_argument(
        "--method",
        choices=["prodock", "cached_reference", "raw_rereader", "easydock_adapter", "dockm8_adapter"],
        default="prodock",
    )
    args = p.parse_args()
    if args.study == "summary":
        summarize()
        return
    if not args.archives or not args.out or not 1 <= args.compounds <= 1000 or args.workers < 1:
        p.error("Supply --archives and a fresh --out with 1–1000 compounds and positive worker count")
    assets, output = args.archives.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "PRODOCK_REVIEW_DATA": str(assets),
        "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
    }
    path = output / "spec.json"
    ids = json.loads((HERE / "data/storage-order.json").read_text())
    spec = {
        "output": str(output / "run"),
        "compound_ids": ids[: args.compounds],
        "workers": args.workers,
        "source_database": str(assets / "egfr/application.sqlite"),
        "workload": args.dataset,
        "implementation": args.method,
        "oracle": str(output / "oracle"),
    }
    path.write_text(json.dumps(spec, indent=2))
    folder = HERE / "performance"
    if args.study == "compare":
        if args.method not in {"prodock", "easydock_adapter", "dockm8_adapter"}:
            p.error("compare accepts prodock, easydock_adapter or dockm8_adapter")
        subprocess.run(
            [sys.executable, str(folder / "comparison.py"), args.dataset, args.method, output],
            env=env,
            check=True,
        )
        return
    if args.study == "inspect":
        subprocess.run(
            [sys.executable, str(folder / "oracle.py"), args.dataset, spec["oracle"]], check=True, env=env
        )
    env["PRODOCK_SESSION_ORIGIN_MONOTONIC"] = str(time.monotonic())
    script = {"inspect": "inspection_worker", "load": "scaling_worker_v4", "profile": "profile"}[args.study]
    subprocess.run([sys.executable, str(folder / (script + ".py")), path], check=True, env=env)


if __name__ == "__main__":
    main()
