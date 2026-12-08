"""One fresh W1 session; all cost checkpoints include setup and verification."""

from pathlib import Path
import os
import sys
import time
from common import canon, digest, filesizes, read, write
import gc


def main():
    start = float(os.environ["PRODOCK_SESSION_ORIGIN_MONOTONIC"])
    startup_seconds = time.monotonic() - start
    assert startup_seconds >= 0
    spec = read(sys.argv[1])
    out = Path(spec["output"])
    out.mkdir()
    oracle = Path(spec["oracle"])
    expected = read(oracle / "report.json")
    payload_hashes = read(oracle / "payload_hashes.json")
    from workload import Reference, export_row
    from public_store import Store

    methods = spec["implementation"]
    clock = time.monotonic()
    setup_seconds = 0.0
    verify_seconds = 0.0
    query_seconds = 0.0
    export_seconds = 0.0
    rows = []
    checkpoints = {}
    obj = None
    storage = {}
    if methods == "prodock":
        obj = Store(spec["workload"], out / "store.db")
    elif methods == "cached_reference":
        obj = Reference(spec["workload"])
    elif methods != "raw_rereader":
        raise ValueError(methods)
    setup_seconds = time.monotonic() - clock
    if obj is not None:
        clock = time.monotonic()
        if methods == "prodock":
            obj.verify_all(payload_hashes)
        else:
            assert {pid: digest(export_row(r)) for pid, r in obj.rows.items()} == payload_hashes
        verify_seconds += time.monotonic() - clock
    for sequence in range(1, 21):
        timings = []
        for name in ["T1", "T2", "T3", "T4", "T5"]:
            t = time.monotonic()
            inside_verification = 0.0
            if methods == "raw_rereader":
                reference = Reference(spec["workload"])
                if sequence == 1 and name == "T1":
                    v = time.monotonic()
                    assert {pid: digest(export_row(r)) for pid, r in reference.rows.items()} == payload_hashes
                    inside_verification = time.monotonic() - v
                    verify_seconds += inside_verification
                answer = reference.query(name)
                del reference
                gc.collect()
            else:
                answer = obj.query(name)
            qtime = time.monotonic() - t - inside_verification
            query_seconds += qtime
            t = time.monotonic()
            assert digest(answer) == expected["task_hashes"][name], (
                methods,
                sequence,
                name,
                "oracle disagreement",
            )
            vtime = time.monotonic() - t
            verify_seconds += vtime
            t = time.monotonic()
            target = out / (name + ".json")
            target.write_text(canon(answer) + "\n")
            etime = time.monotonic() - t
            export_seconds += etime
            t = time.monotonic()
            assert digest(read(target)) == expected["task_hashes"][name]
            verify_seconds += time.monotonic() - t
            timings.append({
                "task": name,
                "query_seconds": qtime,
                "export_seconds": etime,
                "answer_sha256": expected["task_hashes"][name],
                "exact": True,
            })
        rows.append({"sequence": sequence, "tasks": timings, "elapsed_seconds": time.monotonic() - start})
        if sequence in [1, 5, 20]:
            checkpoints[str(sequence)] = {
                "cumulative_seconds": time.monotonic() - start,
                "setup_seconds": setup_seconds,
                "query_seconds": query_seconds,
                "export_seconds": export_seconds,
                "verification_seconds": verify_seconds,
            }
        write(
            out / "status.json",
            {"sequence": sequence, "implementation": methods, "workload": spec["workload"]},
        )
    if methods == "prodock":
        storage["open"] = filesizes(out / "store.db")
        storage["maximum_observed_open_bytes"] = obj.max_open
        ingest_stages = obj.times
        obj.close()
        storage["closed"] = filesizes(out / "store.db")
        from prodock.database.pose_db import PoseDatabase

        obj.db = PoseDatabase(out / "store.db", create=False)
        assert digest(obj.query("T5")) == expected["task_hashes"]["T5"]
        obj.close()
    else:
        ingest_stages = None
    write(
        out / "report.json",
        {
            "passed": True,
            "implementation": methods,
            "workload": spec["workload"],
            "checkpoints": checkpoints,
            "worker_total_seconds": time.monotonic() - start,
            "startup_seconds": startup_seconds,
            "checkpoint_clock": (
                "parent monotonic origin before launch; includes interpreter startup and imports"
            ),
            "setup_seconds": setup_seconds,
            "query_seconds": query_seconds,
            "export_seconds": export_seconds,
            "verification_seconds": verify_seconds,
            "public_ingest_stages": ingest_stages,
            "all_task_answers_exact": True,
            "full_payload_verification_passed": True,
            "poses": expected["poses"],
            "events": expected["events"],
            "storage": storage,
            "sequences": rows,
            "engine_launches": 0,
            "limitations": [
                (
                    "Reusable reference is memory resident; its input file footprint and sampled RSS are"
                    " reported separately."
                ),
                "Raw rereader deliberately reopens records per task and is only contextual.",
                "Shared precomputed events are equally available; no per-session re-profiling.",
                "No analyst-time or code-development-effort measurement.",
                (
                    "Public APIs plus disclosed context/pocket analysis tables; not all workflow logic is"
                    " native ProDock."
                ),
            ],
        },
    )


if __name__ == "__main__":
    main()
