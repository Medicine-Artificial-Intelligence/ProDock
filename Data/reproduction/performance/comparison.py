import collections
import sys
import time
from pathlib import Path
from workload import batches
from comparison_common import digest, holdout, make_oracle, read, write

import shutil

TASKS = ["missing", "geometry", "compare", "export", "changed_rule"]


def worker(workload, kind, output, oracle_dir):
    out = Path(output)
    out.mkdir()
    start = time.perf_counter()
    from comparison_adapters import ProDock, Adapted

    oracle = read(oracle_dir / (workload + "_oracle.json"))
    ctx = oracle["ctx"]
    verification = 0.0
    times = {}
    task_rows = []
    t = time.perf_counter()
    obj = ProDock(out, ctx) if kind == "prodock" else Adapted(out, ctx, kind)
    times["construction"] = time.perf_counter() - t
    pending = []
    initial_ids = set()
    for phase in ["initial", "full"]:
        t = time.perf_counter()
        read_s = 0.0
        write_s = 0.0
        n = 0
        ne = 0
        buffers = collections.defaultdict(list)
        it = iter(batches(workload)) if phase == "initial" else iter([pending])

        def flush(rec):
            nonlocal write_s, n, ne
            bb = buffers.pop(rec)
            st = time.perf_counter()
            obj.add(bb)
            write_s += time.perf_counter() - st
            n += len(bb)
            ne += sum(len(r["events"] or []) for r in bb)

        while True:
            st = time.perf_counter()
            try:
                bb = next(it)
            except StopIteration:
                break
            read_s += time.perf_counter() - st
            for r in bb:
                if phase == "initial" and holdout(r["ligand_id"]):
                    pending.append(r)
                    continue
                if phase == "initial":
                    initial_ids.add(r["pose_id"])
                rec = r["receptor_id"]
                buffers[rec].append(r)
                if len(buffers[rec]) >= 1024:
                    flush(rec)
        for rec in list(buffers):
            flush(rec)
        if phase == "full":
            pending = []
        times[phase + "_import"] = dict(
            total=time.perf_counter() - t, read_filter=read_s, prepare_write=write_s, poses=n, events=ne
        )
        for sequence in range(5):
            for task in TASKS:
                dest = out / f"{phase}_{sequence}_{task}"
                st = time.perf_counter()
                answer = obj.task(task, dest)
                elapsed = time.perf_counter() - st
                vt = time.perf_counter()
                if task == "export":
                    answer = obj.export_readback(answer)
                actual = digest(answer)
                expected = oracle["tasks"][phase][task]
                if actual != expected:
                    write(
                        out / "disagreement.json",
                        dict(phase=phase, task=task, actual=actual, expected=expected, answer=answer),
                    )
                    raise AssertionError((phase, task, "oracle disagreement"))
                verification += time.perf_counter() - vt
                task_rows.append(
                    dict(phase=phase, sequence=sequence, task=task, seconds=elapsed, sha256=actual)
                )
                if task == "export" and sequence != 0:
                    st = time.perf_counter()
                    shutil.rmtree(dest)
                    verification += time.perf_counter() - st
            write(out / "status.json", dict(phase=phase, sequence=sequence, verified_tasks=len(task_rows)))
        # Full unchanged-record check at both points also verifies append did not overwrite old evidence.
        vt = time.perf_counter()
        expected = oracle["hashes"]
        if phase == "initial":
            expected = {k: v for k, v in expected.items() if k in initial_ids}
        obj.verify(expected)
        verification += time.perf_counter() - vt
    vt = time.perf_counter()
    native = None
    if kind != "prodock":
        native = obj.native_verify(oracle)
    verification += time.perf_counter() - vt
    st = time.perf_counter()
    obj.close()
    times["close"] = time.perf_counter() - st
    # Closed/reopened verification uses original full scientific hashes.
    vt = time.perf_counter()
    if kind == "prodock":
        from prodock.database import PoseDatabase, PoseQuery

        obj.db = PoseDatabase(out / "prodock.db", create=False)
        obj.query = PoseQuery(connection=obj.db.connection)
    else:
        import sqlite3

        obj.con = sqlite3.connect(out / "analysis_cache.db")
    obj.verify(oracle["hashes"])
    if kind == "prodock":
        obj.db.close()
    else:
        obj.con.close()
    verification += time.perf_counter() - vt
    elapsed = time.perf_counter() - start
    footprints = {str(p.relative_to(out)): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    write(
        out / "report.json",
        dict(
            passed=True,
            workload=workload,
            kind=kind,
            times=times,
            tasks=task_rows,
            verification_seconds=verification,
            worker_seconds=elapsed,
            operational_seconds=elapsed - verification,
            native_validation=native,
            closed_files_bytes=footprints,
            engine_launches=0,
            scientific_records_exact=True,
            reopened_exact=True,
        ),
    )


if __name__ == "__main__":

    workload, kind, directory = sys.argv[1:]
    directory = Path(directory)
    make_oracle(workload, directory)
    worker(workload, kind, directory / "run", directory)
