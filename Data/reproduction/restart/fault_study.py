"""Real-process fault harness. Fault conditions synchronized on durable events."""

from pathlib import Path
import os
import signal
import subprocess
import sys
import time
from recovery_runner import ROOT, live_process, parse_output, read, reusable, save, sha, stamp
import numpy as np
from rdkit import Chem


def status(phase, **kw):
    save(ROOT / "status.json", dict(phase=phase, at=stamp(), **kw))
    print(phase, kw, flush=True)


def active_engines(folder):
    return [
        (p, read(p))
        for p in Path(folder).glob("tasks/*/attempt_*/engine_started.json")
        if live_process(read(p) or {})
    ]


def spawn(folder, hook_name=None, resume=False):
    cmd = [sys.executable, str(Path(__file__).with_name("recovery_runner.py")), "--namespace", str(folder)]
    if hook_name:
        cmd += ["--fault-hook", hook_name]
    if resume:
        cmd += ["--resume"]
    log = (folder.parent / (folder.name + ("_resume" if resume else "") + ".log")).open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    log.close()
    return proc


def wait_terminal(proc, timeout=900):
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def inject(proc, folder, scenario):
    deadline = time.monotonic() + 300
    while proc.poll() is None and time.monotonic() < deadline:
        if scenario in ["sigterm_active", "kill_engine"]:
            engines = active_engines(folder)
            if engines:
                path, record = engines[0]
                target = proc.pid if scenario == "sigterm_active" else record["pid"]
                sig = signal.SIGTERM if scenario == "sigterm_active" else signal.SIGKILL
                event = dict(
                    scenario=scenario,
                    target_pid=target,
                    signal=int(sig),
                    engine_record=str(path),
                    engine_alive_before=True,
                    at=stamp(),
                )
                # Confirm matching process birth immediately before targeting the engine.
                if scenario == "kill_engine" and not live_process(record):
                    continue
                os.kill(target, sig)
                save(folder / "injected_fault.json", event)
                return event
        else:
            marker = read(folder / "fault_ready.json")
            if marker:
                assert marker["hook"] == (
                    "before_completion" if scenario == "kill_before_commit" else "after_completion"
                )
                event = dict(
                    scenario=scenario,
                    target_pid=proc.pid,
                    signal=int(signal.SIGKILL),
                    marker=marker,
                    at=stamp(),
                )
                os.kill(proc.pid, signal.SIGKILL)
                save(folder / "injected_fault.json", event)
                return event
        time.sleep(0.1)
    raise RuntimeError("Fault window not exercised: " + scenario)


def inventory(folder):
    tasks = {}
    engines = []
    for td in sorted((folder / "tasks").iterdir()):
        attempts = []
        for a in sorted(td.glob("attempt_*")):
            started = read(a / "engine_started.json")
            result = read(a / "engine_result.json")
            attempts.append(
                dict(
                    attempt=a.name,
                    started=started,
                    result_success=result.get("success") if result else None,
                    result_error=result.get("error") if result else None,
                )
            )
            if started:
                engines.append(started)
        tasks[td.name] = dict(attempts=attempts, complete=read(td / "complete.json"))
    return dict(
        tasks=tasks, engine_launches=len(engines), live_engines=[e["pid"] for e in engines if live_process(e)]
    )


def compare(reference, folder, manifest):
    outcomes = []
    for task in manifest["tasks"]:
        id = task["job_id"]
        a = read(reference / "tasks" / id / "complete.json")
        b = read(folder / "tasks" / id / "complete.json")
        assert a and b and reusable(folder / "tasks" / id, task), id
        assert sha(a["output"]) == a["output_sha256"] and sha(b["output"]) == b["output_sha256"]
        fa = parse_output(a["output"], task).sort_values("pose_rank")
        fb = parse_output(b["output"], task).sort_values("pose_rank")
        assert list(fa.pose_rank) == list(fb.pose_rank)
        score = float(np.abs(fa.affinity.to_numpy(float) - fb.affinity.to_numpy(float)).max())
        delta = 0
        for ma, mb in zip(fa.mol, fb.mol):
            assert Chem.MolToSmiles(ma) == Chem.MolToSmiles(mb)
            delta = max(
                delta,
                float(np.abs(ma.GetConformer().GetPositions() - mb.GetConformer().GetPositions()).max()),
            )
        outcomes.append(
            dict(
                task_id=id,
                poses=len(fa),
                score_max_difference=score,
                coordinate_max_difference_A=delta,
                within_declared_tolerance=score <= 0.001 and delta <= 0.002,
                exact_output_hash=a["output_sha256"] == b["output_sha256"],
            )
        )
    return outcomes


def main():
    manifest = read(ROOT / "frozen_manifest.json")
    runroot = ROOT / "scenarios"
    runroot.mkdir(exist_ok=False)
    baseline = runroot / "baseline"
    status("baseline", status="running")
    proc = spawn(baseline)
    code = wait_terminal(proc)
    assert code == 0, ("baseline failed", code)
    reports = []
    baseline_inventory = inventory(baseline)
    assert baseline_inventory["engine_launches"] == 8
    save(ROOT / "baseline_inventory.json", baseline_inventory)
    for scenario, hook_name in [
        ("sigterm_active", None),
        ("kill_before_commit", "before_completion"),
        ("kill_engine", None),
        ("kill_after_commit", "after_completion"),
    ]:
        folder = runroot / scenario
        status(scenario, status="running")
        proc = spawn(folder, hook_name)
        fault = inject(proc, folder, scenario)
        first_code = wait_terminal(proc)
        before = inventory(folder)
        verified = {k: v["complete"] for k, v in before["tasks"].items() if v["complete"]}
        proc = spawn(folder, resume=True)
        resume_code = wait_terminal(proc)
        assert resume_code == 0, (scenario, "resume failed", resume_code)
        after = inventory(folder)
        assert not after["live_engines"]
        assert len(after["tasks"]) == 8
        for id, record in verified.items():
            assert record == after["tasks"][id]["complete"]
            assert len(after["tasks"][id]["attempts"]) == len(before["tasks"][id]["attempts"])
        comparison = compare(baseline, folder, manifest)
        record = dict(
            scenario=scenario,
            fault=fault,
            initial_exit_code=first_code,
            resume_exit_code=resume_code,
            engine_launches=after["engine_launches"],
            verified_before_resume=len(verified),
            reused_on_resume=read(folder / "invocation_result.json")["reused"],
            retried_tasks=sum(len(x["attempts"]) == 2 for x in after["tasks"].values()),
            verified_after_resume=sum(bool(x["complete"]) for x in after["tasks"].values()),
            live_engines_after_resume=after["live_engines"],
            comparison=comparison,
            all_numerical_comparisons_pass=all(x["within_declared_tolerance"] for x in comparison),
        )
        reports.append(record)
        save(ROOT / "fault_injection_report.json", reports)
        save(folder / "final_inventory.json", after)
    budget = read(ROOT / "launch_budget.json")
    actual = baseline_inventory["engine_launches"] + sum(r["engine_launches"] for r in reports)
    assert actual == len(budget["reservations"]) <= 72
    save(
        ROOT / "engine_summary.json",
        dict(
            status="completed",
            actual_launches=actual,
            reservations=len(budget["reservations"]),
            scenarios=reports,
            baseline_tasks=8,
            baseline_input_scope="Small fixed ligand set; receptor quality failures retained.",
        ),
    )
    status("docking_faults_completed", status="running", launches=actual)
    status("completed", status="completed", actual_engine_launches=actual)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        status("failed", status="failed", error=repr(e))
        raise
