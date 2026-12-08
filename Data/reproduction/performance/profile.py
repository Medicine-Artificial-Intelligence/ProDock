"""One fresh-process profiling arm; no docking, preparation or source mutation."""

from pathlib import Path
import sys
import json
import time
import resource
import hashlib
import collections


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(spec["output"])
    out.mkdir(exist_ok=False)
    from store_benchmark import read_only, frames_from_source, sha, source_namespace
    from store_benchmark import map_event
    from profile_store import clean, canonical, profile_states
    from isolated_profile import extract as extract_pose_table_interactions
    import pandas as pd

    source = read_only(spec["source_database"])
    marks = ",".join("?" for _ in spec["compound_ids"])
    ids = [
        r[0]
        for r in source.execute(
            f"SELECT pose_id FROM poses WHERE ligand_id IN ({marks}) ORDER BY pose_id", spec["compound_ids"]
        )
    ]
    frames = []
    for i in range(0, len(ids), 128):
        frames.extend(frames_from_source(source, ids[i : i + 128]))
    namespace, namespace_provenance = source_namespace(source)
    source.close()
    assert len(frames) == len(ids) > 0
    coords = {
        f["pose_id"]: hashlib.sha256(f["mol"].GetConformer().GetPositions().tobytes()).hexdigest()
        for f in frames
    }
    receptors = {k: str(Path(spec["source_database"]).parent / "receptors" / (k + ".pdb")) for k in namespace}
    before_self = resource.getrusage(resource.RUSAGE_SELF)
    before_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    clock = time.perf_counter()
    result = extract_pose_table_interactions(
        pd.DataFrame(frames),
        receptors,
        count=True,
        drop_empty=False,
        receptor_guess_bonds=False,
        n_jobs=spec["workers"],
        batch_size=64,
        pose_id_col="pose_id",
        progress=False,
        fail_fast=False,
        include_interaction_events=True,
        ultra_safe=False,
    )
    elapsed = time.perf_counter() - clock
    assert (
        result.settings["effective_n_jobs"] == spec["workers"]
        and result.settings["ultra_safe"] is False
        and result.batch_size == 64
    )
    namespace_clock = time.perf_counter()
    events = clean(result.interaction_dict())
    errors = clean(result.errors)
    states = profile_states(ids, events, set(result.summary_df.pose_id), errors)
    pose_receptors = {f["pose_id"]: f["receptor_id"] for f in frames}
    for pid, original_events in list(events.items()):
        if original_events is None:
            continue
        mapping = namespace[pose_receptors[pid]]
        inverse = {v: k for k, v in mapping.items()}
        normalized = [map_event(e, mapping) for e in original_events]
        assert [map_event(e, inverse) for e in normalized] == original_events
        events[pid] = normalized
    namespace_seconds = time.perf_counter() - namespace_clock
    after_self = resource.getrusage(resource.RUSAGE_SELF)
    after_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    for f in frames:
        assert (
            hashlib.sha256(f["mol"].GetConformer().GetPositions().tobytes()).hexdigest()
            == coords[f["pose_id"]]
        )
    (out / "events.json").write_text(json.dumps(events, sort_keys=True, allow_nan=False) + "\n")
    (out / "errors.json").write_text(json.dumps(errors, indent=2, allow_nan=False) + "\n")

    def payload_hash(es):
        if es is None:
            return hashlib.sha256(b"null").hexdigest()
        assert sorted(e["occurrence_index"] for e in es) == list(range(len(es)))
        values = sorted(canonical({k: v for k, v in e.items() if k != "occurrence_index"}) for e in es)
        return hashlib.sha256(canonical(values).encode()).hexdigest()

    signature = {
        "input_pose_ids": ids,
        "profile_states": states,
        "event_hashes": {pid: payload_hash(events[pid]) for pid in sorted(events)},
        "failed_pose_ids": sorted(pid for pid, state in states.items() if state != "measured"),
    }
    (out / "signature.json").write_text(json.dumps(signature, sort_keys=True) + "\n")
    report = {
        "execution_settings": result.settings,
        "workers": spec["workers"],
        "effective_workers": result.settings["effective_n_jobs"],
        "effective_batch_size": result.batch_size,
        "ultra_safe": result.settings["ultra_safe"],
        "intended_compounds": len(spec["compound_ids"]),
        "intended_tasks": 3 * len(spec["compound_ids"]),
        "valid_input_poses": len(ids),
        "profile_states": dict(collections.Counter(states.values())),
        "events": sum(len(es or []) for pid, es in events.items() if states[pid] == "measured"),
        "profile_seconds": elapsed + namespace_seconds,
        "raw_profile_seconds": elapsed,
        "author_namespace_seconds": namespace_seconds,
        "author_normalization_inverse_exact": True,
        "author_namespace_provenance": namespace_provenance,
        "cpu_user_seconds": (
            after_self.ru_utime - before_self.ru_utime + after_child.ru_utime - before_child.ru_utime
        ),
        "cpu_system_seconds": (
            after_self.ru_stime - before_self.ru_stime + after_child.ru_stime - before_child.ru_stime
        ),
        "signature_sha256": sha(out / "signature.json"),
        "input_coordinates_unchanged": True,
        "engine_launches": 0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
