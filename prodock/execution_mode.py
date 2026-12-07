"""Resolve scheduling before computation without changing scientific settings."""

from __future__ import annotations

UNSET = object()
SCHEDULER_VERSION = "cpu-dynamic-retries-candidate1"


def requested_mode(execution_mode=UNSET, pipeline_streaming=UNSET):
    if pipeline_streaming is not UNSET and type(pipeline_streaming) is not bool:
        raise ValueError("pipeline_streaming must be a boolean")
    if execution_mode is not UNSET and execution_mode not in ("auto", "sequential", "streaming"):
        raise ValueError("execution_mode must be auto, sequential or streaming")
    legacy = "streaming" if pipeline_streaming is True else "sequential"
    if execution_mode is not UNSET and pipeline_streaming is not UNSET and execution_mode != legacy:
        raise ValueError("execution_mode conflicts with explicit pipeline_streaming")
    if execution_mode is not UNSET:
        return execution_mode
    return legacy  # Candidate omission deliberately remains sequential.


def resolve(pipeline, *, ligands, ligand_dir):
    from prodock.pipeline_stream import StreamingExecution
    from prodock.dock.runtime import cpu_allocation, gpu_device
    from prodock.dock.batch import prepare_execution_payload

    if (ligands is None) == (ligand_dir is None):
        raise ValueError("Supply exactly one of ligands or ligand_dir")
    mode = pipeline.execution_mode
    allocation = cpu_allocation(pipeline.docking_execution.get("cpu_budget"))
    reason = "explicit_or_candidate_default_sequential"
    route = "sequential"
    if mode != "sequential":
        unsupported = None
        if ligand_dir is not None:
            unsupported = "prepared_inputs_dock_directly"
        else:
            try:
                # Construction validates options/resources but has no filesystem or worker effects.
                StreamingExecution(pipeline, [])
                for engine in pipeline.engines:
                    if engine not in StreamingExecution.CPU_ENGINES:
                        raise ValueError(f"unqualified_overlap_engine:{engine}")
                    payload = prepare_execution_payload(
                        {
                            "engine_name": engine,
                            "engine_options": pipeline.engine_options.get(engine, {}),
                            "cpu": pipeline.cpu,
                        },
                        1,
                        allocation,
                    )
                    if gpu_device(payload) is not None:
                        raise ValueError("overlap_requires_cpu_only_engine_options")
            except ValueError as error:
                unsupported = str(error)
        if mode == "streaming":
            if unsupported:
                raise ValueError(f"Unsupported streaming request: {unsupported}")
            route, reason = "streaming", "explicit_supported_cpu_overlap"
        else:
            # Qualification gates must be passed before populating auto eligibility.
            reason = unsupported or "cpu_overlap_qualification_pending"
    return {
        "requested_mode": mode,
        "resolved_route": route,
        "reason": reason,
        "scheduler_version": SCHEDULER_VERSION,
        "input_kind": "raw" if ligands is not None else "prepared",
        "resources": {
            "cpu_allocation": allocation,
            "engine_cpu": pipeline.cpu,
            "docking_workers": pipeline.n_jobs,
            "preparation_workers": pipeline.ligand_workers,
            "embedding_workers": pipeline.ligand_embedding_workers,
        },
    }
