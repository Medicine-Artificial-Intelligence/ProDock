"""Explicit CPU priority changes dispatch, while retaining caller identities."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pandas import DataFrame
from prodock.core import ProDockPipeline
from prodock.dock import batch as implementation


def tasks(directory):
    receptor = directory / "receptor.pdbqt"
    ligand = directory / "ligand.pdbqt"
    receptor.write_text("synthetic receptor")
    ligand.write_text("synthetic ligand")
    return [
        implementation.DockTask(
            job_id=key,
            receptor_id="r",
            engine_name="vina",
            ligand_id=key,
            receptor=str(receptor),
            ligand=str(ligand),
            cpu=1,
            seed=index + 10,
            out_path=str(directory / f"{key}.pdbqt"),
        )
        for index, key in enumerate(("a", "b", "c", "d"))
    ]


def done(payload, dispatch):
    dispatch.append(payload["job_id"])
    path = Path(payload["out_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"seed={payload['seed']}")
    fields = ("job_id", "receptor_id", "engine_name", "ligand_id", "out_path", "log_path")
    return asdict(
        implementation.DockResult(
            **{name: payload[name] for name in fields},
            success=True,
            elapsed=1.0,
        )
    )


class PriorityTests(unittest.TestCase):
    def test_constructor_snapshots_costs_and_method_can_override_or_disable(self):
        with TemporaryDirectory() as temporary:
            declared = tasks(Path(temporary))
            costs = {"a": 1, "b": 4, "c": 3, "d": 2}
            batch = implementation.BatchDock(ordered=True, progress=False, estimated_costs=costs)
            costs["a"] = 5
            dispatch = []
            with patch.object(
                implementation, "worker_process_batch", side_effect=lambda payloads: [done(payloads[0], dispatch)]
            ):
                for options, expected in (
                    ({}, ["b", "c", "d", "a"]),
                    ({"estimated_costs": costs}, ["a", "b", "c", "d"]),
                    ({"estimated_costs": None}, ["a", "b", "c", "d"]),
                    ({}, ["b", "c", "d", "a"]),
                ):
                    with self.subTest(options=options):
                        dispatch.clear()
                        result = batch.run_tasks(declared, **options)
                        self.assertEqual(dispatch, expected)
                        self.assertEqual([row.job_id for row in result], ["a", "b", "c", "d"])

    def test_public_config_applies_exact_priority_ids_and_preserves_manifest_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            declared = tasks(root)
            config = {
                "engine": "vina",
                "progress": False,
                "cpu": 1,
                "seed": 42,
                "out_dir": str(root / "outputs"),
                "log_dir": str(root / "logs"),
                "rows": [
                    {"id": task.ligand_id, "receptor": task.receptor, "ligand": task.ligand} for task in declared
                ],
            }
            manifest = root / "manifest.json"
            costs = {"receptor:vina:a": 1, "receptor:vina:b": 3, "receptor:vina:c": 4, "receptor:vina:d": 2}
            options = {"ordered": True, "manifest_path": manifest, "estimated_costs": costs}
            dispatch = []
            with patch.object(
                implementation, "worker_process_batch", side_effect=lambda payloads: [done(payloads[0], dispatch)]
            ):
                with self.assertRaisesRegex(ValueError, "declared task IDs exactly"):
                    implementation.BatchDock.run_from_config(
                        config,
                        execution_options={**options, "estimated_costs": {"a": 1}},
                    )
                self.assertEqual(dispatch, [])
                self.assertFalse(manifest.exists())
                result = implementation.BatchDock.run_from_config(config, execution_options=options)
            self.assertEqual(
                dispatch, ["receptor:vina:c", "receptor:vina:b", "receptor:vina:d", "receptor:vina:a"]
            )
            self.assertEqual([row.job_id for row in result], list(costs))
            self.assertEqual(
                [(row["index"], row["job_id"]) for row in json.loads(manifest.read_bytes())["tasks"]],
                list(enumerate(costs)),
            )

    def test_public_pipeline_passes_priorities_to_actual_batch(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ligands = root / "inputs"
            ligands.mkdir()
            for name in ("a", "b"):
                (ligands / f"{name}.pdbqt").write_text("opaque ligand fixture")
            receptor = root / "receptor.pdbqt"
            receptor.write_text("opaque receptor fixture")
            manifest = root / "manifest.json"
            costs = {"r:vina:a": 1, "r:vina:b": 4}
            pipeline = ProDockPipeline(
                root / "project",
                engines=["vina"],
                n_jobs=1,
                cpu=1,
                progress=False,
                docking_execution={"ordered": True, "manifest_path": manifest, "estimated_costs": costs},
            )
            dispatch = []
            with (
                patch.object(pipeline, "crawl_poses", return_value=DataFrame()),
                patch.object(
                    implementation,
                    "worker_process_batch",
                    side_effect=lambda payloads: [done(payloads[0], dispatch)],
                ),
            ):
                pipeline.run(
                    prepared_receptors=[
                        {"receptor_id": "r", "receptor_pdbqt": receptor, "center": (0, 0, 0), "size": (20, 20, 20)}
                    ],
                    ligand_dir=ligands,
                    extract_interaction=False,
                    save_to_database=False,
                )
            self.assertEqual(dispatch, ["r:vina:b", "r:vina:a"])
            self.assertEqual([row.job_id for row in pipeline._current_pose_results], list(costs))
            self.assertEqual(
                [(row["index"], row["job_id"]) for row in json.loads(manifest.read_bytes())["tasks"]],
                list(enumerate(costs)),
            )

    def test_dispatch_changes_but_order_seed_and_paths_stay_bound(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            declared = tasks(root)
            scheduler = implementation.BatchDock(
                ordered=True, progress=False, manifest_path=root / "manifest.json"
            )
            dispatch = []
            costs = {"a": 1, "b": 9, "c": 3, "d": 9}
            with patch.object(
                implementation, "worker_process_batch", side_effect=lambda payloads: [done(payloads[0], dispatch)]
            ):
                results = scheduler.run_tasks(declared, estimated_costs=costs)
            self.assertEqual(dispatch, ["b", "d", "c", "a"])
            self.assertEqual([result.job_id for result in results], ["a", "b", "c", "d"])
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual(
                [(row["index"], row["job_id"], row["seed"], row["status"]) for row in manifest["tasks"]],
                [(i, task.job_id, task.seed, "complete") for i, task in enumerate(declared)],
            )
            self.assertEqual(
                [Path(result.out_path).read_text() for result in results],
                [f"seed={task.seed}" for task in declared],
            )

    def test_checkpoint_survives_interruption_and_new_dispatch_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            declared = tasks(root)
            manifest_path = root / "manifest.json"
            scheduler = implementation.BatchDock(
                ordered=True,
                progress=False,
                manifest_path=manifest_path,
                checkpoint_path=root / "checkpoint.sqlite",
            )
            dispatch = []

            def interrupted(payloads):
                if dispatch:
                    raise KeyboardInterrupt()
                return [done(payloads[0], dispatch)]

            with patch.object(implementation, "worker_process_batch", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    scheduler.run_tasks(declared, estimated_costs={"a": 1, "b": 2, "c": 3, "d": 10})
            interrupted_manifest = json.loads(manifest_path.read_bytes())["tasks"]
            self.assertEqual(
                [row["status"] for row in interrupted_manifest], ["pending", "pending", "pending", "complete"]
            )
            self.assertEqual([row["index"] for row in interrupted_manifest], list(range(4)))
            with patch.object(
                implementation, "worker_process_batch", side_effect=lambda payloads: [done(payloads[0], dispatch)]
            ):
                results = scheduler.run_tasks(declared, estimated_costs={"a": 1, "b": 9, "c": 3, "d": 2})
            self.assertEqual(dispatch, ["d", "b", "c", "a"])
            self.assertEqual([row.job_id for row in results], ["a", "b", "c", "d"])
            final = json.loads(manifest_path.read_bytes())["tasks"]
            self.assertTrue(final[3]["resumed"])
            self.assertEqual(final[3]["identity"], interrupted_manifest[3]["identity"])

    def test_lazy_input_keeps_normal_interleaving_and_priority_refuses_before_yield(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            declared = tasks(root)
            consumed = []

            def stream():
                consumed.append("a")
                yield declared[0]
                self.assertTrue(Path(declared[0].out_path).is_file())
                consumed.append("b")
                yield declared[1]

            scheduler = implementation.BatchDock(ordered=True, progress=False)
            with self.assertRaisesRegex(ValueError, "list or tuple"):
                scheduler.run_tasks(stream(), estimated_costs={"a": 9, "b": 1})
            self.assertEqual(consumed, [])
            dispatch = []
            with patch.object(
                implementation, "worker_process_batch", side_effect=lambda payloads: [done(payloads[0], dispatch)]
            ):
                output = scheduler.run_tasks(stream())
            self.assertEqual(consumed, ["a", "b"])
            self.assertEqual([row.job_id for row in output], ["a", "b"])

    def test_priority_refuses_invalid_cost_or_gpu_before_manifest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            declared = tasks(root)
            scheduler = implementation.BatchDock(ordered=True, progress=False, manifest_path=manifest_path)
            costs = {task.job_id: 1 for task in declared}
            with self.assertRaisesRegex(ValueError, "exactly"):
                scheduler.run_tasks(declared, estimated_costs={"a": 1})
            with self.assertRaisesRegex(ValueError, "positive finite"):
                scheduler.run_tasks(declared, estimated_costs={**costs, "a": float("inf")})
            with self.assertRaisesRegex(ValueError, "positive finite"):
                scheduler.run_tasks(declared, estimated_costs={**costs, "a": True})
            for engine, options in (("unidock", {"no_gpu": True}), ("vina-gpu", {}), ("gnina", {})):
                declared[-1].engine_name = engine
                declared[-1].engine_options = options
                with self.subTest(engine=engine), patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
                    with self.assertRaisesRegex(ValueError, "independent CPU"):
                        scheduler.run_tasks(declared, estimated_costs=costs)
            self.assertFalse(manifest_path.exists())


if __name__ == "__main__":
    unittest.main()
