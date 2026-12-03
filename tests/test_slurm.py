"""Allocation, placement, ordering and error handling without a Slurm installation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cube.workflow import resources, slurm
from cube.workflow.control import load_input
from cube.workflow.molecular_jobs import _run_batch
from cube.workflow.reorganization_task import parallel_reorganization


class SlurmTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cluster = dict(job_id="123", nodes=2, shared_dir=tmp.name)
        self.settings = dict(threads=2, **{"gpu-count": 4, "qc-engine": "gpu-pyscf", "max-memory-mb": 300})
        self.items = [{"id": i} for i in range(7)]

    def test_controller_needs_allocation(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "allocation"):
                slurm.allocation(self.root)
        with patch.dict(os.environ, SLURM_JOB_ID="123", SLURM_JOB_NUM_NODES="2", SLURM_STEP_ID="batch"):
            self.assertEqual(slurm.allocation(self.root), self.cluster)
            os.environ["SLURM_STEP_ID"] = "1"
            with self.assertRaisesRegex(ValueError, "outside srun"):
                slurm.allocation(self.root)

    def test_underallocated_node(self):
        with patch.dict(os.environ, SLURM_GPUS_PER_NODE="1"):
            with self.assertRaisesRegex(ValueError, "2 GPUs per node"):
                _run_batch("monomer", self.items, self.settings, False, slurm=self.cluster)
        with patch.dict(os.environ, SLURM_MEM_PER_NODE="400"):
            with self.assertRaisesRegex(ValueError, "memory"):
                _run_batch("monomer", self.items, self.settings, False, slurm=self.cluster)

    def dispatch(self, failure=None):
        def launch(argv, *, env):
            self.assertIn("--nodes=2", argv)
            self.assertIn("--ntasks=4", argv)
            self.assertIn("--gpus-per-task=1", argv)
            self.assertEqual(env["OMP_THREAD_LIMIT"], "2")
            directory = Path(argv[-1])
            self.assertEqual(directory.parent, self.root)
            for rank in range(4):
                items = json.loads((directory / f"{rank}.in").read_text())["items"]
                if failure == "srun":
                    (directory / "0.error").write_text("GPU worker failed")
                    return subprocess.CompletedProcess(argv, 1)
                if failure == "missing" and rank == 3:
                    continue
                reply = dict(node=f"n{rank % 2}", pci_bus_id=0 if failure == "duplicate" else rank // 2,
                             entries=[] if failure == "partial" else [r["id"] for r in items])
                (directory / f"{rank}.out").write_text(json.dumps(reply))
            return subprocess.CompletedProcess(argv, 0)
        with patch.dict(os.environ, {}, clear=True), patch("subprocess.run", side_effect=launch):
            return _run_batch("monomer", self.items, self.settings, True, slurm=self.cluster)

    def test_remote_device_identity_and_order(self):
        self.assertEqual(self.dispatch(), list(range(7)))
        for case, text in [("duplicate", "multiple ranks"), ("srun", "GPU worker failed"),
                           ("missing", "missing shared"), ("partial", "incomplete Slurm")]:
            with self.subTest(case=case), self.assertRaisesRegex(RuntimeError, text):
                self.dispatch(case)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_plan_and_controller_budget(self):
        path = Path(__file__).resolve().parents[1] / "examples/slurm/input"
        ctrl = load_input(path)
        self.assertEqual(ctrl.plan()["resource_requests"]["one-mol"], dict(cpu=4, gpu=4, mem_mb=4000))
        local = resources.allocations(ctrl.sections, ["one-mol"], local_only=True)
        self.assertEqual(local["one-mol"]["gpu"], 0)
        with self.assertRaisesRegex(ValueError, "executor"):
            resources.normalize({"executor": "unknown"})

    def test_memory_cap_is_shared_across_ranks(self):
        cluster = dict(self.cluster, total_mem_mb=2000)
        with patch.dict(os.environ, {"SLURM_MEM_PER_NODE":"2048"}, clear=True), \
                patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1)) as launch:
            with self.assertRaises(RuntimeError):
                _run_batch("monomer", self.items, self.settings, False, slurm=cluster)
        self.assertIn("--mem-per-cpu=238M", launch.call_args.args[0])
        self.assertNotIn("SLURM_MEM_PER_NODE", launch.call_args.kwargs["env"])

    def test_reorganization_worker_resolves_inputs_and_defers_csv(self):
        from cube.workflow.reorganization_task import reorganization_shard
        example = Path(__file__).resolve().parents[1] / "examples/slurm"
        control = self.root / "input"
        control.write_text(
            "$device_source\nexecutor=slurm\ntotal_gpu=2\n$end\n"
            "$reorganization-energy\ndo=1\nqc-engine=gpu-pyscf\ngpu-count=2\n"
            f"xyz={example/'h2-1.xyz'},{example/'h2-2.xyz'}\ncarriers=hole\n$end\n"
        )
        plan = load_input(control).plan()
        self.assertEqual(plan["resource_requests"]["reorganization-energy"]["gpu"], 2)
        request = dict(settings=plan["sections"]["reorganization-energy"], context=dict(
            control_dir=str(self.root), frame=None), items=["h2-2"], resume=True)
        report = {"outputs": {"h2-2": {"reused": True}}}
        with patch("cube.workflow.reorganization_task.run_quantum_reorganization", return_value=report) as run:
            self.assertEqual(reorganization_shard(request), [{"reused": True}])
        self.assertEqual([r["id"] for r in run.call_args.args[2]], ["h2-2"])
        self.assertEqual(run.call_args.kwargs, {"resume": True, "publish_csv": False})

    def test_reorganization_merged_once(self):
        settings = dict(self.settings, environment="qmmm", carriers=["electron"])
        entries = [dict(output="a", reused=False), dict(output="b", reason="imaginary mode")]
        (self.root / "a").write_text('{"status":"completed"}')
        entries[0]["output"] = str(self.root / "a")
        with patch("cube.workflow.molecular_jobs._run_batch", return_value=entries), \
                patch("cube.workflow.reorganization_csv.write_reorganization_csv") as write_csv:
            report = parallel_reorganization(settings, {"root": self.root}, [{"id": "a"}, {"id": "b"}],
                                             None, self.root, False, self.cluster)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(list(report["needs_review"]), ["b"])
        write_csv.assert_called_once_with({"a": {"status":"completed"}}, self.root/"reorganization", ["electron"])


if __name__ == "__main__":
    unittest.main()
