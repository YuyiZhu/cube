"""Exercise both handoff directions without requiring two physical accelerators."""
from contextlib import contextmanager
import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from cube.workflow.control import load_input
from cube.workflow.dynamic import _connection
from cube.workflow.reorganization_csv import ENERGY_COLUMNS, RELAXATION_COLUMNS
from cube.workflow.runner import _run_workflow

ROOT = Path(__file__).resolve().parents[1]
PAIR, RE = "two-mol", "reorganization-energy"


class DynamicQuantumTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "input"
        example = (ROOT / "examples/yy/parallel.input").read_text()
        text = example.split("$one-mol")[0] + "$two-mol" + example.split("$two-mol")[1]
        self.text = (text.replace("parallel_quantum = 1", "parallel_quantum = dynamic")
                     .replace("total_gpu = 3", "total_gpu = 2")
                     .replace("gpu-count = 1", "gpu-count = 2").replace("DIPRO", "POD2"))
        self.data = json.loads((ROOT / "examples/quantum/methods/manifest.json").read_text())
        self.info = dict(cpu_ids=[8, 9, 10, 11], gpu_devices=["5", "2"])
        self.summary = self.root / "cube-results/workflow.json"

    def parse(self, text):
        (self.root / "manifest.json").write_text(json.dumps(self.data))
        self.path.write_text(text)
        return load_input(self.path)

    def test_budget_caps_and_only(self):
        text = self.text.replace("total_cpu = 6", "total_cpu = 8").replace(
            "threads = 2", "threads = 4", 1).replace("4000", "5000", 1)
        control = self.parse(text)
        group = control.execution_plan()["parallel_group"]
        self.assertEqual(group["total"], dict(cpu=8, gpu=2, mem_mb=10000))
        self.assertEqual(group["gpu_limits"], {PAIR: 2, RE: 2})
        self.assertNotIn("parallel_group", load_input(self.path, only=[PAIR]).execution_plan([PAIR]))
        for old, new in [("local", "slurm"), ("24GiB", "9GB"), ("gpu-count = 2", "gpu-count = 1"),
                         ("total_gpu = 2", "total_gpu = 1"), ("gpu-pyscf", "pyscf")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.parse(text.replace(old, new)).execution_plan()

    def test_installed_example_budget(self):
        for name in ("anneal_a.tpr", "anneal_a_fix.gro", "anneal_a.xtc", "core.txt"):
            (self.root / name).touch()
        plan = self.parse((ROOT / "examples/yy/dynamic.input").read_text()).execution_plan()
        self.assertEqual(plan["tasks"][-3:], [PAIR, RE, "kmc"])
        self.assertEqual(plan["parallel_group"]["total"], dict(cpu=8, gpu=2, mem_mb=40000))

    def run_with_workers(self, text, handle):
        control = self.parse(text)

        @contextmanager
        def connection(token, threads):
            yield lambda request: handle(token, threads, request)

        with patch("cube.workflow.dynamic._connection", connection):
            return _run_workflow(control, control.execution_plan(), True, self.info)

    def exercise(self, longer):
        text = self.text
        if longer == PAIR:
            self.data["dimers"] = [dict(self.data["dimers"][0], id=f"pair{i}") for i in range(4)]
        else:
            text = text.replace("molecules = 1", "molecules = 1,2")
        waiting = Event()
        stolen = Event()
        seen = []
        ids = {PAIR: [pair["id"] for pair in self.data["dimers"]],
               RE: ["1", "2"] if longer == RE else ["1"]}

        def handle(token, threads, request):
            self.assertTrue(request["resume"])
            self.assertEqual(threads, 2)
            self.assertEqual(request["cpus"], [8, 9] if token == "5" else [10, 11])
            item, = request["items"]
            task = PAIR if request["kind"] == "dimer" else RE
            identity = item["id"] if task == PAIR else item
            seen.append((task, identity))
            if task != longer:
                self.assertTrue(waiting.wait(5))
            elif identity == ids[task][0]:
                waiting.set()
                self.assertTrue(stolen.wait(5), "idle GPU did not claim the next item")
            else:
                stolen.set()
            record = dict(status="completed", worker_gpu=dict(visible_device=token))
            if task == PAIR:
                return [record, dict(dimer=identity)]
            result = dict(energies_hartree=dict.fromkeys(ENERGY_COLUMNS, 0.0),
                          relaxation_ev=dict.fromkeys(RELAXATION_COLUMNS, 0.0))
            output = self.root / (identity + ".json")
            output.write_text(json.dumps(dict(schema="cube-reorganization-1", status="completed",
                                              results={"hole": result})))
            return dict(record, output=str(output))

        self.assertEqual(self.run_with_workers(text, handle), 0)
        report = json.loads(self.summary.read_text())
        workers = report["resources"]["parallel_group"]["workers"]
        self.assertEqual([w["switches"][0]["task"] for w in workers], [PAIR, RE])
        self.assertEqual(sum(w["counts"][longer] > 0 for w in workers), 2)
        self.assertCountEqual(seen, [(k, i) for k, items in ids.items() for i in items])
        for task in ids:
            data = report["tasks"][task]
            self.assertEqual(list(data["outputs"]), ids[task])
            path = data["csv"] if task == PAIR else data["csv"]["hole"]
            with open(path) as f:
                self.assertEqual([row["dimer" if task == PAIR else "mol"]
                                  for row in csv.DictReader(f)], ids[task])

    def test_reorganization_helps_pairs(self):
        self.exercise(PAIR)

    def test_pairs_help_reorganization(self):
        self.exercise(RE)

    def test_one_card_limit_and_different_threads(self):
        # Even with pending dimers the second card must stay idle if
        # two-mol is explicitly capped at one worker.
        self.data["dimers"] = [dict(self.data["dimers"][0], id=f"d{i}") for i in range(3)]
        text = self.text.replace("gpu-count = 2", "gpu-count = 1", 1)
        text = text.replace("threads = 2", "threads = 1", 1)
        reviewed = Event()

        def handle(token, threads, request):
            record = dict(worker_gpu=dict(visible_device=token))
            if request["kind"] == "reorganization":
                reviewed.set()
                return dict(record, reason="review required")
            self.assertTrue(reviewed.wait(5))
            self.assertEqual(threads, 1)
            self.assertEqual(request["cpus"], [8])
            return [dict(record, status="completed"), dict(dimer=request["items"][0]["id"])]

        self.assertEqual(self.run_with_workers(text, handle), 2)
        report = json.loads(self.summary.read_text())
        self.assertIn("1", report["tasks"][RE]["needs_review"])
        workers = report["resources"]["parallel_group"]["workers"]
        self.assertEqual([w["counts"][PAIR] for w in workers], [3, 0])

    def test_failure_wakes_both_producers(self):
        def failed(*args):
            raise RuntimeError("worker failed")

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            self.run_with_workers(self.text, failed)
        report = json.loads(self.summary.read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual([report["tasks"][t]["status"] for t in [PAIR, RE]], ["failed", "failed"])

    def test_reject_shared_output(self):
        with self.assertRaisesRegex(ValueError, "distinct output"):
            self.run_with_workers(self.text.replace("do = 1", "do = 1\noutput = same"), None)

    @unittest.skipUnless(hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) >= 2
                         and importlib.util.find_spec("pyscf") and importlib.util.find_spec("geometric"),
                         "requires two logical CPUs and PySCF/geomeTRIC")
    def test_subprocess_calculations_and_resume(self):
        # Send real calculations over both worker pipes. Only replace
        # GPU4PySCF with CPU PySCF at the boundary so this can run in CPU CI.
        text = self.text.replace("threads = 2", "threads = 1").replace("6-31G(d)", "sto-3g")
        control = self.parse(text.replace("b3lyp", "hf").replace("molecules = 1", "molecules = 1,2"))
        self.info["cpu_ids"] = sorted(os.sched_getaffinity(0))[:2]

        @contextmanager
        def cpu_worker(token, threads):
            with _connection("", threads) as execute:
                def run(request):
                    settings = dict(request["settings"], **{"gpu-count": 0, "qc-engine": "pyscf"})
                    result = execute(dict(request, settings=settings))
                    record = result[0] if request["kind"] == "dimer" else result
                    record["worker_gpu"] = {"visible_device": token}
                    return result
                yield run

        with patch("cube.workflow.dynamic._connection", cpu_worker):
            for resume in (False, True):
                self.assertEqual(_run_workflow(control, control.execution_plan(), resume, self.info), 0)
                report = json.loads(self.summary.read_text())
                for task, count in [(PAIR, 1), (RE, 2)]:
                    outputs = report["tasks"][task]["outputs"]
                    self.assertEqual(len(outputs), count)
                    for record in outputs.values():
                        self.assertEqual(record["reused"], resume)
